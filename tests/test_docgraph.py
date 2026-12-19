import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from rdflib import Graph

from docgraph.extract import OfflineExtractor, keyword_classify
from docgraph.mapping import ONTOLOGY_DIR, to_jsonld
from docgraph.pipeline import ingest_folder
from docgraph.resolve import OrgResolver, normalize
from docgraph.schemas import ExtractedDocument, InvoiceExtraction, LineItem
from docgraph.store import GraphStore

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


# --- ontology artifacts ---------------------------------------------------
@pytest.mark.parametrize("name", ["docgraph.ttl", "shapes.ttl"])
def test_ontology_files_parse(name):
    assert len(Graph().parse(ONTOLOGY_DIR / name, format="turtle")) > 0


def test_context_terms_resolve_to_ontology():
    ont = Graph().parse(ONTOLOGY_DIR / "docgraph.ttl", format="turtle")
    declared = {str(s) for s in ont.subjects()}
    ctx = json.loads((ONTOLOGY_DIR / "context.jsonld").read_text())["@context"]
    for term, val in ctx.items():
        iri = val["@id"] if isinstance(val, dict) else val
        if isinstance(iri, str) and iri.startswith("dg:"):
            full = "https://example.org/docgraph/ontology#" + iri[3:]
            assert full in declared, f"context term {term} maps to undeclared {full}"


# --- entity resolution ----------------------------------------------------
def test_normalize_strips_legal_suffixes():
    assert normalize("ACME Corp.") == normalize("Acme Corporation") == "acme"
    assert normalize("Northwind Traders Pte Ltd") == "northwind traders"


def test_resolver_merges_variants_and_picks_canonical_name():
    r = OrgResolver()
    a = r.resolve("ACME Corp.")
    b = r.resolve("Acme Corporation")
    c = r.resolve("Acme Corporaton")  # OCR typo, caught by fuzzy match
    assert a is b is c
    assert a.legal_name == "Acme Corporation"
    assert r.resolve("Globex Ltd") is not a


# --- extraction + mapping -------------------------------------------------
def test_offline_extractor_reads_sample_invoice():
    text = (SAMPLES / "invoice_acme_1001.txt").read_text()
    ex = OfflineExtractor()
    assert keyword_classify(text) == "invoice"
    rec = ex.extract(text, "invoice")
    assert rec.invoice_number == "INV-1001"
    assert rec.total_amount == Decimal("1182.65")
    assert len(rec.line_items) == 2


def test_jsonld_round_trips_to_typed_triples():
    rec = InvoiceExtraction(
        invoice_number="X-1", vendor_name="Acme Corp", issue_date=date(2025, 1, 1),
        currency="sgd", total_amount=Decimal("10.00"),
        line_items=[LineItem(description="a", quantity=1, unit_price=10, line_total=10)],
        confidence=0.9,
    )
    doc = ExtractedDocument(source_file="x.txt", extracted_by="test", record=rec)
    g = Graph().parse(data=json.dumps(to_jsonld(doc, OrgResolver())), format="json-ld")
    rows = list(g.query("""
        PREFIX dg: <https://example.org/docgraph/ontology#>
        SELECT ?total ?cur WHERE { ?i a dg:Invoice ; dg:totalAmount ?total ; dg:currency ?cur }"""))
    assert len(rows) == 1
    total, cur = rows[0]
    assert str(total.datatype).endswith("#decimal") and str(cur) == "SGD"


# --- full pipeline --------------------------------------------------------
@pytest.fixture(scope="module")
def run(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    summary = ingest_folder(SAMPLES, OfflineExtractor(), data)
    return data, summary


def routes(summary):
    return {r.document: r.route for r in summary.routes}


def test_every_sample_is_processed(run):
    _, s = run
    assert s.processed == 11 and not s.skipped


def test_routing_matches_planted_errors(run):
    _, s = run
    r = routes(s)
    assert r["invoice/acme/INV-1001"] == "auto_approve"
    assert r["invoice/globex/GX-2001"] == "detailed_review"   # lines don't sum
    assert r["invoice/initech/IT-3001"] == "detailed_review"  # due before issue
    assert r["invoice/umbrella/UMB-4001"] == "detailed_review"  # no currency, not a party
    assert r["invoice/acme/INV-1002"] == "fast_review"        # outside contract term
    assert r["invoice/soylent/SOY-5001"] == "fast_review"     # unknown contract
    assert all(v == "auto_approve" for k, v in r.items() if k.startswith("contract/"))


def test_reingest_is_idempotent(run):
    data, first = run
    second = ingest_folder(SAMPLES, OfflineExtractor(), data)
    assert second.triples == first.triples
    assert routes(second) == routes(first)


def test_cross_document_query(run):
    data, _ = run
    store = GraphStore(data / "graph.ttl")
    q = (Path(__file__).resolve().parents[1] / "queries" / "spend_by_vendor.rq").read_text()
    _, rows = store.query(q)
    acme = [r for r in rows if r[0] == "Acme Corporation"]
    assert acme and acme[0][2] == "2"  # both name variants counted as one vendor
