"""Ontology evolution. Every test works on a temporary copy of ontology/."""

import json
import shutil
from pathlib import Path

import pytest

from docgraph import evolve
from docgraph.extensions import normalize_label, property_name
from docgraph.extract import OfflineExtractor
from docgraph.nl2sparql import check_query, schema_description
from docgraph.pipeline import ingest_folder
from docgraph.store import GraphStore

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests" / "fixtures" / "ontology_v0.1.1"
P = "PREFIX dg: <https://example.org/docgraph/ontology#>\n"


@pytest.fixture
def env(tmp_path, monkeypatch):
    ont = tmp_path / "ontology"
    # A fixed baseline, so these tests don't depend on changes approved in ./ontology.
    shutil.copytree(BASELINE, ont)
    monkeypatch.setenv("DOCGRAPH_ONTOLOGY_DIR", str(ont))
    data = tmp_path / "data"
    ingest_folder(ROOT / "samples", OfflineExtractor(), data)
    summary = ingest_folder(ROOT / "samples" / "batch2", OfflineExtractor(), data)
    return ont, data, summary


# --- detection -------------------------------------------------------------
@pytest.mark.parametrize("label", ["Purchase Order No.", "PO Number", "P.O. #", "PO No #", "purchase order number"])
def test_label_variants_normalize_to_one_property(label):
    assert normalize_label(label) == "purchase order number"
    assert property_name(normalize_label(label)) == "purchaseOrderNumber"


def test_original_samples_have_no_unmapped_fields(tmp_path, monkeypatch):
    summary = ingest_folder(ROOT / "samples", OfflineExtractor(), tmp_path)
    assert summary.unmapped == {}


def test_new_batch_reports_fields_the_ontology_lacks(env):
    _, _, summary = env
    assert summary.unmapped == {"delivery date": 1, "purchase order number": 3}


# --- proposals --------------------------------------------------------------
def test_proposals_merge_variants_and_infer_types(env):
    _, data, _ = env
    new, _ = evolve.propose(data)
    by_id = {p.id: p for p in new}
    po = by_id["invoice-purchaseOrderNumber"]
    assert po.printed_labels == ["P.O. #", "PO Number", "Purchase Order No."]
    assert po.datatype.endswith("#string") and po.max_count == 1 and len(po.evidence) == 3
    assert by_id["invoice-deliveryDate"].datatype.endswith("#date")
    again, skipped = evolve.propose(data)
    assert again == [] and len(skipped) == 2  # never proposed twice


def test_dry_run_passes_and_writes_nothing(env):
    ont, data, _ = env
    evolve.propose(data)
    before = (ont / "docgraph.ttl").read_text()
    rep = evolve.check(evolve.get_proposal("invoice-purchaseOrderNumber"), GraphStore(data / "graph.ttl"))
    assert rep.ok and (rep.version_from, rep.version_to) == ("0.1.1", "0.2.0")
    assert len(rep.backfill) == 3 and rep.backfill_findings == []
    assert (ont / "docgraph.ttl").read_text() == before


# --- approval ---------------------------------------------------------------
def test_approve_updates_everything_together(env):
    ont, data, _ = env
    evolve.propose(data)
    store = GraphStore(data / "graph.ttl")
    res = evolve.approve("invoice-purchaseOrderNumber", store, data)

    assert res.version == "0.2.0" and res.backfilled == 3
    assert evolve.current_version() == "0.2.0"
    assert "owl:priorVersion <https://example.org/docgraph/ontology/0.1.1>" in (ont / "docgraph.ttl").read_text()
    assert "Invoice_purchaseOrderNumberShape" in (ont / "shapes.ttl").read_text()
    assert json.loads((ont / "context.jsonld").read_text())["@context"]["purchaseOrderNumber"]
    assert "0.2.0" in (ont / "CHANGELOG.md").read_text()
    assert evolve.get_proposal("invoice-purchaseOrderNumber").status == "approved"

    _, rows = GraphStore(data / "graph.ttl").query(
        P + "SELECT ?n ?po WHERE { ?i dg:invoiceNumber ?n ; dg:purchaseOrderNumber ?po }")
    assert sorted(rows) == [["GX-2003", "PO-7790"], ["INV-1003", "PO-7781"], ["IT-3002", "PO-7702"]]
    remaining = json.loads((data / "unmapped_fields.json").read_text())
    assert {u["normalized"] for u in remaining} == {"delivery date"}


def test_future_documents_populate_the_new_property_without_code_changes(env, tmp_path):
    _, data, _ = env
    evolve.propose(data)
    evolve.approve("invoice-purchaseOrderNumber", GraphStore(data / "graph.ttl"), data)

    batch3 = tmp_path / "batch3"
    batch3.mkdir()
    text = (ROOT / "samples" / "invoice_acme_1001.txt").read_text()
    (batch3 / "invoice_acme_1009.txt").write_text(
        text.replace("INV-1001", "INV-1009").replace("Contract Ref:", "PO No.: PO-9001\nContract Ref:"))
    summary = ingest_folder(batch3, OfflineExtractor(), data)
    assert "purchase order number" not in summary.unmapped  # an unseen label variant, mapped
    _, rows = GraphStore(data / "graph.ttl").query(
        P + 'SELECT ?po WHERE { ?i dg:invoiceNumber "INV-1009" ; dg:purchaseOrderNumber ?po }')
    assert rows == [["PO-9001"]]


def test_question_answering_learns_the_new_term(env):
    _, data, _ = env
    q = P + "SELECT ?po WHERE { ?i dg:purchaseOrderNumber ?po }"
    assert not check_query(q).ok  # unknown before approval
    evolve.propose(data)
    evolve.approve("invoice-purchaseOrderNumber", GraphStore(data / "graph.ttl"), data)
    assert check_query(q).ok
    assert "dg:purchaseOrderNumber: dg:Invoice -> xsd:string" in schema_description()


# --- safety -----------------------------------------------------------------
def test_clashing_term_is_refused(env):
    _, data, _ = env
    evolve.propose(data)
    p = evolve.get_proposal("invoice-purchaseOrderNumber")
    p.property = "currency"  # already in the ontology
    evolve.save_proposal(p)
    with pytest.raises(ValueError, match="Compatibility check failed"):
        evolve.approve(p.id, GraphStore(data / "graph.ttl"), data)
    assert evolve.current_version() == "0.1.1"  # nothing written


def test_bad_backfill_values_are_reported_as_data_problems(env):
    _, data, _ = env
    evolve.propose(data)
    p = evolve.get_proposal("invoice-deliveryDate")
    p.evidence[0]["value"] = "early June"
    evolve.save_proposal(p)
    rep = evolve.check(p, GraphStore(data / "graph.ttl"))
    assert rep.ok  # the change is sound...
    assert rep.backfill_findings and rep.backfill_findings[0]["document"].endswith("INV-1003")  # ...the value isn't


def test_reject_is_recorded(env):
    _, data, _ = env
    evolve.propose(data)
    evolve.reject("invoice-deliveryDate", "Delivery tracking lives in the logistics system")
    p = evolve.get_proposal("invoice-deliveryDate")
    assert p.status == "rejected" and "logistics" in p.reason
    with pytest.raises(ValueError):
        evolve.approve(p.id, GraphStore(data / "graph.ttl"), data)
