"""Tests for natural-language question answering, using a stub LLM (no API key)."""

import json
from pathlib import Path

import pytest

from docgraph.ask_eval import DEFAULT_SET, HOLDOUT_SET, PREFIXES, evaluate, rows_match
from docgraph.extract import OfflineExtractor
from docgraph.nl2sparql import (
    GroundedAnswer,
    SparqlDraft,
    answer_question,
    check_query,
    generate_sparql,
)
from docgraph.pipeline import ingest_folder
from docgraph.store import GraphStore

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
GOLD = {q["question"]: q["gold"]
        for f in (DEFAULT_SET, HOLDOUT_SET) for q in json.loads(f.read_text())}
P = "PREFIX dg: <https://example.org/docgraph/ontology#>\n"


class StubLLM:
    """Returns scripted drafts in order; falls back to the gold query for known questions."""

    name = "stub"

    def __init__(self, scripted: list[str] | None = None):
        self.scripted = list(scripted or [])
        self.prompts: list[str] = []

    def structured(self, response_model, system, user):
        self.prompts.append(user)
        if response_model is GroundedAnswer:
            return GroundedAnswer(answer="stub answer", supported=True)
        if self.scripted:
            return SparqlDraft(sparql=self.scripted.pop(0))
        question = user.rsplit("Q: ", 1)[-1].split("\n")[0]
        gold = GOLD.get(question)
        if gold is None:
            return SparqlDraft(answerable=False, reasoning="Not in the graph.")
        return SparqlDraft(sparql=PREFIXES + gold)


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    ingest_folder(SAMPLES, OfflineExtractor(), data)
    return GraphStore(data / "graph.ttl")


# --- guardrails -----------------------------------------------------------
@pytest.mark.parametrize("query,reason", [
    (P + "SELECT ?x WHERE { ?o dg:vendorRevenue ?x }", "not defined in the ontology"),
    (P + "INSERT DATA { <urn:x> dg:legalName 'evil' }", "read-only"),
    (P + "DELETE WHERE { ?s ?p ?o }", "read-only"),
    (P + "CONSTRUCT { ?o dg:legalName ?n } WHERE { ?o dg:legalName ?n }", "not allowed"),
    ("PREFIX s: <https://schema.org/>\nSELECT ?n WHERE { ?o s:name ?n }", "outside the allowed"),
    (P + "SELECT ?x WHERE { ?o dg:legalName ?x ", "syntax error"),
])
def test_guardrails_reject(query, reason):
    r = check_query(query)
    assert not r.ok and any(reason in e for e in r.errors)


def test_guardrails_bound_result_size():
    assert check_query(P + "SELECT ?n WHERE { ?o dg:legalName ?n }").query.endswith("LIMIT 100")
    assert check_query(P + "SELECT ?n WHERE { ?o dg:legalName ?n } LIMIT 99999").query.endswith("LIMIT 1000")


def test_strings_inside_literals_are_not_treated_as_terms():
    q = P + 'SELECT ?i WHERE { ?i dg:description ?d FILTER(CONTAINS(?d, "foo:bar DELETE")) }'
    assert check_query(q).ok


@pytest.mark.parametrize("qset", [DEFAULT_SET, HOLDOUT_SET])
def test_every_gold_query_passes_the_guardrails(qset):
    for q in json.loads(qset.read_text()):
        if q["gold"]:
            assert check_query(PREFIXES + q["gold"]).ok, q["id"]


def test_question_sets_do_not_overlap():
    a = {q["question"] for q in json.loads(DEFAULT_SET.read_text())}
    b = {q["question"] for q in json.loads(HOLDOUT_SET.read_text())}
    assert not a & b


# --- the loop -------------------------------------------------------------
def test_rejected_draft_is_retried_with_feedback(store):
    llm = StubLLM(scripted=[
        P + "SELECT ?v WHERE { ?i dg:vendor ?v }",  # invented property
        P + "SELECT DISTINCT ?v WHERE { ?i a dg:Invoice ; dg:issuedBy/dg:legalName ?v }",
    ])
    r = generate_sparql("Which vendors have sent us invoices?", store, llm)
    assert r.attempts == 2 and len(r.rejected) == 1
    assert "dg:vendor is not defined" in llm.prompts[1]
    assert len(r.rows) == 5


def test_gives_up_after_max_attempts(store):
    bad = P + "SELECT ?v WHERE { ?i dg:nope ?v }"
    r = generate_sparql("anything", store, StubLLM([bad, bad, bad]))
    assert r.sparql is None and r.error and len(r.rejected) == 3


def test_answer_is_grounded_in_rows(store):
    r = answer_question("How much have we been invoiced in total by Globex?", store, StubLLM())
    assert r.rows == [["USD", "11100.00"]] and r.answer == "stub answer"


def test_prompt_contains_ontology_and_real_values(store):
    llm = StubLLM()
    generate_sparql("Which vendors have sent us invoices?", store, llm)
    assert "dg:issuedBy: dg:Invoice -> dg:Organization" in llm.prompts[0]
    assert "Globex Ltd" in llm.prompts[0]


# --- scoring --------------------------------------------------------------
def test_rows_match_is_tolerant_of_presentation():
    gold = [["INV-1001"], ["INV-1002"]]
    assert rows_match(gold, [["INV-1002", "Acme"], ["invoice/acme/INV-1001", "Acme"]])
    assert rows_match([["2654.15"]], [["2654.150"]])
    assert not rows_match(gold, [["INV-1001"]])
    assert not rows_match(gold, [["INV-1001"], ["GX-2001"]])


@pytest.mark.parametrize("qset", [DEFAULT_SET, HOLDOUT_SET])
def test_perfect_model_scores_100_percent(store, qset):
    report = evaluate(store, StubLLM(), qset)
    assert report["accuracy"] == 1.0, [r for r in report["results"] if not r["passed"]]


# --- result checks (the failure modes seen with gpt-4o-mini) ---------------
def test_node_ids_instead_of_names_are_sent_back(store):
    llm = StubLLM(scripted=[
        P + 'SELECT ?party WHERE { ?c dg:contractNumber "C-2025-014" ; dg:hasParty ?party }',
        P + 'SELECT ?n WHERE { ?c dg:contractNumber "C-2025-014" ; dg:hasParty/dg:legalName ?n }',
    ])
    r = generate_sparql("Who are the parties to contract C-2025-014?", store, llm)
    assert r.attempts == 2 and "node identifiers" in r.rejected[0][0]
    assert sorted(x[0] for x in r.rows) == ["Globex Ltd", "Northwind Traders Pte Ltd"]


def test_unbound_selected_variable_is_sent_back(store):
    llm = StubLLM(scripted=[
        P + "SELECT ?num ?issuer WHERE { ?i dg:invoiceNumber ?num ; dg:issuedBy ?org } LIMIT 1",
        P + "SELECT ?num ?issuer WHERE { ?i dg:invoiceNumber ?num ; dg:issuedBy/dg:legalName ?issuer } LIMIT 1",
    ])
    r = generate_sparql("Who issued an invoice?", store, llm)
    assert r.attempts == 2 and "never bound" in r.rejected[0][0]
    assert r.rows[0][1]


# --- provider routing -----------------------------------------------------
@pytest.mark.parametrize("model,expected", [
    ("openai/gpt-6.2-sol", True), ("openai/gpt-5.4-mini", True), ("openai/o3", True),
    ("openai/gpt-4.1", False), ("openai/gpt-4o-mini", False),
    ("anthropic/claude-haiku-5-5", False), ("ollama/llama3.1", False),
])
def test_newer_openai_models_use_responses_api(model, expected, monkeypatch):
    from docgraph.llm import uses_responses_api

    monkeypatch.delenv("DOCGRAPH_OPENAI_API", raising=False)
    assert uses_responses_api(model) is expected


def test_responses_route_can_be_forced(monkeypatch):
    from docgraph.llm import uses_responses_api

    monkeypatch.setenv("DOCGRAPH_OPENAI_API", "responses")
    assert uses_responses_api("openai/gpt-4.1")
    monkeypatch.setenv("DOCGRAPH_OPENAI_API", "chat")
    assert not uses_responses_api("openai/gpt-6.2-sol")


# --- money: no adding across currencies ------------------------------------
def test_ontology_marks_monetary_properties():
    from docgraph.nl2sparql import monetary_properties

    names = {p.split("#")[-1] for p in monetary_properties()}
    assert names == {"totalAmount", "taxAmount", "lineTotal", "unitPrice"}


@pytest.mark.parametrize("query,ok", [
    (P + "SELECT (SUM(?t) AS ?s) WHERE { ?i dg:totalAmount ?t }", False),
    (P + "SELECT (AVG(?p) AS ?a) WHERE { ?l dg:unitPrice ?p }", False),
    (P + "SELECT ?c (SUM(?t) AS ?s) WHERE { ?i dg:totalAmount ?t ; dg:currency ?c } GROUP BY ?c", True),
    (P + 'SELECT (SUM(?t) AS ?s) WHERE { ?i dg:totalAmount ?t ; dg:currency "SGD" }', True),
    (P + "SELECT (COUNT(?i) AS ?n) WHERE { ?i dg:totalAmount ?t }", True),   # counting is fine
    (P + "SELECT ?t WHERE { ?i dg:totalAmount ?t } ORDER BY DESC(?t)", True),  # no aggregate
])
def test_money_aggregates_must_handle_currency(query, ok):
    r = check_query(query)
    assert r.ok is ok, r.errors
    if not ok:
        assert "different currencies" in r.errors[0]


def test_currency_rejection_is_fed_back_and_fixed(store):
    llm = StubLLM(scripted=[
        P + "SELECT (SUM(?t) AS ?total) WHERE { ?i dg:totalAmount ?t ; dg:governedBy/dg:paymentTermsDays 45 }",
        P + "SELECT ?c (SUM(?t) AS ?total) WHERE { ?i dg:totalAmount ?t ; dg:currency ?c ; "
            "dg:governedBy/dg:paymentTermsDays 45 } GROUP BY ?c",
    ])
    r = generate_sparql("Total under Net 45 contracts?", store, llm)
    assert r.attempts == 2 and r.rows == [["USD", "11100.00"]]
