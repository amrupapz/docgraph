"""Answer natural-language questions from the knowledge graph.

    question -> LLM drafts SPARQL -> guardrails -> execute -> LLM answers from rows

The LLM never answers from its own knowledge: it only phrases what the query
returned. The guardrails are where the ontology earns its keep:

1. Syntax: the query must parse as SPARQL 1.1.
2. Read-only: SELECT or ASK only (updates don't even parse as queries).
3. Vocabulary: every term in the dg: namespace must be declared in the ontology,
   and no other namespaces except rdf/rdfs/xsd/owl. This catches the most common
   text-to-SPARQL failure: plausible-sounding properties that don't exist.
4. Bounded: SELECT gets LIMIT 100 if it has none; larger limits are clamped.

A rejected draft goes back to the model with the reasons, up to `max_attempts`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from pydantic import BaseModel, Field
from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD
from rdflib.plugins.sparql import prepareQuery

from .llm import StructuredLLM
from .mapping import BASE
from .ontology_files import ontology_graph
from .store import DG, GraphStore

ALLOWED_NAMESPACES = {str(DG), str(RDF), str(RDFS), str(XSD), str(OWL)}
STANDARD_PREFIXES = {"rdf": str(RDF), "rdfs": str(RDFS), "xsd": str(XSD), "owl": str(OWL)}
DEFAULT_LIMIT, MAX_LIMIT = 100, 1000
MAX_ROWS_TO_LLM = 50


# ---------------------------------------------------------------------------
# Schema context: what the model is allowed to use
# ---------------------------------------------------------------------------
def ontology() -> Graph:
    return ontology_graph()


def declared_terms() -> set[str]:
    g = ontology()
    terms = set()
    for t in (OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty):
        terms |= {str(s) for s in g.subjects(RDF.type, t) if isinstance(s, URIRef)}
    return terms


def monetary_properties() -> set[str]:
    """Properties the ontology marks as money (they have a dg:currencyGivenBy)."""
    return {str(p) for p in ontology().subjects(DG.currencyGivenBy, None)}


def _q(term) -> str:
    return "dg:" + str(term).split("#")[-1] if str(term).startswith(str(DG)) else (
        "xsd:" + str(term).split("#")[-1] if str(term).startswith(str(XSD)) else str(term))


def schema_description() -> str:
    g = ontology()
    lines = ["Classes:"]
    for c in sorted(g.subjects(RDF.type, OWL.Class)):
        if not isinstance(c, URIRef):
            continue
        sup = g.value(c, RDFS.subClassOf)
        comment = g.value(c, RDFS.comment)
        lines.append(f"- {_q(c)}" + (f" (subclass of {_q(sup)})" if sup else "")
                     + (f": {comment}" if comment else ""))
    lines.append("\nProperties (domain -> range):")
    for kind in (OWL.ObjectProperty, OWL.DatatypeProperty):
        for p in sorted(g.subjects(RDF.type, kind)):
            dom, rng = g.value(p, RDFS.domain), g.value(p, RDFS.range)
            comment = g.value(p, RDFS.comment)
            lines.append(f"- {_q(p)}: {_q(dom) if dom else 'any'} -> {_q(rng) if rng else 'any'}"
                         + (f"  # {comment}" if comment else ""))
    money = ", ".join(sorted(_q(p) for p in monetary_properties()))
    lines.append(f"\nMonetary properties: {money}. Their currency is dg:currency on the invoice. "
                 "Never SUM or AVG them across currencies: GROUP BY or FILTER on dg:currency.")
    return "\n".join(lines)


def data_hints(store: GraphStore) -> str:
    """Real values from the graph, so the model can match 'Globex' to 'Globex Ltd'."""
    def values(sparql: str) -> list[str]:
        return sorted({r[0] for r in store.query(sparql)[1]})[:40]

    pre = "PREFIX dg: <https://example.org/docgraph/ontology#> "
    orgs = values(pre + "SELECT ?n WHERE { ?o dg:legalName ?n }")
    contracts = values(pre + "SELECT ?n WHERE { ?c dg:contractNumber ?n }")
    currencies = values(pre + "SELECT ?n WHERE { ?i dg:currency ?n }")
    return (f"Organization legal names: {', '.join(orgs)}\n"
            f"Contract numbers: {', '.join(contracts)}\n"
            f"Currencies present: {', '.join(currencies)}")


FEW_SHOT = """Q: Which contracts does Northwind Traders have, and with whom?
SPARQL:
PREFIX dg: <https://example.org/docgraph/ontology#>
SELECT ?contractNumber ?counterparty WHERE {
  ?c a dg:Contract ; dg:contractNumber ?contractNumber ; dg:hasParty ?nw, ?other .
  ?nw dg:legalName ?nwName . FILTER(CONTAINS(LCASE(?nwName), "northwind"))
  ?other dg:legalName ?counterparty . FILTER(?other != ?nw)
}

Q: What is the average invoice total in SGD?
SPARQL:
PREFIX dg: <https://example.org/docgraph/ontology#>
SELECT (AVG(?total) AS ?averageTotal) WHERE {
  ?i a dg:Invoice ; dg:totalAmount ?total ; dg:currency "SGD" .
}

Q: Which organizations have never issued an invoice?
SPARQL:
PREFIX dg: <https://example.org/docgraph/ontology#>
SELECT ?name WHERE {
  ?o a dg:Organization ; dg:legalName ?name .
  FILTER NOT EXISTS { ?i dg:issuedBy ?o }
}

Q: Which invoices list more than one line item?
SPARQL:
PREFIX dg: <https://example.org/docgraph/ontology#>
SELECT ?invoiceNumber (COUNT(?li) AS ?lines) WHERE {
  ?i a dg:Invoice ; dg:invoiceNumber ?invoiceNumber ; dg:hasLineItem ?li .
} GROUP BY ?invoiceNumber HAVING (COUNT(?li) > 1)"""


SPARQL_SYSTEM = """You translate business questions into SPARQL 1.1 over an RDF knowledge graph.
Rules:
- Use ONLY the classes and properties listed in the schema. Never invent terms.
- Always declare PREFIX dg: <https://example.org/docgraph/ontology#> (and xsd: if needed).
- SELECT or ASK only. Never INSERT, DELETE, LOAD, CLEAR or any update.
- Match organization names case-insensitively with CONTAINS(LCASE(?name), "...") on
  dg:legalName (or dg:alternateName for printed variants), never by exact IRI.
- Return human-readable values (invoice numbers, legal names, dates, amounts), not only IRIs.
- Dates are xsd:date literals, e.g. "2025-01-01"^^xsd:date. Amounts are xsd:decimal.
- Questions about missing values, mismatches or things that never happened ARE answerable:
  use FILTER NOT EXISTS { ... } or OPTIONAL + !BOUND(...).
- Set answerable=false ONLY when the question needs information the schema has no class or
  property for at all (weather, employees, stock prices). If in doubt, write the query."""


class SparqlDraft(BaseModel):
    answerable: bool = Field(True, description="False if the schema cannot answer this")
    sparql: str = Field("", description="The SPARQL query, or empty if not answerable")
    reasoning: str = Field("", description="One or two sentences on how the query works")


class GroundedAnswer(BaseModel):
    answer: str = Field(description="Answer using only the query results")
    supported: bool = Field(description="False if the results don't actually answer the question")


ANSWER_SYSTEM = """You answer a business question using ONLY the SPARQL results provided.
Do not add facts that are not in the results. If the results are empty, say no matching
data was found. Mention concrete values (numbers, names, dates). Be brief."""


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------
@dataclass
class CheckResult:
    ok: bool
    query: str  # possibly rewritten (LIMIT added)
    errors: list[str] = field(default_factory=list)
    query_type: str = ""


_STRING = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'')
_PREFIX_DECL = re.compile(r"PREFIX\s+([A-Za-z][\w-]*)?:\s*<([^>]+)>", re.I)
_PNAME = re.compile(r"(?<![\w<?$])([A-Za-z][\w-]*)?:([A-Za-z_][\w-]*)")
_IRI = re.compile(r"<(https?://[^>\s]+)>")
_LIMIT = re.compile(r"\bLIMIT\s+(\d+)\s*$", re.I)


def check_query(sparql: str) -> CheckResult:
    q = sparql.strip().rstrip(";").strip()
    errors: list[str] = []

    if re.search(r"\b(INSERT|DELETE|LOAD|CLEAR|DROP|CREATE|COPY|MOVE|ADD)\b",
                 _STRING.sub('""', q), re.I):
        return CheckResult(False, q, ["Only read-only SELECT or ASK queries are allowed."])

    try:
        parsed = prepareQuery(q)
    except Exception as e:  # noqa: BLE001 - surface any parse error to the model
        return CheckResult(False, q, [f"SPARQL syntax error: {e}"])

    qtype = parsed.algebra.name
    if qtype not in ("SelectQuery", "AskQuery"):
        errors.append(f"{qtype} is not allowed; use SELECT or ASK.")

    # Vocabulary check against the ontology.
    body = _STRING.sub('""', q)
    prefixes = {**STANDARD_PREFIXES, **{(p or ""): ns for p, ns in _PREFIX_DECL.findall(body)}}
    no_decls = _PREFIX_DECL.sub("", body)
    used = set()
    for pfx, local in _PNAME.findall(no_decls):
        ns = prefixes.get(pfx or "")
        if ns is None:
            errors.append(f"Undeclared prefix '{pfx}:'.")
            continue
        used.add(ns + local)
    used |= set(_IRI.findall(no_decls))

    known = declared_terms()
    for iri in sorted(used):
        if iri.startswith(str(DG)):
            if iri not in known:
                errors.append(f"dg:{iri[len(str(DG)):]} is not defined in the ontology.")
        elif iri.startswith(BASE):
            continue  # an instance IRI, e.g. a specific contract node
        elif not any(iri.startswith(ns) for ns in ALLOWED_NAMESPACES):
            errors.append(f"<{iri}> is outside the allowed vocabulary.")

    # Money: no SUM/AVG over monetary properties unless the query handles currency.
    money_used = used & monetary_properties()
    if money_used and re.search(r"\b(SUM|AVG)\s*\(", body, re.I) and str(DG.currency) not in used:
        names = ", ".join(sorted(_q(p) for p in money_used))
        errors.append(f"The query adds up {names} without dg:currency. Amounts in different "
                      "currencies can't be added: GROUP BY the invoice's dg:currency (and select it), "
                      "or FILTER to one currency.")

    # Bound result size.
    if qtype == "SelectQuery":
        m = _LIMIT.search(q)
        if not m:
            q = f"{q}\nLIMIT {DEFAULT_LIMIT}"
        elif int(m.group(1)) > MAX_LIMIT:
            q = _LIMIT.sub(f"LIMIT {MAX_LIMIT}", q)

    return CheckResult(not errors, q, errors, qtype)


LABEL_HINT = ("dg:legalName for organizations, dg:invoiceNumber for invoices, "
              "dg:contractNumber for contracts, dg:description for line items")


def check_results(res) -> list[str]:
    """Checks on what a query returned. Syntax can be valid and the answer still useless."""
    rows = list(res)
    if not rows:
        return []
    errors = []
    for i, var in enumerate(res.vars):
        col = [r[i] for r in rows]
        if all(v is None for v in col):
            errors.append(f"?{var} is selected but never bound in the WHERE clause, so it is always "
                          "empty. Bind it, or select the variable that holds the value.")
        elif all(isinstance(v, URIRef) and str(v).startswith(BASE) for v in col if v is not None):
            errors.append(f"?{var} returns node identifiers, not readable values. Join the label "
                          f"property ({LABEL_HINT}) and select that instead.")
    return errors


# ---------------------------------------------------------------------------
# The ask loop
# ---------------------------------------------------------------------------
@dataclass
class AskResult:
    question: str
    sparql: str | None
    attempts: int
    rejected: list[list[str]]  # guardrail errors per failed attempt
    columns: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    ask_value: bool | None = None
    answer: str | None = None
    answerable: bool = True
    error: str | None = None


def generate_sparql(question: str, store: GraphStore, llm: StructuredLLM,
                    max_attempts: int = 3, as_of: date | None = None) -> AskResult:
    as_of = as_of or date.today()
    base = (f"Schema:\n{schema_description()}\n\nValues in the data:\n{data_hints(store)}\n\n"
            f"Today's date: {as_of.isoformat()}\n\nExamples:\n{FEW_SHOT}\n\nQ: {question}")
    rejected: list[list[str]] = []
    prompt = base
    for attempt in range(1, max_attempts + 1):
        draft = llm.structured(SparqlDraft, SPARQL_SYSTEM, prompt)
        if not draft.answerable:
            return AskResult(question, None, attempt, rejected, answerable=False,
                             answer=draft.reasoning or "This question can't be answered from the graph.",
                             error=f"declined: {draft.reasoning}")
        check = check_query(draft.sparql)
        errors = check.errors
        if check.ok:
            try:
                res = store.graph.query(check.query)
            except Exception as e:  # noqa: BLE001 - runtime errors go back to the model too
                errors = [f"Query failed at execution: {e}"]
            else:
                out = AskResult(question, check.query, attempt, rejected)
                if check.query_type == "AskQuery":
                    out.ask_value = bool(res.askAnswer)
                    return out
                errors = check_results(res)
                if not errors:
                    out.columns, out.rows = store.query(check.query)
                    return out
        rejected.append(errors)
        prompt = (f"{base}\n\nYour previous query was rejected:\n{draft.sparql}\n\nProblems:\n- "
                  + "\n- ".join(errors) + "\n\nWrite a corrected query.")
    return AskResult(question, None, max_attempts, rejected,
                     error="No valid query after retries.")


def answer_question(question: str, store: GraphStore, llm: StructuredLLM,
                    as_of: date | None = None) -> AskResult:
    result = generate_sparql(question, store, llm, as_of=as_of)
    if result.sparql is None:
        return result
    if result.ask_value is not None:
        table = f"ASK result: {result.ask_value}"
    else:
        shown = result.rows[:MAX_ROWS_TO_LLM]
        table = " | ".join(result.columns) + "\n" + "\n".join(" | ".join(r) for r in shown)
        if len(result.rows) > len(shown):
            table += f"\n... ({len(result.rows)} rows in total)"
    ans = llm.structured(GroundedAnswer, ANSWER_SYSTEM,
                         f"Question: {question}\n\nSPARQL:\n{result.sparql}\n\nResults:\n{table}")
    result.answer = ans.answer if ans.supported else f"(Results may not answer the question.) {ans.answer}"
    return result
