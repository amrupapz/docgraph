"""RDF store.

An rdflib graph persisted as Turtle. That's enough for a portfolio-sized corpus and
keeps the repo runnable with no services. Everything goes through standard formats
(JSON-LD in, Turtle out, SPARQL 1.1 for query and update), so the same data loads
into Oxigraph, Apache Jena Fuseki or SAP HANA Cloud's knowledge graph engine.
"""

from __future__ import annotations

import json
from pathlib import Path

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from .mapping import BASE
from .ontology_files import path as ontology_path
from .resolve import OrgResolver

DG = Namespace("https://example.org/docgraph/ontology#")
ID = Namespace(BASE)


class GraphStore:
    def __init__(self, path: str | Path = "data/graph.ttl"):
        self.path = Path(path)
        self.graph = Graph()
        self.graph.bind("dg", DG)
        self.graph.bind("id", ID)
        if self.path.exists():
            self.graph.parse(self.path, format="turtle")

    # -- persistence --------------------------------------------------------
    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.graph.serialize(self.path, format="turtle")

    def __len__(self) -> int:
        return len(self.graph)

    # -- writes -------------------------------------------------------------
    def remove_document(self, doc_iri: str) -> None:
        """Drop a document node and its line items so a re-ingest replaces them."""
        prefix = doc_iri + "/line/"
        for s in {s for s in self.graph.subjects() if isinstance(s, URIRef)}:
            if str(s) == doc_iri or str(s).startswith(prefix):
                self.graph.remove((s, None, None))

    def add_jsonld(self, doc: dict) -> None:
        self.graph.parse(data=json.dumps(doc), format="json-ld", base=BASE)

    def write_org_names(self, resolver: OrgResolver) -> None:
        """Set exactly one canonical dg:legalName per organization."""
        for org in resolver.orgs.values():
            node = ID[f"org/{org.iri_slug}"]
            self.graph.remove((node, DG.legalName, None))
            self.graph.add((node, DG.legalName, Literal(org.legal_name)))  # plain literal == xsd:string in RDF 1.1

    def link_contracts(self) -> int:
        """Resolve printed contract references to contract nodes. Returns links added."""
        before = len(self.graph)
        self.graph.update("""
            PREFIX dg: <https://example.org/docgraph/ontology#>
            INSERT { ?inv dg:governedBy ?c }
            WHERE {
                ?inv a dg:Invoice ; dg:contractReference ?ref .
                ?c a dg:Contract ; dg:contractNumber ?num .
                FILTER (UCASE(STR(?ref)) = UCASE(STR(?num)))
            }""")
        return len(self.graph) - before

    # -- reads --------------------------------------------------------------
    def seed_resolver(self, resolver: OrgResolver) -> None:
        rows = self.graph.query("""
            PREFIX dg: <https://example.org/docgraph/ontology#>
            SELECT ?org ?legal (GROUP_CONCAT(?alt; separator="\\u0001") AS ?alts)
            WHERE { ?org a dg:Organization ; dg:legalName ?legal .
                    OPTIONAL { ?org dg:alternateName ?alt } }
            GROUP BY ?org ?legal""")
        for org, legal, alts in rows:
            slug = str(org).rsplit("/", 1)[-1]
            names = set(str(alts).split("\u0001")) if alts else set()
            resolver.seed(slug, str(legal), names - {""})

    def query(self, sparql: str) -> tuple[list[str], list[list[str]]]:
        res = self.graph.query(sparql)
        cols = [str(v) for v in res.vars]
        rows = [[_short(v) for v in row] for row in res]
        return cols, rows

    def with_ontology(self) -> Graph:
        g = Graph()
        g.parse(ontology_path("docgraph.ttl"), format="turtle")
        for t in self.graph:
            g.add(t)
        return g


def _short(v) -> str:
    if v is None:
        return ""
    s = str(v)
    return s[len(BASE):] if s.startswith(BASE) else s


__all__ = ["GraphStore", "DG", "ID", "RDF"]
