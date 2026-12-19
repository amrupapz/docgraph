# ADR 0001: Store extractions as an RDF graph validated with SHACL

Status: accepted · v0.1

## Context

The reference design (BASWE Project 14) stores each extracted document as a row and checks business rules in Pydantic validators. That works for rules about a single document, such as "the total is positive" or "the date parses". It breaks down for rules that span documents:

- Is the invoice issuer a party to the contract it cites?
- Was the invoice issued inside that contract's term?
- What is the total spend with a vendor that appears under three different spellings?

In a row store these become ad-hoc joins in application code, and the rules are hidden inside Python.

## Decision

1. **The ontology is the schema.** It is written in OWL as Turtle (`ontology/docgraph.ttl`) and aligned to schema.org with `skos:closeMatch`. `closeMatch` is used rather than `owl:equivalentClass` to avoid claiming more than we mean.
2. **JSON-LD is the interchange format.** Extractions are mapped to JSON-LD through one context file, so each document is still readable JSON while being valid RDF.
3. **Validation rules are SHACL, not code.** Cardinality, datatypes, arithmetic (line items + tax = total) and cross-document checks are SPARQL-based constraints in `shapes.ttl`. Rules can be read, reviewed and changed without touching Python.
4. **Severity drives routing.** A Violation sends the document to detailed review. A Warning sends it to fast review. A clean document with high extraction confidence is auto-approved.
5. **Entity resolution happens before graph insertion.** Each real organization gets one IRI. Every printed variant is kept as `dg:alternateName`, so the merge can be audited.
6. **Extraction stays unaware of the graph.** Pydantic schemas describe the document as printed. Identity and linking (`dg:governedBy`) are done afterwards, the linking with a SPARQL UPDATE, so ingest order doesn't matter.

## Consequences

- Cross-document questions are single SPARQL queries (`queries/`).
- The graph is portable. Turtle, JSON-LD and SPARQL 1.1 load into any standards-compliant store, including SAP HANA Cloud's knowledge graph engine.
- An rdflib graph in memory is fine for thousands of documents, not millions. The `GraphStore` interface is small, so moving to Oxigraph or Fuseki is a contained change.
- SHACL with RDFS inference over the whole graph re-validates everything on each run. That is simple and correct at this scale. Incremental validation would need focus-node targeting.
