# Roadmap

Day numbers follow the 14-day plan.

## Done in v0.1 (days 1–8, core path)
- [x] Ingestion: text, native PDF (PyMuPDF), OCR fallback per page (Tesseract)
- [x] Pydantic extraction schemas for invoices and contracts
- [x] LLM extractor through instructor (OpenAI / Anthropic / Ollama) plus an offline regex baseline
- [x] OWL ontology, JSON-LD context, schema.org alignment
- [x] Entity resolution: suffix and case normalization, fuzzy matching, tolerance for OCR typos
- [x] Contract linking with SPARQL UPDATE
- [x] SHACL shapes: cardinality, datatypes, arithmetic and cross-document rules, split by severity
- [x] Review routing → `review_queue.json`
- [x] Six saved SPARQL queries and a CLI
- [x] Tests: ontology artifacts, resolver, mapping round-trip, routing, idempotent re-ingest

## Done in v0.2
- [x] Natural-language questions → SPARQL with ontology-grounded guardrails, retry with feedback, answers grounded in result rows
- [x] 24-question evaluation set scored by execution match (`docgraph eval-ask`)
- [x] Fixed: strings stored as plain literals, so queries like `dg:currency "USD"` match (RDF 1.1 treats these as equal; rdflib doesn't)

## Done in v0.3
- [x] `docgraph visualize`: interactive graph with review status
- [x] Money guardrail: properties annotated `dg:currencyGivenBy`; SUM/AVG must handle currency
- [x] **Ontology evolution** (`docgraph evolve`): unmapped printed fields → proposals (label variants merged, datatype and cardinality inferred) → dry-run compatibility check → human approval → ontology, shapes and context updated together, minor version bump, changelog, backfill. Extraction and question answering pick up approved terms with no code change.

## Next
- [ ] **Days 9–10, review UI** (Streamlit): document image next to the extracted fields; SHACL findings highlighted; edits written back as triples with `prov:` provenance (who changed what, and when)
- [ ] **Feedback loop:** reviewer corrections become few-shot examples and regression cases
- [ ] **Days 11–12, API** (FastAPI): `POST /ingest`, `GET /documents/{id}` (JSON-LD), `POST /sparql` (read-only), `GET /review-queue`
- [ ] **Evolution, round two:** proposals for new *classes* and object properties (e.g. `dg:PurchaseOrder` as a node linked to invoices, promoted from the string property), and non-additive changes (rename, deprecate with `owl:deprecated`) with a migration step
- [ ] **Triple store backend:** Oxigraph or Fuseki in docker-compose; optional loader for the SAP HANA Cloud knowledge graph engine
- [ ] **Days 13–14:** Dockerfile and docker-compose, an LLM accuracy eval on hand-labelled samples, scanned sample PDFs, a 3-minute demo video
