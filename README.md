# DocGraph

DocGraph turns business documents (invoices and contracts as PDFs, scans or text) into an RDF knowledge graph. Each document is extracted into a typed record and mapped to JSON-LD against a small OWL ontology. All documents are then loaded into one graph, and that graph is validated with SHACL. Documents that fail validation go to a human review queue. Documents that pass are auto-approved.

It started as Project 14 of the BASWE guide, a document processor with OCR, LLM extraction and validation. The difference here is that the output is a graph rather than a table of rows. That lets validation span several documents ("is the issuer actually a party to the contract this invoice cites?"), and every vendor shows up as one node, whichever way its name is printed.

```mermaid
flowchart LR
    A[PDF / scan / text] -->|PyMuPDF, Tesseract| B[plain text]
    B -->|LLM + instructor<br/>or offline regex| C[Pydantic record]
    C -->|entity resolution| D[JSON-LD<br/>context.jsonld]
    D --> E[(RDF graph<br/>graph.ttl)]
    E -->|SPARQL UPDATE| E
    E -->|pySHACL + shapes.ttl| F{route}
    F --> G[auto_approve]
    F --> H[fast_review]
    F --> I[detailed_review]
    E -->|SPARQL| J[queries/*.rq]
```

![The knowledge graph built from the sample documents. Invoices ringed red or amber were sent to review by SHACL.](docs/graph.png)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

docgraph ingest samples            # offline extractor, no API key needed
docgraph queries                   # list saved SPARQL queries
docgraph query spend_by_vendor
docgraph visualize                 # interactive picture of the graph in your browser
pytest
```

To use an LLM, set the provider's API key and pass a model:

```bash
pip install -e ".[llm]"
export OPENAI_API_KEY=...            # or ANTHROPIC_API_KEY
docgraph ingest samples --extractor openai/gpt-4o-mini
docgraph ingest samples --extractor anthropic/claude-haiku-5-5
docgraph ingest samples --extractor ollama/llama3.1   # local, no key
```

The offline extractor is a regex baseline for the bundled samples only. It exists so tests and the demo run anywhere.

Scanned PDFs and images need Tesseract (`brew install tesseract`, then `pip install -e ".[ocr]"`).

## Ask the graph in plain English

```bash
docgraph ask "How much have we been invoiced in total by Globex?"
docgraph ask "Which vendors billed us under a contract they are not a party to?"
docgraph eval-ask          # score against 24 reference questions
docgraph eval-ask --holdout  # 12 questions never used for tuning
```

This needs an LLM, set via `DOCGRAPH_EXTRACTOR` in `.env` or `--model`. The model writes SPARQL. The query runs against the graph, and the model then phrases the answer **only from the rows returned**. It never answers from its own knowledge.

Before any generated query runs, it passes through guardrails grounded in the ontology (`src/docgraph/nl2sparql.py`):

| Check | Catches |
|---|---|
| Parses as SPARQL 1.1 | syntax errors |
| SELECT / ASK only | updates, deletes, CONSTRUCT |
| Every `dg:` term is declared in `docgraph.ttl`; no other vocabularies | made-up properties such as `dg:vendorRevenue`, the most common text-to-SPARQL failure |
| LIMIT added if missing (100), clamped at 1000 | unbounded result sets |

Once a query runs, two more checks look at **what it returned**:

| Check | Catches |
|---|---|
| A selected column is always empty | variables that are selected but never bound (`SELECT ?issuer` while the value sits in `?org`) |
| A column holds only node IRIs | `org/globex` returned where the question wants "Globex Ltd" |

A rejected query goes back to the model with the reasons, up to 3 attempts. The prompt includes the ontology itself (classes, properties, domains and ranges, generated from `docgraph.ttl`) and real values from the graph (organization names, contract numbers), so "Globex" can be matched to "Globex Ltd".

**Evaluation.** `evals/ask_questions.json` has 24 questions with reference SPARQL. They cover aggregates, cross-document joins, negation, date logic, an ASK question, and one out-of-scope question the system must decline. Scoring is by *execution match*: a generated query passes if it returns the same answer as the reference, however it's written. Results are saved to `data/ask_eval_<model>.json`.

`evals/ask_questions_holdout.json` holds 12 more questions that were **not** used when tuning the prompt and the checks (`docgraph eval-ask --holdout`). The held-out score is the honest one to quote.

| Version | Model | Main set (24) | Held-out (12) |
|---|---|---|---|
| v1: syntax and vocabulary checks only | openai/gpt-4o-mini | 18/24 (75%) | not run |
| v2: + result checks, clearer rule for when to decline | openai/gpt-4o-mini | 22/24 (92%) | **11/12 (92%)** |
| v2 (main set run after v3) | openai/gpt-4.1 | **24/24 (100%)**, including q21 | **12/12 (100%)** |
| v2 | openai/gpt-6.2-sol (via Responses API) | _run_ | 11/12 (92%)* |

\* gpt-6.2-sol's one "failure" (h04) is arguably better than the reference answer. Asked for the total value of invoices under Net 45 contracts, it summed by currency and returned USD 11,100. That left out UMB-4001, whose currency is missing. The reference adds that invoice's 436 to the USD total, which mixes an amount of unknown currency into a dollar figure. The score is left as measured, since this is the held-out set. The lesson went back into the system (v3):

- **Ontology (0.1.1):** the money properties (`totalAmount`, `taxAmount`, `lineTotal`, `unitPrice`) are annotated with `dg:currencyGivenBy dg:currency`, so the rule lives in the model, not in code.
- **Guardrail:** a generated query that uses SUM or AVG on any property with that annotation, but never mentions `dg:currency`, is rejected: "amounts in different currencies can't be added". The list of money properties is read from the ontology, so a new monetary property is covered automatically.
- **Reference answers:** q02, q23 and h04 now group by currency. h04's reference now matches gpt-6.2-sol's answer.
- **Data side:** this was already covered. SHACL flags any invoice without a currency, so UMB-4001 goes to review and is not silently counted.

Scores above were measured before v3. Rerun both sets to compare.

After v2, one main-set failure (q08) turned out to be the reference answer's fault: it demanded the invoice amount, but the question doesn't ask for it. The model's query was correct. The reference was relaxed and the change is recorded here, so v2 is 23/24 with the fixed reference.

Known remaining failures (left unfixed on purpose):
- **q21, quantifier error** (gpt-4o-mini only; gpt-4.1 gets it right). Asked "which vendors billed under a contract they are not a party to", the model wrote `FILTER(?party != ?vendor)` ("some party isn't the vendor") instead of `FILTER NOT EXISTS` ("no party is the vendor"), so nearly every invoice matched. The query is valid, uses the right vocabulary and returns readable values, so none of the checks can catch it. This "some vs. none" confusion is a well-known text-to-SPARQL failure.
- **h10, zero vs. absent.** "Tax charged" was read as "has a tax field" instead of "tax > 0". This is in the held-out set, so it is deliberately not tuned for.

What v1 got wrong, and the fix for each:
- returned node IRIs instead of names (2 questions) → result check
- selected a variable it never bound (1) → result check
- declined every "missing" or "mismatch" question as unanswerable (3) → prompt now says these are answerable with `FILTER NOT EXISTS`, plus one example

## Confidence comes from evidence, not from the model

Routing originally relied on the model's self-reported confidence. That turned out to be useless: gpt-4o-mini said 1.0 for every invoice and left the field empty for contracts, so they fell back to a 0.5 default. The same clean document could also be routed differently on two runs.

Confidence is now computed by `src/docgraph/confidence.py`. **Every extracted value is checked against the source text**: identifiers and names ignoring case and punctuation, dates in any common format, amounts by numeric value (1,182.65 = 1182.65). The score is the share of values found, minus 0.1 per missing key field. Any value that can't be found is stored on the document (`dg:ungroundedValue`) and shown to the reviewer by name, e.g. *"Extracted value not found in the source document: currency = USD"*. A value that isn't in the document is how a hallucination shows up, and SHACL alone can't catch it, because "USD" is a perfectly valid currency code.

Routing is now deterministic: the same document gets the same route whichever model extracted it.

**LLMs don't always respect the schema.** In one gpt-4o-mini run, "Contract Ref: C-2025-014" came back as an *additional field* instead of `contract_reference`. UMB-4001 was then never linked to its contract, and its "issuer is not a party" violation **silently disappeared**. The unmapped-fields report gave it away by listing "contract reference", a field the schema already has. A deterministic `reconcile()` step now runs after every extraction: additional fields whose label names a core field are moved into that field (or dropped as duplicates), and derivable fields like subtotals are dropped. A regression test reproduces the exact failure.

## Evolving the ontology

Businesses change, and documents start printing things the ontology has no term for. DocGraph notices, proposes the change, and applies it only after a human approves.

```bash
docgraph ingest samples/batch2                      # 3 invoices that print a PO number (and one a delivery date)
#   Fields the ontology has no property for: 'purchase order number' on 3 document(s) ...
docgraph evolve propose                             # draft proposals
docgraph evolve show invoice-purchaseOrderNumber    # exact change + dry-run check
docgraph evolve approve invoice-purchaseOrderNumber # apply it
docgraph evolve reject invoice-deliveryDate --reason "Tracked in the logistics system"
```

What happens at each step:

1. **Detect.** Extraction returns every labelled value it can't place (`additional_fields`). If no ontology property covers a value, it goes to `data/unmapped_fields.json` and is not silently dropped.
2. **Propose.** Variants of a label are merged ("Purchase Order No.", "PO Number" and "P.O. #" all become `purchaseOrderNumber`). The datatype is inferred from the values (date, decimal or string), and so is the cardinality (at most one per document). Proposals are stored in `ontology/proposals/`, so they can be reviewed in a pull request.
3. **Check (dry run).** The candidate ontology and shapes must parse, the term must be new, and the class must exist. The new rules are then run against **all existing data**. Because the property is optional (no `sh:minCount`), no existing document may gain a single finding, and if one would, approval is refused. Values to be backfilled are validated as well. A value that can't be parsed (say "early June" for a date) is reported as a data problem.
4. **Apply.** One approval updates `docgraph.ttl`, `shapes.ttl` and `context.jsonld` together. The ontology version goes up by one minor step (0.1.1 → 0.2.0, with `owl:priorVersion`), `ontology/CHANGELOG.md` gets an entry, and values from documents already ingested are backfilled.
5. **No code changes.** Extraction maps printed fields to properties through their `dg:printedLabel` annotations, and question answering reads the ontology. So the next invoice with "PO No." populates `dg:purchaseOrderNumber`, and `docgraph ask "Which invoice has purchase order PO-7790?"` works straight away.

This is the Ontology Builder ↔ knowledge graph loop in miniature: design-time changes reach the live graph, consistently, without breaking existing data.

## Layout

| Path | What it is |
|---|---|
| `ontology/docgraph.ttl` | OWL ontology: `Invoice`, `Contract`, `Organization`, `LineItem` and their properties. Aligned to schema.org with `skos:closeMatch`. |
| `ontology/context.jsonld` | JSON-LD context. Maps plain JSON keys to ontology IRIs and datatypes. |
| `ontology/shapes.ttl` | SHACL shapes. Covers cardinality, datatypes, arithmetic and cross-document rules. |
| `src/docgraph/` | `ingest` → `extract` → `resolve` → `mapping` → `store` → `validate`, plus `pipeline` and `cli`. |
| `queries/` | Saved SPARQL queries. |
| `samples/batch2/` | Invoices that print fields the ontology lacks, for the evolution demo. |
| `ontology/proposals/`, `ontology/CHANGELOG.md` | Ontology change proposals and decisions (created by `docgraph evolve`). |
| `evals/` | Reference questions for scoring natural-language question answering. |
| `samples/` | Four contracts and seven invoices, each with a planted issue (see below). |
| `data/` | Output: `graph.ttl`, one JSON-LD file per document, `validation_report.ttl` (the SHACL report) and `review_queue.json`. |
| `docs/adr/` | Design decisions and the reasons for them. |

## What the samples demonstrate

| Document | Planted issue | Caught by | Route |
|---|---|---|---|
| INV-1001 (ACME Corp.) | none | — | auto_approve |
| INV-1002 (Acme Corporation) | issued after contract C-2024-001 expired | SHACL warning, cross-document | fast_review |
| GX-2001 (Globex) | line items + tax ≠ total | SHACL SPARQL constraint | detailed_review |
| GX-2002 (GLOBEX LIMITED) | due in 90 days, contract says Net 45 | `late_payment_terms.rq` | auto_approve* |
| IT-3001 (Initech, LLC) | due date before issue date, outside contract term | SHACL violation + warning | detailed_review |
| UMB-4001 (Umbrella) | no currency, and the issuer is not a party to the cited contract | SHACL violation ×2 | detailed_review |
| SOY-5001 (Soylent) | cites a contract that doesn't exist | SHACL warning | fast_review |
| C-2026-002 (Hooli) | no invoices billed against it | `contracts_without_invoices.rq` | auto_approve |

\* Late payment terms are a business-policy question, so they live in a query and not a shape. If the policy should block approval, move the query into `shapes.ttl` as a SPARQL constraint. No code change is needed.

Entity resolution merges `ACME Corp.` and `Acme Corporation`, `GLOBEX LIMITED` and `Globex Ltd`, and `Initech, LLC` and `Initech LLC`. Spend per vendor is therefore correct (`docgraph query vendor_aliases` shows the evidence).

## How to change things

- **Add a rule.** Add a shape or `sh:sparql` constraint to `shapes.ttl`, then run `docgraph validate`. Re-extraction isn't needed. Severity is set per shape, so warnings go in a shape with `sh:severity sh:Warning`.
- **Add a property.** Declare it in `docgraph.ttl`, add a term to `context.jsonld`, add the field to the Pydantic schema and `mapping.py`, and bump `owl:versionInfo`. `test_context_terms_resolve_to_ontology` fails if a context term points to an undeclared IRI.
- **Add a document type.** Follow the same steps with a new class, schema and shape.
- **Use a real triple store.** `data/graph.ttl` is standard Turtle. It loads into Oxigraph, Apache Jena Fuseki or the SAP HANA Cloud knowledge graph engine, and the queries in `queries/` are plain SPARQL 1.1.

## Status

This is v0.1. It covers the core path end to end. See `docs/ROADMAP.md` for what's next: the review UI, the feedback loop from reviewer corrections, natural-language-to-SPARQL, and a Fuseki/Oxigraph backend.
