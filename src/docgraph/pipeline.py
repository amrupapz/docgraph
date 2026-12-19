"""End-to-end pipeline: files -> text -> typed record -> JSON-LD -> RDF -> SHACL -> routes."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from .confidence import score
from .extract import Extractor, reconcile
from .ingest import iter_documents, load_text
from .mapping import BASE, document_iri, to_jsonld, unmapped_fields
from .resolve import OrgResolver
from .schemas import ExtractedDocument
from .store import GraphStore
from .validate import DocumentRoute, run_shacl, route_documents

log = logging.getLogger("docgraph")


@dataclass
class RunSummary:
    processed: int
    skipped: list[str]
    triples: int
    contract_links: int
    conforms: bool
    routes: list[DocumentRoute]
    unmapped: dict[str, int] | None = None  # normalized label -> documents

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.routes:
            out[r.route] = out.get(r.route, 0) + 1
        return out


def ingest_folder(
    folder: str | Path,
    extractor: Extractor,
    data_dir: str | Path = "data",
) -> RunSummary:
    data_dir = Path(data_dir)
    jsonld_dir = data_dir / "jsonld"
    jsonld_dir.mkdir(parents=True, exist_ok=True)

    store = GraphStore(data_dir / "graph.ttl")
    resolver = OrgResolver()
    store.seed_resolver(resolver)

    unmapped_path = data_dir / "unmapped_fields.json"
    unmapped = json.loads(unmapped_path.read_text()) if unmapped_path.exists() else []

    processed, skipped = 0, []
    for path in iter_documents(folder):
        try:
            text, meta = load_text(path)
            doc_type = extractor.classify(text)
            if doc_type == "unknown":
                skipped.append(f"{path.name}: could not classify")
                continue
            record = extractor.extract(text, doc_type)
        except Exception as e:  # one bad file must not stop the batch
            log.warning("extraction failed for %s: %s", path.name, e)
            skipped.append(f"{path.name}: {e}")
            continue

        record, notes = reconcile(record)
        for n in notes:
            log.info("%s: %s", path.name, n)
        conf = score(record, text)
        doc = ExtractedDocument(source_file=path.name, extracted_by=extractor.name, record=record,
                                confidence=conf.score, ungrounded=conf.ungrounded)
        jsonld = to_jsonld(doc, resolver)
        (jsonld_dir / f"{path.stem}.jsonld").write_text(json.dumps(jsonld, indent=2))

        store.remove_document(document_iri(jsonld))
        store.add_jsonld(jsonld)
        unmapped = [u for u in unmapped if u["source_file"] != path.name]
        unmapped += unmapped_fields(doc, document_iri(jsonld)[len(BASE):])
        processed += 1

    store.write_org_names(resolver)
    links = store.link_contracts()
    store.save()
    unmapped_path.write_text(json.dumps(unmapped, indent=2))

    summary = validate_store(store, data_dir)
    summary.processed, summary.skipped, summary.contract_links = processed, skipped, links
    counts: dict[str, set] = {}
    for u in unmapped:
        counts.setdefault(u["normalized"], set()).add(u["document"])
    summary.unmapped = {k: len(v) for k, v in sorted(counts.items())}
    return summary


def validate_store(store: GraphStore, data_dir: str | Path = "data") -> RunSummary:
    data_dir = Path(data_dir)
    conforms, report, findings = run_shacl(store)
    routes = route_documents(store, findings)
    report.serialize(data_dir / "validation_report.ttl", format="turtle")
    (data_dir / "review_queue.json").write_text(
        json.dumps([asdict(r) for r in routes], indent=2)
    )
    return RunSummary(0, [], len(store), 0, conforms, routes)
