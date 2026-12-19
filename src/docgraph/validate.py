"""SHACL validation and review routing.

Runs ontology/shapes.ttl over the whole graph (with the ontology for RDFS
subclass inference), turns the SHACL report into findings, attaches each finding to
the document it concerns, and routes every document:

- any Violation            -> detailed_review
- Warnings only            -> fast_review
- clean, confidence < 0.8  -> fast_review
- clean, confidence >= 0.8 -> auto_approve
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field

from pyshacl import validate as shacl_validate
from rdflib import Graph, URIRef
from rdflib.namespace import RDF, SH

from .mapping import BASE
from . import ontology_files
from .store import DG, GraphStore, _short

AUTO_APPROVE_CONFIDENCE = 0.8


@dataclass
class Finding:
    focus: str
    severity: str  # Violation | Warning | Info
    message: str
    path: str | None = None
    value: str | None = None


@dataclass
class DocumentRoute:
    document: str
    doc_type: str
    source_file: str
    confidence: float
    route: str
    findings: list[Finding] = field(default_factory=list)


def _shorten(text: str) -> str:
    return text.replace(BASE, "")


def shapes_graph() -> Graph:
    return ontology_files.shapes_graph()


def run_shacl(store: GraphStore, shapes: Graph | None = None,
              ont: Graph | None = None, data: Graph | None = None) -> tuple[bool, Graph, list[Finding]]:
    """Validate the store's graph. `shapes`/`ont`/`data` let callers test candidate
    versions (e.g. a proposed ontology change) without writing anything."""
    conforms, report, _ = shacl_validate(
        data if data is not None else store.graph,
        shacl_graph=shapes if shapes is not None else shapes_graph(),
        ont_graph=ont if ont is not None else ontology_files.ontology_graph(),
        inference="rdfs",
        advanced=True,
        allow_warnings=True,
    )
    findings = []
    for r in report.subjects(RDF.type, SH.ValidationResult):
        sev = report.value(r, SH.resultSeverity)
        msg = report.value(r, SH.resultMessage)
        findings.append(Finding(
            focus=str(report.value(r, SH.focusNode)),
            severity=str(sev).rsplit("#", 1)[-1],
            message=_shorten(str(msg)) if msg else "",
            path=_short(report.value(r, SH.resultPath)) or None,
            value=_short(report.value(r, SH.value)) or None,
        ))
    return conforms, report, findings


def _documents_for(store: GraphStore, focus: str) -> list[URIRef]:
    """The document(s) a finding belongs to."""
    g, node = store.graph, URIRef(focus)
    types = set(g.objects(node, RDF.type))
    if DG.Invoice in types or DG.Contract in types:
        return [node]
    if DG.LineItem in types:
        return list(g.subjects(DG.hasLineItem, node))
    if DG.Organization in types:
        docs = []
        for p in (DG.issuedBy, DG.billedTo, DG.hasParty):
            docs.extend(g.subjects(p, node))
        return docs
    return []


def node_labels(store: GraphStore) -> list[tuple[str, str]]:
    """(short id, readable name) for every named node, longest id first."""
    g, out = store.graph, []
    for p in (DG.invoiceNumber, DG.contractNumber, DG.legalName):
        for s, o in g.subject_objects(p):
            out.append((_short(s), str(o)))
    return sorted(out, key=lambda x: -len(x[0]))


def readable(message: str, labels: list[tuple[str, str]]) -> str:
    for nid, name in labels:
        message = message.replace(nid, name)
    return message


def route_documents(store: GraphStore, findings: list[Finding]) -> list[DocumentRoute]:
    g = store.graph
    labels = node_labels(store)
    findings = [Finding(f.focus, f.severity, readable(f.message, labels), f.path, f.value) for f in findings]
    by_doc: dict[URIRef, list[Finding]] = defaultdict(list)
    for f in findings:
        for d in _documents_for(store, f.focus):
            by_doc[d].append(f)

    routes = []
    for cls, kind in ((DG.Contract, "contract"), (DG.Invoice, "invoice")):
        for doc in sorted(g.subjects(RDF.type, cls)):
            fs = list(by_doc.get(doc, []))
            fs += [Finding(focus=str(doc), severity="Warning",
                           message=f"Extracted value not found in the source document: {v}")
                   for v in sorted(str(x) for x in g.objects(doc, DG.ungroundedValue))]
            conf = float(g.value(doc, DG.extractionConfidence) or 0)
            sevs = {f.severity for f in fs}
            if "Violation" in sevs:
                route = "detailed_review"
            elif "Warning" in sevs or conf < AUTO_APPROVE_CONFIDENCE:
                route = "fast_review"
            else:
                route = "auto_approve"
            routes.append(DocumentRoute(
                document=_short(doc),
                doc_type=kind,
                source_file=str(g.value(doc, DG.sourceFile) or ""),
                confidence=conf,
                route=route,
                findings=[Finding(**{**asdict(f), "focus": _short(URIRef(f.focus))}) for f in fs],
            ))
    return routes
