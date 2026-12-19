"""Ontology evolution: unmapped fields -> proposal -> human approval -> consistent change.

    docgraph evolve propose      draft proposals from data/unmapped_fields.json
    docgraph evolve show ID      the exact change, the evidence, and a dry-run check
    docgraph evolve approve ID   apply it everywhere, bump the version, backfill, re-validate
    docgraph evolve reject ID    record the decision so it isn't proposed again

A proposal adds one optional datatype property to one class. Applying it touches
three artifacts together: the ontology (docgraph.ttl), the shapes (shapes.ttl) and
the JSON-LD context. Extraction and mapping need no code change: they read the
ontology (see extensions.py).

Before anything is written, a compatibility check runs the candidate ontology and
shapes against the current graph. The change is additive and optional (no
sh:minCount), so existing documents must not gain a single new finding; if they
would, approval is refused. Backfilled values are validated too, and any that fail
(e.g. an unparseable date) are reported as data problems for review.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from . import ontology_files
from .extensions import DG_NS, property_name
from .mapping import BASE
from .store import GraphStore
from .validate import Finding, _documents_for, run_shacl

XSD_SHORT = {str(XSD.string): "xsd:string", str(XSD.date): "xsd:date", str(XSD.decimal): "xsd:decimal"}


# ---------------------------------------------------------------------------
# Proposals
# ---------------------------------------------------------------------------
@dataclass
class Proposal:
    id: str
    property: str  # local name, e.g. purchaseOrderNumber
    label: str  # normalized label, e.g. "purchase order number"
    domain: str  # class local name, e.g. Invoice
    datatype: str  # full XSD IRI
    max_count: int | None
    printed_labels: list[str]
    comment: str
    evidence: list[dict]  # {document, source_file, label, value}
    status: str = "pending"  # pending | approved | rejected
    created: str = ""
    decided: str | None = None
    reason: str | None = None
    version: str | None = None  # ontology version that introduced it

    @property
    def iri(self) -> str:
        return DG_NS + self.property


def proposals_dir() -> Path:
    return ontology_files.ontology_dir() / "proposals"


def load_proposals() -> list[Proposal]:
    d = proposals_dir()
    return [Proposal(**json.loads(p.read_text())) for p in sorted(d.glob("*.json"))] if d.exists() else []


def get_proposal(pid: str) -> Proposal:
    p = proposals_dir() / f"{pid}.json"
    if not p.exists():
        raise KeyError(f"No proposal '{pid}'. Run `docgraph evolve list`.")
    return Proposal(**json.loads(p.read_text()))


def save_proposal(p: Proposal) -> None:
    proposals_dir().mkdir(parents=True, exist_ok=True)
    (proposals_dir() / f"{p.id}.json").write_text(json.dumps(asdict(p), indent=2) + "\n")


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def infer_datatype(values: list[str]) -> str:
    def is_date(v):
        try:
            date.fromisoformat(v.strip())
            return True
        except ValueError:
            return False

    def is_decimal(v):
        try:
            Decimal(v.strip().replace(",", ""))
            return True
        except InvalidOperation:
            return False

    if values and all(is_date(v) for v in values):
        return str(XSD.date)
    if values and all(is_decimal(v) for v in values):
        return str(XSD.decimal)
    return str(XSD.string)


def propose(data_dir: Path) -> tuple[list[Proposal], list[str]]:
    """Draft proposals for unmapped fields. Returns (new proposals, skipped notes)."""
    path = Path(data_dir) / "unmapped_fields.json"
    unmapped = json.loads(path.read_text()) if path.exists() else []
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for u in unmapped:
        groups[(u["doc_class"], u["normalized"])].append(u)

    existing = {p.id: p for p in load_proposals()}
    declared = {str(s) for s in ontology_files.ontology_graph().subjects()}
    new, skipped = [], []
    for (cls, label), rows in sorted(groups.items()):
        prop = property_name(label)
        pid = f"{cls.lower()}-{prop}"
        if pid in existing:
            skipped.append(f"{pid}: already {existing[pid].status}")
            continue
        if DG_NS + prop in declared:
            skipped.append(f"{pid}: dg:{prop} already exists in the ontology")
            continue
        per_doc = defaultdict(int)
        for r in rows:
            per_doc[r["document"]] += 1
        values = [r["value"] for r in rows]
        example = values[0]
        p = Proposal(
            id=pid, property=prop, label=label, domain=cls,
            datatype=infer_datatype(values),
            max_count=1 if max(per_doc.values()) == 1 else None,
            printed_labels=sorted({r["label"] for r in rows}),
            comment=f"{label.capitalize()} as printed on {cls.lower()}s, e.g. '{example}'.",
            evidence=[{k: r[k] for k in ("document", "source_file", "label", "value")} for r in rows],
            created=_now(),
        )
        save_proposal(p)
        new.append(p)
    return new, skipped


# ---------------------------------------------------------------------------
# The change itself
# ---------------------------------------------------------------------------
def _ttl_string(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def ontology_addition(p: Proposal, version: str) -> str:
    labels = ", ".join(_ttl_string(lbl) for lbl in p.printed_labels)
    return (
        f"\n# Added in {version} (proposal {p.id}) --------------------------------\n"
        f"dg:{p.property} a owl:DatatypeProperty ;\n"
        f"    rdfs:label {_ttl_string(p.label)}@en ;\n"
        f"    rdfs:comment {_ttl_string(p.comment)}@en ;\n"
        f"    rdfs:domain dg:{p.domain} ;\n"
        f"    rdfs:range {XSD_SHORT.get(p.datatype, '<' + p.datatype + '>')} ;\n"
        f"    dg:printedLabel {labels} .\n"
    )


def shapes_addition(p: Proposal, version: str) -> str:
    max_count = f" sh:maxCount {p.max_count} ;" if p.max_count else ""
    return (
        f"\n# Added in {version} (proposal {p.id}). Optional: no sh:minCount, so documents\n"
        f"# without this field stay valid.\n"
        f"dgsh:{p.domain}_{p.property}Shape\n"
        f"    a sh:NodeShape ;\n"
        f"    sh:targetClass dg:{p.domain} ;\n"
        f"    sh:property [ sh:path dg:{p.property} ;{max_count} "
        f"sh:datatype {XSD_SHORT.get(p.datatype, '<' + p.datatype + '>')} ] .\n"
    )


def context_entry(p: Proposal) -> tuple[str, dict | str]:
    if p.datatype == str(XSD.string):
        return p.property, f"dg:{p.property}"
    return p.property, {"@id": f"dg:{p.property}", "@type": XSD_SHORT[p.datatype]}


def current_version() -> str:
    v = next(ontology_files.ontology_graph().objects(None, OWL.versionInfo), None)
    return str(v) if v else "0.0.0"


def next_version(v: str) -> str:
    """Additive, backwards-compatible change: bump the minor version."""
    major, minor, *_ = (v.split(".") + ["0", "0"])[:3]
    return f"{major}.{int(minor) + 1}.0"


def _with_version(ttl: str, old: str, new: str) -> str:
    ttl = re.sub(r'owl:versionInfo "[^"]*"', f'owl:versionInfo "{new}"', ttl, count=1)
    ttl = re.sub(r"owl:versionIRI <([^>]*/)[^/>]*>", rf"owl:versionIRI <\g<1>{new}>", ttl, count=1)
    ttl = re.sub(r"owl:priorVersion <([^>]*/)[^/>]*>", rf"owl:priorVersion <\g<1>{old}>", ttl, count=1)
    return ttl


# ---------------------------------------------------------------------------
# Compatibility check (dry run, nothing written)
# ---------------------------------------------------------------------------
@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class CompatibilityReport:
    version_from: str
    version_to: str
    checks: list[Check] = field(default_factory=list)
    backfill: list[dict] = field(default_factory=list)  # evidence that will be written
    backfill_findings: list[dict] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.passed for c in self.checks)


def _finding_keys(store: GraphStore, findings: list[Finding]) -> dict[str, set[tuple[str, str]]]:
    out: dict[str, set] = defaultdict(set)
    for f in findings:
        for d in _documents_for(store, f.focus):
            out[str(d)].add((f.severity, f.message))
    return out


def _literal(value: str, datatype: str) -> Literal:
    if datatype == str(XSD.string):
        return Literal(value.strip())
    return Literal(value.strip(), datatype=URIRef(datatype))


def check(p: Proposal, store: GraphStore) -> CompatibilityReport:
    v_from = current_version()
    v_to = next_version(v_from)
    rep = CompatibilityReport(v_from, v_to)
    ont_text = ontology_files.path("docgraph.ttl").read_text()
    shp_text = ontology_files.path("shapes.ttl").read_text()

    # 1. The candidate files must parse.
    try:
        cand_ont = Graph().parse(data=_with_version(ont_text, v_from, v_to) + ontology_addition(p, v_to),
                                 format="turtle")
        cand_shapes = Graph().parse(data=shp_text + shapes_addition(p, v_to), format="turtle")
        rep.checks.append(Check("Candidate ontology and shapes parse", True))
    except Exception as e:  # noqa: BLE001
        rep.checks.append(Check("Candidate ontology and shapes parse", False, str(e)))
        return rep

    # 2. No clash, valid target class.
    current = ontology_files.ontology_graph()
    clash = (URIRef(p.iri), None, None) in current
    rep.checks.append(Check(f"dg:{p.property} is a new term", not clash,
                            "already declared" if clash else ""))
    domain_ok = (URIRef(DG_NS + p.domain), RDF.type, OWL.Class) in current
    rep.checks.append(Check(f"Domain dg:{p.domain} exists", domain_ok))
    name_ok = bool(re.fullmatch(r"[a-z][A-Za-z0-9]*", p.property))
    rep.checks.append(Check("Property name is a valid camelCase local name", name_ok, p.property))

    # 3. Existing data under the candidate rules: no document may gain a finding.
    _, _, before = run_shacl(store)
    _, _, after = run_shacl(store, shapes=cand_shapes, ont=cand_ont)
    b, a = _finding_keys(store, before), _finding_keys(store, after)
    worse = {d[len(BASE):]: sorted(m for _, m in a[d] - b.get(d, set())) for d in a if a[d] - b.get(d, set())}
    n_docs = sum(1 for c in ("Invoice", "Contract") for _ in store.graph.subjects(RDF.type, URIRef(DG_NS + c)))
    rep.checks.append(Check(
        "Existing documents still validate (no new findings)", not worse,
        "; ".join(f"{d}: {', '.join(m)}" for d, m in worse.items()) if worse else
        f"{n_docs} documents re-checked under the candidate rules"))

    # 4. Backfill preview: write evidence values into a copy and validate them.
    rep.backfill = [e for e in p.evidence if (URIRef(BASE + e["document"]), None, None) in store.graph]
    if rep.backfill:
        copy = Graph()
        for t in store.graph:
            copy.add(t)
        for e in rep.backfill:
            copy.add((URIRef(BASE + e["document"]), URIRef(p.iri), _literal(e["value"], p.datatype)))
        _, _, with_values = run_shacl(store, shapes=cand_shapes, ont=cand_ont, data=copy)
        w = _finding_keys(store, with_values)
        for d in w:
            for sev, msg in sorted(w[d] - a.get(d, set())):
                rep.backfill_findings.append({"document": d[len(BASE):], "severity": sev, "message": msg})
    return rep


# ---------------------------------------------------------------------------
# Apply / reject
# ---------------------------------------------------------------------------
@dataclass
class ApplyResult:
    version: str
    backfilled: int
    backfill_findings: list[dict]


def approve(pid: str, store: GraphStore, data_dir: Path, force: bool = False) -> ApplyResult:
    p = get_proposal(pid)
    if p.status != "pending":
        raise ValueError(f"Proposal {pid} is already {p.status}.")
    rep = check(p, store)
    if not rep.ok and not force:
        failed = "; ".join(f"{c.name}: {c.detail}" for c in rep.checks if not c.passed)
        raise ValueError(f"Compatibility check failed: {failed}")
    v_from, v_to = rep.version_from, rep.version_to

    # Ontology, shapes, context: written together.
    ont_path, shp_path, ctx_path = (ontology_files.path(n) for n in
                                    ("docgraph.ttl", "shapes.ttl", "context.jsonld"))
    ont_path.write_text(_with_version(ont_path.read_text(), v_from, v_to) + ontology_addition(p, v_to))
    shp_path.write_text(shp_path.read_text() + shapes_addition(p, v_to))
    ctx_text = ctx_path.read_text()
    term, value = context_entry(p)
    i = ctx_text.rstrip().rstrip("}").rstrip().rstrip("}").rstrip()
    ctx_text = f'{i},\n    {json.dumps(term)}: {json.dumps(value)}\n  }}\n}}\n'
    json.loads(ctx_text)  # must stay valid JSON
    ctx_path.write_text(ctx_text)

    # Backfill values already seen, and drop them from the unmapped list.
    for e in rep.backfill:
        store.graph.add((URIRef(BASE + e["document"]), URIRef(p.iri), _literal(e["value"], p.datatype)))
    store.save()
    um_path = Path(data_dir) / "unmapped_fields.json"
    if um_path.exists():
        done = {(e["document"], e["label"]) for e in p.evidence}
        rest = [u for u in json.loads(um_path.read_text())
                if not (u["doc_class"] == p.domain and (u["document"], u["label"]) in done)]
        um_path.write_text(json.dumps(rest, indent=2))

    # Changelog and decision record.
    log = ontology_files.path("CHANGELOG.md")
    head = "" if log.exists() else "# Ontology changelog\n\nNewest first. Written by `docgraph evolve approve`.\n"
    entry = (f"\n## {v_to} ({date.today().isoformat()})\n\n"
             f"- Added `dg:{p.property}` ({XSD_SHORT.get(p.datatype, p.datatype)}, optional"
             f"{', at most one' if p.max_count == 1 else ''}) on `dg:{p.domain}`. "
             f"Printed as: {', '.join(repr(x) for x in p.printed_labels)}. Proposal `{p.id}`.\n"
             f"- Backfilled {len(rep.backfill)} value(s) from documents already ingested.\n")
    old = log.read_text() if log.exists() else head
    if old.startswith("# Ontology changelog"):
        first_entry = old.find("\n## ")
        old = old if first_entry == -1 else old[:first_entry] + entry + old[first_entry:]
        log.write_text(old if first_entry != -1 else old + entry)
    else:
        log.write_text(head + entry)

    p.status, p.decided, p.version = "approved", _now(), v_to
    save_proposal(p)
    return ApplyResult(v_to, len(rep.backfill), rep.backfill_findings)


def reject(pid: str, reason: str) -> Proposal:
    p = get_proposal(pid)
    if p.status != "pending":
        raise ValueError(f"Proposal {pid} is already {p.status}.")
    p.status, p.decided, p.reason = "rejected", _now(), reason
    save_proposal(p)
    return p
