"""Fields beyond the core schema, and how they reach the graph.

Extraction reports every labelled value it can't place (`additional_fields`). For
each one, this module asks the ontology: is there a property whose domain is this
document's class and whose dg:printedLabel matches this label? If yes, the value is
mapped onto that property. If not, it is recorded as unmapped, which is the raw
material for ontology change proposals (evolve.py).

So nothing here hard-codes extension fields: approving a property in the ontology is
enough for future documents to populate it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rdflib import URIRef
from rdflib.namespace import RDFS, XSD

from .ontology_files import ontology_graph

DG_NS = "https://example.org/docgraph/ontology#"
PRINTED_LABEL = URIRef(DG_NS + "printedLabel")

_ABBREVIATIONS = {
    "po": "purchase order", "no": "number", "nr": "number", "num": "number", "#": "number",
    "qty": "quantity", "ref": "reference", "dt": "date", "amt": "amount", "acct": "account",
}


def normalize_label(label: str) -> str:
    """'Purchase Order No.', 'PO Number' and 'P.O. #' all become 'purchase order number'."""
    s = label.lower().replace("#", " # ")
    tokens = re.sub(r"[^a-z0-9# ]+", " ", s).split()
    merged: list[str] = []
    for t in tokens:  # "p o" (from "P.O.") -> "po"
        if len(t) == 1 and t.isalpha() and merged and len(merged[-1]) == 1 and merged[-1].isalpha():
            merged[-1] += t
        else:
            merged.append(t)
    words = " ".join(_ABBREVIATIONS.get(t, t) for t in merged).split()
    out = []
    for w in words:  # collapse "number number" from inputs like "PO No #"
        if not out or out[-1] != w:
            out.append(w)
    return " ".join(out)


def property_name(normalized: str) -> str:
    """'purchase order number' -> 'purchaseOrderNumber'."""
    words = normalized.split()
    return words[0] + "".join(w.capitalize() for w in words[1:]) if words else "field"


@dataclass(frozen=True)
class ExtensionProperty:
    iri: str
    local: str
    domain: str  # local name of the class, e.g. "Invoice"
    datatype: str  # full XSD IRI
    labels: frozenset[str]  # normalized


def extension_properties() -> list[ExtensionProperty]:
    g = ontology_graph()
    out = []
    for p in set(g.subjects(PRINTED_LABEL, None)):
        domain = g.value(p, RDFS.domain)
        rng = g.value(p, RDFS.range) or XSD.string
        labels = {normalize_label(str(lbl)) for lbl in g.objects(p, PRINTED_LABEL)}
        labels |= {normalize_label(str(lbl)) for lbl in g.objects(p, RDFS.label)}
        out.append(ExtensionProperty(str(p), str(p)[len(DG_NS):],
                                     str(domain).rsplit("#", 1)[-1] if domain else "",
                                     str(rng), frozenset(labels)))
    return sorted(out, key=lambda e: e.iri)


def split_fields(extras, doc_class: str) -> tuple[list[tuple[ExtensionProperty, str]], list]:
    """(fields that map to an ontology property, fields that don't)."""
    props = [e for e in extension_properties() if e.domain == doc_class]
    matched, unmatched = [], []
    for f in extras:
        key = normalize_label(f.label)
        prop = next((e for e in props if key in e.labels), None)
        if prop:
            matched.append((prop, f.value))
        else:
            unmatched.append(f)
    return matched, unmatched


def jsonld_value(prop: ExtensionProperty, value: str):
    """Typed JSON-LD value. Strings stay plain literals (RDF 1.1: same as xsd:string)."""
    if prop.datatype == str(XSD.string):
        return value.strip()
    return {"@value": value.strip(), "@type": prop.datatype}
