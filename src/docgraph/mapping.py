"""Map an extracted record to JSON-LD that conforms to the ontology.

The JSON-LD uses ontology/context.jsonld, so the documents read like ordinary JSON
while every key resolves to an ontology IRI. Organizations appear only as references
plus the surface name seen in this document; their canonical legalName is written by
the store from the resolver, so one document can't overwrite another's choice.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import quote

from .extensions import jsonld_value, split_fields
from .resolve import OrgResolver
from .schemas import ContractExtraction, ExtractedDocument, InvoiceExtraction

from .ontology_files import DEFAULT_DIR as ONTOLOGY_DIR  # noqa: F401 (kept for callers)
from .ontology_files import context

BASE = "https://example.org/docgraph/id/"


def _id(*parts: str) -> str:
    return "/".join(quote(re.sub(r"\s+", "-", p.strip()), safe="-._~") for p in parts)


def org_id(slug: str) -> str:
    return _id("org", slug)


def contract_id(number: str) -> str:
    return _id("contract", number)


def _money(x) -> str | None:
    """Amounts always get two decimals, so 7200, 7200.0 and 7200.00 from different
    extractors land in the graph as the same literal."""
    from decimal import ROUND_HALF_UP, Decimal

    return None if x is None else str(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _num(x) -> str | None:
    return None if x is None else str(x)


def _drop_none(d: dict) -> dict:
    return {k: v for k, v in d.items() if v not in (None, [], "")}


def _extension_values(rec, doc_class: str) -> dict:
    """Additional fields that an approved ontology property covers, as dg:* keys."""
    matched, _ = split_fields(rec.additional_fields, doc_class)
    out: dict = {}
    for prop, value in matched:
        out.setdefault(f"dg:{prop.local}", []).append(jsonld_value(prop, value))
    return {k: v[0] if len(v) == 1 else v for k, v in out.items()}


def unmapped_fields(doc: ExtractedDocument, document_id: str) -> list[dict]:
    """Additional fields no ontology property covers yet (input for `docgraph evolve`)."""
    from .extensions import normalize_label

    doc_class = "Invoice" if isinstance(doc.record, InvoiceExtraction) else "Contract"
    _, unmatched = split_fields(doc.record.additional_fields, doc_class)
    return [{"source_file": doc.source_file, "document": document_id, "doc_class": doc_class,
             "label": f.label, "normalized": normalize_label(f.label), "value": f.value}
            for f in unmatched]


def to_jsonld(doc: ExtractedDocument, resolver: OrgResolver) -> dict:
    rec = doc.record
    prov = {
        "sourceFile": doc.source_file,
        "extractedBy": doc.extracted_by,
        "extractionConfidence": str(round(doc.confidence, 3)),
        "ungroundedValue": doc.ungrounded or None,
    }
    graph: list[dict] = []

    if isinstance(rec, InvoiceExtraction):
        vendor = resolver.resolve(rec.vendor_name)
        graph.append({"@id": org_id(vendor.iri_slug), "@type": "Organization",
                      "alternateName": [rec.vendor_name]})
        customer = None
        if rec.customer_name:
            customer = resolver.resolve(rec.customer_name)
            graph.append({"@id": org_id(customer.iri_slug), "@type": "Organization",
                          "alternateName": [rec.customer_name]})

        inv_id = _id("invoice", vendor.iri_slug, rec.invoice_number)
        lines = [
            {
                "@id": f"{inv_id}/line/{i}",
                "@type": "LineItem",
                "description": li.description,
                "quantity": _num(li.quantity),
                "unitPrice": _money(li.unit_price),
                "lineTotal": _money(li.line_total),
            }
            for i, li in enumerate(rec.line_items, start=1)
        ]
        graph.append(_drop_none({
            "@id": inv_id,
            "@type": "Invoice",
            "invoiceNumber": rec.invoice_number,
            "issuedBy": org_id(vendor.iri_slug),
            "billedTo": org_id(customer.iri_slug) if customer else None,
            "issueDate": rec.issue_date.isoformat(),
            "dueDate": rec.due_date.isoformat() if rec.due_date else None,
            "currency": rec.currency,
            "taxAmount": _money(rec.tax_amount),
            "totalAmount": _money(rec.total_amount),
            "contractReference": rec.contract_reference,
            "hasLineItem": lines,
            **_extension_values(rec, "Invoice"),
            **prov,
        }))

    elif isinstance(rec, ContractExtraction):
        party_ids = []
        for name in rec.party_names:
            org = resolver.resolve(name)
            party_ids.append(org_id(org.iri_slug))
            graph.append({"@id": org_id(org.iri_slug), "@type": "Organization",
                          "alternateName": [name]})
        graph.append(_drop_none({
            "@id": contract_id(rec.contract_number),
            "@type": "Contract",
            "contractNumber": rec.contract_number,
            "hasParty": party_ids,
            "effectiveDate": rec.effective_date.isoformat(),
            "expirationDate": rec.expiration_date.isoformat() if rec.expiration_date else None,
            "paymentTermsDays": _num(rec.payment_terms_days),
            **_extension_values(rec, "Contract"),
            **prov,
        }))

    return {"@context": context(), "@graph": graph}


def document_iri(jsonld: dict) -> str:
    """Absolute IRI of the document node (the last node in @graph)."""
    return BASE + jsonld["@graph"][-1]["@id"]
