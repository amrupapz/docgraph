"""Classify a document and extract a typed record from its text.

Two extractors share one interface:

- LLMExtractor: any provider instructor supports, e.g. "openai/gpt-4o-mini",
  "anthropic/claude-haiku-5-5" or "ollama/llama3.1". The Pydantic schema is enforced
  on the model's output, and validation errors are retried.
- OfflineExtractor: a regex baseline for the bundled sample documents. It needs no
  API key, so tests and the demo run anywhere. It is not meant for real documents.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from typing import Protocol

from .schemas import (
    ContractExtraction,
    DocType,
    ExtraField,
    Extraction,
    InvoiceExtraction,
    LineItem,
)

# Labels the offline extractor already maps to schema fields (or deliberately ignores).
KNOWN_LABELS = {
    "invoice": {"from", "bill to", "invoice number", "date", "due date", "currency",
                "contract ref", "subtotal", "tax", "total"},
    "contract": {"contract number", "effective date", "expiration date", "payment terms"},
}


class Extractor(Protocol):
    name: str

    def classify(self, text: str) -> DocType: ...

    def extract(self, text: str, doc_type: DocType) -> Extraction: ...


# ---------------------------------------------------------------------------
# Keyword classifier, shared by both extractors as a cheap first pass
# ---------------------------------------------------------------------------
def keyword_classify(text: str) -> DocType:
    t = text.lower()
    inv = sum(k in t for k in ("invoice", "amount due", "bill to", "subtotal"))
    con = sum(k in t for k in ("agreement", "contract", "hereinafter", "term of", "parties"))
    if inv == con == 0:
        return "unknown"
    return "invoice" if inv >= con else "contract"


# ---------------------------------------------------------------------------
# Offline baseline
# ---------------------------------------------------------------------------
_FIELD = re.compile(r"^\s*([A-Za-z][A-Za-z ./#]+?)\s*:\s*(.+?)\s*$", re.M)
_LINE = re.compile(
    r"^\s*-\s*(?P<desc>.+?)\s*\|\s*(?P<qty>[\d.,]+)\s*\|\s*(?P<unit>[\d.,]+)\s*\|\s*(?P<total>[\d.,]+)\s*$",
    re.M,
)


def _fields(text: str) -> dict[str, str]:
    return {k.strip().lower(): v for k, v in _FIELD.findall(text)}


def _extras(text: str, doc_type: str) -> list[ExtraField]:
    known = KNOWN_LABELS[doc_type]
    return [
        ExtraField(label=k.strip(), value=v)
        for k, v in _FIELD.findall(text)
        if k.strip().lower() not in known and not k.strip().lower().startswith("party")
    ]


def _money(s: str | None) -> Decimal | None:
    if not s:
        return None
    s = re.sub(r"[^\d.\-]", "", s.replace(",", ""))
    return Decimal(s) if s else None


def _date(s: str | None) -> date | None:
    return date.fromisoformat(s.strip()) if s else None


class OfflineExtractor:
    name = "offline-regex"

    def classify(self, text: str) -> DocType:
        return keyword_classify(text)

    def extract(self, text: str, doc_type: DocType) -> Extraction:
        f = _fields(text)
        if doc_type == "invoice":
            items = [
                LineItem(
                    description=m["desc"],
                    quantity=_money(m["qty"]),
                    unit_price=_money(m["unit"]),
                    line_total=_money(m["total"]),
                )
                for m in _LINE.finditer(text)
            ]
            return InvoiceExtraction(
                invoice_number=f["invoice number"],
                vendor_name=f["from"],
                customer_name=f.get("bill to"),
                issue_date=_date(f["date"]),
                due_date=_date(f.get("due date")),
                currency=f.get("currency"),
                line_items=items,
                tax_amount=_money(f.get("tax")),
                total_amount=_money(f["total"]),
                contract_reference=f.get("contract ref"),
                additional_fields=_extras(text, "invoice"),
            )
        if doc_type == "contract":
            parties = [v for k, v in f.items() if k.startswith("party")]
            terms = f.get("payment terms", "")
            days = re.search(r"(\d+)", terms)
            return ContractExtraction(
                contract_number=f["contract number"],
                party_names=parties,
                effective_date=_date(f["effective date"]),
                expiration_date=_date(f.get("expiration date")),
                payment_terms_days=int(days.group(1)) if days else None,
                additional_fields=_extras(text, "contract"),
            )
        raise ValueError("Cannot extract from a document of unknown type")


# ---------------------------------------------------------------------------
# LLM extractor
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You extract structured data from business documents produced by OCR.
Rules:
- Copy values exactly as printed. Do not infer, normalize names, or fill defaults.
- If a field is not present in the text, return null for it.
- Dates in ISO format (YYYY-MM-DD). Amounts as plain numbers without symbols.
- Put any other labelled value you see (e.g. "Purchase Order No.: PO-7781") in
  additional_fields with its label exactly as printed, so nothing printed is lost.
- Never put a value in additional_fields when a schema field covers it: a contract
  reference goes in contract_reference, not additional_fields. Skip subtotals."""


class LLMExtractor:
    def __init__(self, model: str, max_retries: int = 2):
        from .llm import make_client

        self.name = model
        self.client = make_client(model)
        self.max_retries = max_retries

    def _call(self, response_model, user: str):
        from .llm import request_kwargs

        return self.client.chat.completions.create(
            response_model=response_model,
            max_retries=self.max_retries,
            **request_kwargs(self.name),
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
        )

    def classify(self, text: str) -> DocType:
        guess = keyword_classify(text)
        if guess != "unknown":
            return guess
        from pydantic import BaseModel

        class Classification(BaseModel):
            doc_type: DocType

        return self._call(Classification, f"Classify this document:\n\n{text[:4000]}").doc_type

    def extract(self, text: str, doc_type: DocType) -> Extraction:
        model = {"invoice": InvoiceExtraction, "contract": ContractExtraction}.get(doc_type)
        if model is None:
            raise ValueError("Cannot extract from a document of unknown type")
        return self._call(model, f"Extract the {doc_type} fields from:\n\n{text}")


# ---------------------------------------------------------------------------
# Reconcile: LLMs don't always respect the schema
# ---------------------------------------------------------------------------
# Seen with gpt-4o-mini: "Contract Ref: C-2025-014" returned under additional_fields
# instead of contract_reference. The invoice was then never linked to its contract and
# a cross-document SHACL violation silently disappeared. So after extraction, any
# additional field whose label names a core schema field is moved into that field
# (or dropped if the field is already filled), and derivable fields are dropped.
CORE_LABELS = {
    "invoice": {
        "invoice number": "invoice_number", "from": "vendor_name", "vendor": "vendor_name",
        "bill to": "customer_name", "billed to": "customer_name", "date": "issue_date",
        "issue date": "issue_date", "invoice date": "issue_date", "due date": "due_date",
        "currency": "currency", "tax": "tax_amount", "total": "total_amount",
        "contract reference": "contract_reference", "contract number": "contract_reference",
        "contract": "contract_reference",
    },
    "contract": {
        "contract number": "contract_number", "effective date": "effective_date",
        "expiration date": "expiration_date", "payment terms": "payment_terms_days",
    },
}
DERIVED_LABELS = {"subtotal", "sub total"}  # computable from line items; not stored


def _coerce(attr: str, value: str):
    v = value.strip()
    if attr == "payment_terms_days":
        m = re.search(r"\d+", v)
        return int(m.group()) if m else v
    if attr in ("tax_amount", "total_amount"):
        return re.sub(r"[^\d.\-]", "", v.replace(",", "")) or v
    return v


def reconcile(record: Extraction) -> tuple[Extraction, list[str]]:
    """Move misplaced core fields out of additional_fields. Returns (record, notes)."""
    from pydantic import ValidationError

    from .extensions import normalize_label

    core = CORE_LABELS[record.doc_type]
    data, keep, notes = record.model_dump(), [], []
    for f in record.additional_fields:
        key = normalize_label(f.label)
        if key in DERIVED_LABELS:
            notes.append(f"dropped derived field '{f.label}'")
            continue
        attr = core.get(key)
        if attr is None:
            keep.append(f.model_dump())
        elif data.get(attr) in (None, "", []):
            data[attr] = _coerce(attr, f.value)
            notes.append(f"moved '{f.label}' into {attr}")
        else:
            notes.append(f"dropped duplicate '{f.label}' ({attr} already set)")
    data["additional_fields"] = keep
    try:
        return type(record).model_validate(data), notes
    except ValidationError:  # a value that doesn't fit: leave the record as extracted
        return record, [n for n in notes if not n.startswith("moved")]


def get_extractor(spec: str) -> Extractor:
    """'offline' or an instructor provider string such as 'openai/gpt-4o-mini'."""
    return OfflineExtractor() if spec == "offline" else LLMExtractor(spec)
