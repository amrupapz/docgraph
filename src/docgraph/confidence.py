"""Extraction confidence from evidence, not from the model's opinion of itself.

LLM self-reported confidence turned out to be useless for routing: gpt-4o-mini said
1.0 for invoices and left the field empty for contracts (so it fell back to a 0.5
default), and the same document could route differently between runs.

Instead, every extracted value is checked against the source text:

- strings (numbers like INV-1001, names, currency codes): present, ignoring case,
  whitespace and punctuation;
- dates: present in any common format (2025-02-10, 10/02/2025, 10 Feb 2025, ...);
- amounts: some number in the text has the same value (1,182.65 == 1182.65).

confidence = grounded values / values checked, minus 0.1 per missing key field.
The values that could not be found are returned by name. They are stored on the
document (dg:ungroundedValue) and shown to the reviewer as the reason for review.
A value that isn't in the document is the signature of a hallucination.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation

from .schemas import ContractExtraction, Extraction, InvoiceExtraction

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def _loose(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _date_forms(d: date) -> set[str]:
    m, b = d.strftime("%B"), d.strftime("%b")
    return {
        d.isoformat(), d.strftime("%d/%m/%Y"), d.strftime("%m/%d/%Y"), d.strftime("%d.%m.%Y"),
        f"{d.day}/{d.month}/{d.year}", f"{d.month}/{d.day}/{d.year}",
        f"{d.day} {m} {d.year}", f"{d.day} {b} {d.year}", d.strftime("%d %B %Y"), d.strftime("%d %b %Y"),
        f"{m} {d.day}, {d.year}", f"{b} {d.day}, {d.year}",
    }


@dataclass
class Grounding:
    text: str
    numbers: set[Decimal] = field(init=False)

    def __post_init__(self):
        self.norm, self.loose = _norm(self.text), _loose(self.text)
        self.numbers = set()
        for tok in _NUMBER.findall(self.text):
            try:
                self.numbers.add(Decimal(tok.replace(",", "")))
            except InvalidOperation:
                pass

    def has(self, value) -> bool:
        if value is None:
            return True
        if isinstance(value, date):
            return any(_norm(f) in self.norm for f in _date_forms(value))
        if isinstance(value, (Decimal, int, float)) and not isinstance(value, bool):
            return Decimal(str(value)) in self.numbers
        s = str(value)
        return _norm(s) in self.norm or (bool(_loose(s)) and _loose(s) in self.loose)


@dataclass
class ConfidenceResult:
    score: float
    checked: int
    ungrounded: list[str]  # "field = value"
    missing: list[str]  # key fields with no value


def _fields(rec: Extraction) -> tuple[list[tuple[str, object]], list[str]]:
    """(values to ground, key fields that are missing)."""
    if isinstance(rec, InvoiceExtraction):
        vals = [("invoice number", rec.invoice_number), ("vendor", rec.vendor_name),
                ("customer", rec.customer_name), ("issue date", rec.issue_date),
                ("due date", rec.due_date), ("currency", rec.currency), ("tax", rec.tax_amount),
                ("total", rec.total_amount), ("contract reference", rec.contract_reference)]
        for i, li in enumerate(rec.line_items, start=1):
            vals += [(f"line {i} description", li.description), (f"line {i} quantity", li.quantity),
                     (f"line {i} unit price", li.unit_price), (f"line {i} total", li.line_total)]
        key = {"invoice number": rec.invoice_number, "vendor": rec.vendor_name,
               "issue date": rec.issue_date, "total": rec.total_amount, "currency": rec.currency}
    elif isinstance(rec, ContractExtraction):
        vals = [("contract number", rec.contract_number), ("effective date", rec.effective_date),
                ("expiration date", rec.expiration_date), ("payment terms days", rec.payment_terms_days)]
        vals += [(f"party {i}", p) for i, p in enumerate(rec.party_names, start=1)]
        key = {"contract number": rec.contract_number, "effective date": rec.effective_date,
               "two parties": rec.party_names if len(rec.party_names) >= 2 else None}
    else:  # pragma: no cover
        return [], []
    vals += [(f"field '{f.label}'", f.value) for f in rec.additional_fields]
    return [(n, v) for n, v in vals if v not in (None, "")], [n for n, v in key.items() if not v]


def score(rec: Extraction, text: str) -> ConfidenceResult:
    g = Grounding(text)
    values, missing = _fields(rec)
    ungrounded = [f"{name} = {value}" for name, value in values if not g.has(value)]
    grounded = len(values) - len(ungrounded)
    raw = grounded / len(values) if values else 0.0
    return ConfidenceResult(round(max(0.0, raw - 0.1 * len(missing)), 3), len(values), ungrounded, missing)
