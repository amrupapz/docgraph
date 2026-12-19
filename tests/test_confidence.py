"""Confidence is computed from the source text, not reported by the model."""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from docgraph.confidence import Grounding, score
from docgraph.extract import OfflineExtractor
from docgraph.pipeline import ingest_folder
from docgraph.schemas import ContractExtraction, InvoiceExtraction, LineItem

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "samples" / "invoice_acme_1001.txt").read_text()


@pytest.mark.parametrize("value", [
    "INV-1001", "acme corp", "ACME Corp", Decimal("1182.65"), Decimal("900"), 20, date(2025, 2, 10),
])
def test_values_in_the_text_are_grounded(value):
    assert Grounding(TEXT).has(value)


@pytest.mark.parametrize("text", ["Date: 10/02/2025", "Date: 10 Feb 2025", "Date: February 10, 2025"])
def test_dates_are_grounded_in_any_common_format(text):
    assert Grounding(text).has(date(2025, 2, 10))


@pytest.mark.parametrize("value", ["INV-9999", "Globex Ltd", "USD", Decimal("1300.00"), date(2025, 3, 1)])
def test_values_not_in_the_text_are_not(value):
    assert not Grounding(TEXT).has(value)


def _invoice(**changes):
    base = dict(invoice_number="INV-1001", vendor_name="ACME Corp.", customer_name="Northwind Traders Pte Ltd",
                issue_date=date(2025, 2, 10), due_date=date(2025, 3, 12), currency="SGD",
                tax_amount=Decimal("97.65"), total_amount=Decimal("1182.65"), contract_reference="C-2024-001",
                line_items=[LineItem(description="Hex bolts M8, box of 500", quantity=20,
                                     unit_price=Decimal("45.00"), line_total=Decimal("900.00"))])
    return InvoiceExtraction(**{**base, **changes})


def test_faithful_extraction_scores_one():
    r = score(_invoice(), TEXT)
    assert r.score == 1.0 and r.ungrounded == []


def test_hallucinated_values_are_named_and_lower_the_score():
    r = score(_invoice(currency="USD", total_amount=Decimal("1300.00")), TEXT)
    assert r.score < 1.0
    assert r.ungrounded == ["currency = USD", "total = 1300.00"]


def test_missing_key_fields_cost_confidence():
    r = score(_invoice(currency=None), TEXT)
    assert r.missing == ["currency"] and r.score == 0.9


def test_contract_without_two_parties_is_penalised():
    text = (ROOT / "samples" / "contract_C-2024-001.txt").read_text()
    rec = ContractExtraction(contract_number="C-2024-001", party_names=["Acme Corporation"],
                             effective_date=date(2024, 1, 1))
    assert score(rec, text).missing == ["two parties"]


def test_routing_is_driven_by_evidence(tmp_path, monkeypatch):
    """A hallucinated value sends an otherwise clean invoice to review, with the reason."""
    real = OfflineExtractor.extract

    def lying_extract(self, text, doc_type):
        rec = real(self, text, doc_type)
        if getattr(rec, "invoice_number", None) == "INV-1001":
            rec = rec.model_copy(update={"currency": "USD"})
        return rec

    monkeypatch.setattr(OfflineExtractor, "extract", lying_extract)
    summary = ingest_folder(ROOT / "samples", OfflineExtractor(), tmp_path)
    inv = next(r for r in summary.routes if r.document == "invoice/acme/INV-1001")
    assert inv.route == "fast_review"
    assert any("currency = USD" in f.message for f in inv.findings)
    assert all(r.route == "auto_approve" for r in summary.routes if r.doc_type == "contract")


# --- reconcile: misplaced core fields (seen with gpt-4o-mini) --------------
def test_misplaced_contract_reference_is_moved_into_its_field():
    from docgraph.extract import reconcile
    from docgraph.schemas import ExtraField

    rec = _invoice(contract_reference=None, additional_fields=[
        ExtraField(label="Contract Ref", value="C-2025-014"),
        ExtraField(label="Subtotal", value="400.00"),
        ExtraField(label="PO Number", value="PO-1"),
    ])
    fixed, notes = reconcile(rec)
    assert fixed.contract_reference == "C-2025-014"
    assert [f.label for f in fixed.additional_fields] == ["PO Number"]  # real extras survive
    assert any("moved" in n for n in notes) and any("derived" in n for n in notes)


def test_duplicate_core_field_is_dropped_not_overwritten():
    from docgraph.extract import reconcile
    from docgraph.schemas import ExtraField

    rec = _invoice(additional_fields=[ExtraField(label="Total", value="9999.99")])
    fixed, _ = reconcile(rec)
    assert fixed.total_amount == Decimal("1182.65") and fixed.additional_fields == []


def test_misplaced_field_restores_the_cross_document_check(tmp_path, monkeypatch):
    """The exact failure from the gpt-4o-mini run: UMB-4001 must still be linked and flagged."""
    from docgraph.schemas import ExtraField

    real = OfflineExtractor.extract

    def misplacing_extract(self, text, doc_type):
        rec = real(self, text, doc_type)
        if getattr(rec, "invoice_number", None) == "UMB-4001":
            rec = rec.model_copy(update={
                "contract_reference": None,
                "additional_fields": [ExtraField(label="Contract Ref", value="C-2025-014")]})
        return rec

    monkeypatch.setattr(OfflineExtractor, "extract", misplacing_extract)
    summary = ingest_folder(ROOT / "samples", OfflineExtractor(), tmp_path)
    umb = next(r for r in summary.routes if r.document == "invoice/umbrella/UMB-4001")
    assert any("not a party" in f.message for f in umb.findings)
    assert summary.unmapped == {} and summary.contract_links == 6
