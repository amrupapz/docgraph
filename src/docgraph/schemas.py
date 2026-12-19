"""Pydantic extraction schemas.

These are what the LLM fills in. They describe one document as printed: names are
raw strings, not resolved entities. Entity resolution and the mapping to the
ontology happen later (resolve.py, mapping.py), so extraction stays independent of
graph identity.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

DocType = Literal["invoice", "contract", "unknown"]


class LineItem(BaseModel):
    description: str
    quantity: Decimal = Field(description="Units billed")
    unit_price: Decimal = Field(description="Price per unit, excluding tax")
    line_total: Decimal = Field(description="Amount for this line as printed")


class ExtraField(BaseModel):
    """A labelled value printed on the document that no schema field covers."""

    label: str = Field(description="The label exactly as printed, e.g. 'Purchase Order No.'")
    value: str = Field(description="The value exactly as printed")


ADDITIONAL_FIELDS_HELP = (
    "Every other labelled value printed on the document (label: value) that none of the "
    "fields above cover. Do not repeat values already captured. Skip subtotals."
)


class InvoiceExtraction(BaseModel):
    """Fields an invoice should contain. Leave a field null if it is not printed."""

    doc_type: Literal["invoice"] = "invoice"
    invoice_number: str
    vendor_name: str = Field(description="Organization that issued the invoice, as printed")
    customer_name: Optional[str] = Field(None, description="Organization billed, as printed")
    issue_date: date
    due_date: Optional[date] = None
    currency: Optional[str] = Field(None, description="ISO 4217 code such as USD or SGD")
    line_items: list[LineItem] = Field(default_factory=list)
    tax_amount: Optional[Decimal] = None
    total_amount: Decimal
    contract_reference: Optional[str] = Field(
        None, description="Contract or agreement number the invoice cites, if any"
    )
    additional_fields: list[ExtraField] = Field(default_factory=list, description=ADDITIONAL_FIELDS_HELP)

    @field_validator("currency")
    @classmethod
    def upper_currency(cls, v: Optional[str]) -> Optional[str]:
        return v.strip().upper() if v else v


class ContractExtraction(BaseModel):
    """Fields a commercial contract should contain."""

    doc_type: Literal["contract"] = "contract"
    contract_number: str
    party_names: list[str] = Field(description="Every party to the agreement, as printed")
    effective_date: date
    expiration_date: Optional[date] = None
    payment_terms_days: Optional[int] = Field(None, description="Net payment days, e.g. 30")
    additional_fields: list[ExtraField] = Field(default_factory=list, description=ADDITIONAL_FIELDS_HELP)


Extraction = InvoiceExtraction | ContractExtraction


class ExtractedDocument(BaseModel):
    """An extraction plus where it came from and how well it is grounded in the source.

    Confidence is computed by confidence.score() from the source text, never asked of
    the model."""

    source_file: str
    extracted_by: str
    record: Extraction = Field(discriminator="doc_type")
    confidence: float = 0.0
    ungrounded: list[str] = Field(default_factory=list)
