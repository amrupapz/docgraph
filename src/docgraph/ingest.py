"""Turn a file into plain text.

Strategy:
- .txt / .md: read as-is.
- .pdf: native text via PyMuPDF; if a page has almost no text it is probably a scan,
  so that page is rendered and sent to OCR.
- images: OCR.

OCR uses Tesseract through pytesseract. It is optional: if it is not installed,
scanned pages raise a clear error instead of silently returning nothing.
"""

from __future__ import annotations

from pathlib import Path

SUPPORTED = {".txt", ".md", ".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
MIN_CHARS_PER_PAGE = 40  # below this, treat the page as scanned


class OCRUnavailable(RuntimeError):
    pass


def _ocr_image(image) -> str:
    try:
        import pytesseract
    except ImportError as e:  # pragma: no cover - depends on local install
        raise OCRUnavailable(
            "Scanned input needs OCR. Install Tesseract and `pip install pytesseract pillow`."
        ) from e
    return pytesseract.image_to_string(image)


def _pdf_text(path: Path) -> tuple[str, dict]:
    import fitz  # PyMuPDF

    pages, ocr_pages = [], []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text("text")
            if len(text.strip()) < MIN_CHARS_PER_PAGE:
                from PIL import Image

                pix = page.get_pixmap(dpi=300)
                img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                text = _ocr_image(img)
                ocr_pages.append(i + 1)
            pages.append(text)
    return "\n\f\n".join(pages), {"pages": len(pages), "ocr_pages": ocr_pages}


def load_text(path: str | Path) -> tuple[str, dict]:
    """Return (text, metadata) for one file."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {path.name}")
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8"), {"pages": 1, "ocr_pages": []}
    if suffix == ".pdf":
        return _pdf_text(path)
    from PIL import Image

    return _ocr_image(Image.open(path)), {"pages": 1, "ocr_pages": [1]}


def iter_documents(folder: str | Path):
    for p in sorted(Path(folder).iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED:
            yield p
