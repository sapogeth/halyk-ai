"""Optional local OCR fallback for scanned / empty PDF extracts.

pdf-inspector does not OCR. When native markdown is empty (or the file is
classified scanned / image_based / pages_needing_ocr), we try:

1. ``pypdfium2`` rasterize + ``pytesseract`` (or tesseract CLI)
2. ``pdf2image`` + tesseract, if pypdfium2 is unavailable

System dependency: **tesseract**. If the binary is missing we warn loudly and
continue — public 36/36 must still pass. OCR markdown is cached separately as
``_cache_extract/<stem>.ocr.md`` so cold reruns stay fast.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

_TESSERACT_MISSING_WARNED = False
_OCR_UNAVAILABLE_WARNED = False

_SCAN_TYPES = frozenset(
    {
        "scanned",
        "scan",
        "image_based",
        "image-based",
        "image",
        "image_only",
        "image-only",
    }
)


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def needs_ocr(
    markdown: str,
    pdf_type: str = "",
    pages_needing_ocr: list | None = None,
) -> bool:
    if not (markdown or "").strip():
        return True
    pt = (pdf_type or "").strip().lower().replace(" ", "_")
    if pt in _SCAN_TYPES:
        return True
    if pages_needing_ocr:
        return True
    return False


def _warn_tesseract_missing() -> None:
    global _TESSERACT_MISSING_WARNED
    if _TESSERACT_MISSING_WARNED:
        return
    _TESSERACT_MISSING_WARNED = True
    warnings.warn(
        "TESSERACT MISSING — scanned/image PDFs will stay empty. "
        "Install the system binary to enable OCR fallback "
        "(macOS: `brew install tesseract tesseract-lang`; "
        "Linux: `apt-get install tesseract-ocr tesseract-ocr-rus`). "
        "Python extra: pypdfium2 (see requirements.txt). "
        "Agent continues without OCR; public 36/36 does not require tesseract.",
        stacklevel=3,
    )


def _tesseract_langs() -> str:
    try:
        proc = subprocess.run(
            ["tesseract", "--list-langs"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        langs = {
            line.strip().lower()
            for line in (proc.stdout or "").splitlines()
            if line.strip() and "list of available" not in line.lower()
        }
    except (OSError, subprocess.TimeoutExpired):
        langs = set()
    if "eng" in langs and "rus" in langs:
        return "eng+rus"
    if "eng" in langs:
        return "eng"
    if "rus" in langs:
        return "rus"
    return "eng"


def _ocr_pil_images(images: list) -> str:
    """OCR a list of PIL images. Prefer pytesseract; else tesseract CLI."""
    if not images:
        return ""
    lang = _tesseract_langs()
    try:
        import pytesseract  # type: ignore

        parts = []
        for im in images:
            parts.append(pytesseract.image_to_string(im, lang=lang) or "")
        return "\n\n".join(p.strip() for p in parts if p and p.strip())
    except Exception:
        pass

    chunks: list[str] = []
    for im in images:
        with tempfile.TemporaryDirectory() as td:
            img_path = Path(td) / "page.png"
            out_base = Path(td) / "out"
            try:
                im.save(img_path, format="PNG")
                subprocess.run(
                    ["tesseract", str(img_path), str(out_base), "-l", lang],
                    capture_output=True,
                    timeout=120,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                warnings.warn(f"tesseract CLI failed: {exc}", stacklevel=3)
                continue
            txt_path = out_base.with_suffix(".txt")
            if txt_path.exists():
                chunks.append(txt_path.read_text(encoding="utf-8", errors="replace"))
    return "\n\n".join(c.strip() for c in chunks if c.strip())


def _rasterize_pypdfium2(pdf: Path, *, scale: float = 2.0) -> list:
    import pypdfium2 as pdfium  # type: ignore

    doc = pdfium.PdfDocument(str(pdf))
    images = []
    try:
        for page in doc:
            bitmap = page.render(scale=scale)
            try:
                images.append(bitmap.to_pil())
            finally:
                bitmap.close()
    finally:
        doc.close()
    return images


def _rasterize_pdf2image(pdf: Path) -> list:
    from pdf2image import convert_from_path  # type: ignore

    return list(convert_from_path(str(pdf), dpi=150) or [])


def ocr_pdf_to_markdown(pdf: Path) -> str:
    """Run local OCR. Returns markdown/text or '' (never raises)."""
    if not tesseract_available():
        _warn_tesseract_missing()
        return ""

    images: list = []
    engine = ""
    try:
        images = _rasterize_pypdfium2(pdf)
        engine = "pypdfium2+tesseract"
    except Exception as exc:
        warnings.warn(
            f"pypdfium2 rasterize failed for {pdf.name}: {exc}. Trying pdf2image.",
            stacklevel=2,
        )
        try:
            images = _rasterize_pdf2image(pdf)
            engine = "pdf2image+tesseract"
        except Exception as exc2:
            global _OCR_UNAVAILABLE_WARNED
            if not _OCR_UNAVAILABLE_WARNED:
                _OCR_UNAVAILABLE_WARNED = True
                warnings.warn(
                    f"OCR rasterizer unavailable (pypdfium2 and pdf2image failed). "
                    f"Last error: {exc2}. Scanned PDFs stay empty.",
                    stacklevel=2,
                )
            return ""

    if not images:
        warnings.warn(f"OCR produced no page images for {pdf.name}", stacklevel=2)
        return ""

    text = _ocr_pil_images(images)
    if text.strip():
        warnings.warn(
            f"OCR fallback ({engine}) extracted {len(text)} chars from {pdf.name}",
            stacklevel=2,
        )
    else:
        warnings.warn(
            f"OCR fallback ({engine}) ran on {pdf.name} but produced no text",
            stacklevel=2,
        )
    return text.strip()


def load_or_run_ocr(pdf: Path, cache_dir: Path) -> tuple[str, bool]:
    """Return (ocr_text, from_cache). Writes ``<stem>.ocr.md`` only after a real OCR run."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ocr_path = cache_dir / f"{pdf.stem}.ocr.md"
    meta_path = cache_dir / f"{pdf.stem}.ocr.meta.json"

    if ocr_path.exists():
        text = ocr_path.read_text(encoding="utf-8", errors="replace")
        return text, True

    if not tesseract_available():
        _warn_tesseract_missing()
        return "", False

    text = ocr_pdf_to_markdown(pdf)
    ocr_path.write_text(text, encoding="utf-8")
    try:
        import json

        meta_path.write_text(
            json.dumps(
                {
                    "chars": len(text),
                    "empty": not bool(text.strip()),
                    "tesseract": True,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except OSError:
        pass
    return text, False
