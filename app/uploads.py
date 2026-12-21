"""Validation for uploaded file names."""
from __future__ import annotations

from typing import Optional


def safe_pdf_name(filename: Optional[str]) -> str:
    """Return a bare PDF file name, or raise ValueError.

    Directory parts are dropped, so "../../etc/x.pdf" can only ever be saved
    as "x.pdf" inside the PDF folder. Windows separators are handled too.
    """
    name = (filename or "").replace("\\", "/").split("/")[-1].strip()
    if "\x00" in name or name.startswith(".") or not name.lower().endswith(".pdf"):
        raise ValueError(f"Not a valid PDF file name: {filename!r}")
    return name
