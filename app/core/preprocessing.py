"""Text preprocessing: light, document-type-agnostic cleaning (brief section 4.3 - no templates)."""
from __future__ import annotations

import re


def clean_text(text: str) -> str:
    """Normalise whitespace and line breaks while leaving numbering, defined terms and amounts untouched."""
    t = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"-\n(?=[a-z])", "", t)                            # re-join hyphenated line breaks
    t = re.sub(r"(?im)^\s*page\s+\d+(\s+of\s+\d+)?\s*$", "", t)    # drop 'Page X of Y' lines
    t = re.sub(r"[ \t\u00a0]+", " ", t)
    t = re.sub(r" ?\n ?", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def word_count(text: str) -> int:
    return len(text.split())


def decode_upload(data: bytes, max_bytes: int) -> str:
    """Decode an uploaded file as UTF-8 plain text (brief section 5)."""
    if len(data) > max_bytes:
        raise ValueError(f"File is larger than {max_bytes // 1000} KB.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("File is not valid UTF-8 plain text.") from exc
