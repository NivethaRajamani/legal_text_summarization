"""Faithfulness guard (brief section 4.4).

Legal text is high-stakes, so every number, date and amount in a summary must appear in the source.
Capitalised terms (parties, defined terms) are also checked, and reported as a signal.

Limits to state honestly: this checks that facts are *present* in the source, not that they are used
correctly, and a spelled-out number ("ten") will not match a digit ("10").
"""
from __future__ import annotations

import re

STOP = {"the", "and", "this", "that", "such", "each", "any", "all", "other", "under", "with",
        "from", "for", "not", "shall", "may", "its", "his", "her"}

_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z&'\-]*")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def number_set(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM_RE.findall(text)}


def cap_terms(text: str) -> set[str]:
    """Capitalised words that are not sentence-initial (likely parties, places, defined terms)."""
    terms: set[str] = set()
    for sent in _SENT_SPLIT.split(text):
        words = _WORD_RE.findall(sent)
        for w in words[1:]:
            if w[0].isupper() and len(w) > 2 and w.lower() not in STOP:
                terms.add(w.lower())
    return terms


def grounding(summary: str, source: str) -> dict:
    s_nums, src_nums = number_set(summary), number_set(source)
    src_words = {w.lower() for w in _WORD_RE.findall(source)}
    s_terms = cap_terms(summary)
    bad_terms = {t for t in s_terms if not (t in src_words or t.rstrip("s") in src_words or t + "s" in src_words)}
    bad_nums = s_nums - src_nums
    return {
        "num_score": 1.0 if not s_nums else 1 - len(bad_nums) / len(s_nums),
        "term_score": 1.0 if not s_terms else 1 - len(bad_terms) / len(s_terms),
        "n_numbers": len(s_nums),
        "n_terms": len(s_terms),
        "ungrounded_numbers": sorted(bad_nums),
        "ungrounded_terms": sorted(bad_terms),
    }


def apply_guard(summary: str, source: str) -> tuple[str, dict]:
    """Drop every summary sentence that contains a number not present in the source."""
    src_nums = number_set(source)
    kept, dropped = [], []
    for sent in _SENT_SPLIT.split(summary.strip()):
        (dropped if (number_set(sent) - src_nums) else kept).append(sent)
    if not kept:
        return summary, {"dropped": [], "warning": "Every sentence contained a number not found in the source; the summary is shown unfiltered."}
    return " ".join(kept), {"dropped": dropped, "warning": None}
