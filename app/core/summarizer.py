"""Summarisation pipeline: clean -> tokenise -> route by length -> BART encoder-decoder -> guard.

The model is the pretrained facebook/bart-large-cnn checkpoint (no fine-tuning). Long documents are handled
either by truncation to BART's 1,024-token window, or by sentence-aware chunk-and-merge.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from typing import Optional

from ..config import Settings
from .guard import apply_guard, grounding
from .preprocessing import clean_text

log = logging.getLogger(__name__)

_SPLIT_RE = re.compile(r"(?<=[.;:])\s+(?=[A-Z(\d])|\n{2,}")


class Summarizer:
    def __init__(self, model, tokenizer, settings: Settings, device: str, source: str):
        import torch

        self._torch = torch
        self.model, self.tok, self.s = model, tokenizer, settings
        self.device, self.source = device, source
        self._lock = threading.Lock()          # one generation at a time on the shared model

    # ------------------------------------------------------------------ helpers
    @property
    def window(self) -> int:
        return self.s.max_input_tokens - 2     # minus <s> and </s>

    def count_tokens(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False, verbose=False)["input_ids"])

    def target_ratio(self, n_tokens: int) -> float:
        if n_tokens < 400:
            return self.s.ratio_short
        return self.s.ratio_medium if n_tokens < 1500 else self.s.ratio_long

    def info(self) -> dict:
        params = sum(p.numel() for p in self.model.parameters()) / 1e6
        return {
            "model": self.source, "base_model": self.s.hub_model_id, "fine_tuned": False,
            "device": self.device, "dtype": str(next(self.model.parameters()).dtype).replace("torch.", ""),
            "parameters_millions": round(params, 1), "max_input_tokens": self.s.max_input_tokens,
            "max_summary_tokens": self.s.max_summary_tokens, "num_beams": self.s.num_beams,
        }

    # ------------------------------------------------------------------ generation
    def _generate(self, text: str, ratio: Optional[float] = None) -> str:
        n_full = self.count_tokens(text)
        enc = self.tok(text, max_length=self.s.max_input_tokens, truncation=True, return_tensors="pt").to(self.model.device)
        r = ratio if ratio else self.target_ratio(n_full)
        max_new = max(24, min(self.s.max_summary_tokens, int(n_full * r)))
        max_new = min(max_new, max(12, n_full))                 # never longer than the source
        min_new = min(int(max_new * 0.5), n_full // 2)
        with self._lock, self._torch.inference_mode():
            out = self.model.generate(
                **enc, num_beams=self.s.num_beams, max_new_tokens=max_new, min_new_tokens=min_new, min_length=0,
                no_repeat_ngram_size=self.s.no_repeat_ngram_size, length_penalty=self.s.length_penalty,
                early_stopping=True, use_cache=True)
        return self.tok.decode(out[0], skip_special_tokens=True).strip()

    def _chunks(self, text: str) -> list[str]:
        sents = [s.strip() for s in _SPLIT_RE.split(text) if s and s.strip()]
        lens = [len(x) for x in self.tok(sents, add_special_tokens=False, verbose=False)["input_ids"]]
        chunks, cur, cur_len = [], [], 0
        for sent, n in zip(sents, lens):
            if cur and cur_len + n > self.window:
                chunks.append(" ".join(cur)); cur, cur_len = [], 0
            cur.append(sent); cur_len += n
        if cur:
            chunks.append(" ".join(cur))
        return chunks

    def _summarize_long(self, text: str, ratio: Optional[float], depth: int = 0) -> str:
        """Fits the window -> one pass. Otherwise summarise each chunk, merge, and summarise the merge."""
        if self.count_tokens(text) <= self.window or depth >= 3:
            return self._generate(text, ratio)
        partials = [self._generate(chunk) for chunk in self._chunks(text)]
        return self._summarize_long(" ".join(partials), ratio, depth + 1)

    # ------------------------------------------------------------------ public API
    def summarize(self, text: str, guard: bool = True, long_mode: str = "truncate",
                  ratio: Optional[float] = None) -> dict:
        t0 = time.perf_counter()
        cleaned = clean_text(text)
        if len(cleaned) < 20:
            raise ValueError("The document is too short to summarise.")

        n = self.count_tokens(cleaned)
        exceeds = n > self.window
        if not exceeds:
            route, warning = "single pass", None
        elif long_mode == "chunk":
            route, warning = "chunk and merge", None
        else:
            route = f"first {self.window:,} tokens only"
            warning = (f"This document has {n:,} tokens. Only the first {self.window:,} were summarised, "
                       "so later clauses are not covered.")

        raw = self._summarize_long(cleaned, ratio) if (exceeds and long_mode == "chunk") else self._generate(cleaned, ratio)
        final, report = apply_guard(raw, cleaned) if guard else (raw, {"dropped": [], "warning": None})
        if report.get("warning"):
            warning = f"{warning} {report['warning']}" if warning else report["warning"]

        m = self.count_tokens(final)
        return {
            "summary": final, "source_tokens": n, "summary_tokens": m, "compression": round(m / max(n, 1), 4),
            "route": route, "warning": warning, "dropped_sentences": report.get("dropped", []),
            "grounding": grounding(final, cleaned), "guard_applied": guard,
            "model": self.source, "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }

    def dry_run(self, text: str, steps: int = 8) -> dict:
        from .inspector import dry_run
        return dry_run(self, text, steps)
