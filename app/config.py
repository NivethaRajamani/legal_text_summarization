"""Central configuration. Every value can be overridden with an environment variable (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # ---- model ----
    model_dir: Path = Path(_env("MODEL_DIR", str(BASE_DIR / "models" / "bart_large_cnn_pretrained")))
    hub_model_id: str = _env("HUB_MODEL_ID", "facebook/bart-large-cnn")   # used only if model_dir is missing
    device: str = _env("DEVICE", "auto")                                  # auto | cpu | cuda

    # ---- generation ----
    max_input_tokens: int = int(_env("MAX_INPUT_TOKENS", "1024"))         # BART's encoder window
    max_summary_tokens: int = int(_env("MAX_SUMMARY_TOKENS", "256"))
    num_beams: int = int(_env("NUM_BEAMS", "4"))                          # lower (e.g. 2) for faster CPU runs
    no_repeat_ngram_size: int = 3
    length_penalty: float = 1.5

    # ---- compression policy (summary tokens / source tokens) ----
    ratio_short: float = 0.40     # source < 400 tokens (single clause or notice)
    ratio_medium: float = 0.25    # 400 - 1,500 tokens
    ratio_long: float = 0.12      # > 1,500 tokens (BillSum references average about 11%)

    # ---- request limits ----
    max_chars: int = 300_000
    max_upload_bytes: int = 1_000_000


@lru_cache
def get_settings() -> Settings:
    return Settings()
