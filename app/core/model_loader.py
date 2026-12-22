"""Loads the saved (pretrained, not fine-tuned) BART model. torch/transformers are imported lazily."""
from __future__ import annotations

import logging

from ..config import Settings

log = logging.getLogger(__name__)


def load_model(settings: Settings):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    local_ok = (settings.model_dir / "config.json").exists()
    source = str(settings.model_dir) if local_ok else settings.hub_model_id
    if not local_ok:
        log.warning("Saved model not found at %s - downloading %s from the Hugging Face Hub instead.",
                    settings.model_dir, settings.hub_model_id)

    device = settings.device if settings.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32

    log.info("Loading %s on %s (%s)...", source, device, dtype)
    tokenizer = AutoTokenizer.from_pretrained(source)
    try:   # 'eager' attention lets the pipeline inspector return real attention weights
        model = AutoModelForSeq2SeqLM.from_pretrained(source, torch_dtype=dtype, attn_implementation="eager")
    except (TypeError, ValueError):
        model = AutoModelForSeq2SeqLM.from_pretrained(source, torch_dtype=dtype)
    model.to(device).eval()
    model.config.use_cache = True
    return model, tokenizer, device, source
