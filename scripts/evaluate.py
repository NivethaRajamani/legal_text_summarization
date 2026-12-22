"""Score the pipeline on BillSum with ROUGE and the grounding check (brief 4.5 / 6.1).
    python scripts/evaluate.py --n 50 --long-mode truncate
Needs requirements-dev.txt and an internet connection for the dataset. Not part of the web app."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import evaluate
import numpy as np
from datasets import load_dataset

from app.config import get_settings
from app.core.model_loader import load_model
from app.core.preprocessing import clean_text
from app.core.summarizer import Summarizer

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--long-mode", choices=["truncate", "chunk"], default="truncate")
ap.add_argument("--no-guard", action="store_true")
args = ap.parse_args()

settings = get_settings()
model, tok, device, source = load_model(settings)
summ = Summarizer(model, tok, settings, device, source)

try:
    ds = load_dataset("FiscalNote/billsum", split="test")
except Exception:
    ds = load_dataset("billsum", split="test")
ds = ds.shuffle(seed=42).select(range(args.n))

preds, refs, num, term, comp = [], [], [], [], []
for ex in ds:
    r = summ.summarize(clean_text(ex["text"]), guard=not args.no_guard, long_mode=args.long_mode)
    preds.append(r["summary"]); refs.append(ex["summary"])
    num.append(r["grounding"]["num_score"]); term.append(r["grounding"]["term_score"]); comp.append(r["compression"])

rouge = evaluate.load("rouge").compute(predictions=preds, references=refs, use_stemmer=True)
out = {"n": args.n, "long_mode": args.long_mode, "guard": not args.no_guard,
       "rouge1": rouge["rouge1"], "rouge2": rouge["rouge2"], "rougeL": rouge["rougeL"],
       "number_grounding": float(np.mean(num)), "term_grounding": float(np.mean(term)),
       "median_compression": float(np.median(comp))}
print(json.dumps(out, indent=2))
