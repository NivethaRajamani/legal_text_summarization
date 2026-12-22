"""Download facebook/bart-large-cnn and save it where the app expects it (only needed if you did not copy
the folder saved from the Colab notebook).   python scripts/download_model.py"""
from pathlib import Path

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

target = Path(__file__).resolve().parent.parent / "models" / "bart_large_cnn_pretrained"
target.mkdir(parents=True, exist_ok=True)
AutoTokenizer.from_pretrained("facebook/bart-large-cnn").save_pretrained(target)
AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn").save_pretrained(target)
print("Saved to", target)
