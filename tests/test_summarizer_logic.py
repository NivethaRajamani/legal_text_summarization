"""Routing / chunking logic tested with a fake tokenizer (words = tokens) and a stubbed generator, so no model is needed."""
from app.config import Settings
from app.core.summarizer import Summarizer


class FakeTok:
    def __call__(self, x, add_special_tokens=False, verbose=False, **kw):
        if isinstance(x, str):
            return {"input_ids": x.split()}
        return {"input_ids": [s.split() for s in x]}


def make(window_tokens=12):
    s = Summarizer.__new__(Summarizer)
    s.tok, s.s, s.source, s.device = FakeTok(), Settings(max_input_tokens=window_tokens), "fake", "cpu"
    s._generate = lambda text, ratio=None: "The parties agree."
    return s


SHORT = "This agreement is made between Northwind and Contoso for services."   # 10 words
LONG = " ".join(f"Clause {i} applies to the parties." for i in range(1, 9))     # 48 words


def test_short_document_single_pass():
    r = make().summarize(SHORT)
    assert r["route"] == "single pass" and r["warning"] is None


def test_long_document_truncate_warns():
    r = make().summarize(LONG, long_mode="truncate")
    assert "first" in r["route"] and "Only the first" in r["warning"]


def test_long_document_chunk_merges():
    r = make().summarize(LONG, long_mode="chunk")
    assert r["route"] == "chunk and merge" and r["warning"] is None


def test_chunks_respect_window():
    s = make()
    chunks = s._chunks(LONG)
    assert len(chunks) > 1 and all(len(c.split()) <= s.window + 7 for c in chunks)
    assert " ".join(chunks).split() == LONG.split()


def test_too_short_rejected():
    import pytest
    with pytest.raises(ValueError):
        make().summarize("tiny")
