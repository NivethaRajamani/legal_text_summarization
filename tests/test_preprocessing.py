import pytest

from app.core.preprocessing import clean_text, decode_upload, word_count


def test_clean_text_normalises():
    assert clean_text("Page 1 of 3\nhyphen-\nated  text\n\n\n\nok") == "hyphenated text\n\nok"


def test_clean_text_keeps_amounts_and_numbering():
    t = "2. Fees. Pay $12,500 within thirty (30) days."
    assert clean_text(t) == t


def test_decode_upload_ok_and_bom():
    assert decode_upload("\ufeffHello".encode("utf-8"), 100) == "Hello"


def test_decode_upload_rejects_bad_bytes_and_size():
    with pytest.raises(ValueError):
        decode_upload(b"\xff\xfe\x00bad", 100)
    with pytest.raises(ValueError):
        decode_upload(b"x" * 101, 100)


def test_word_count():
    assert word_count("a b  c") == 3
