import pytest

from cs_metrics import is_vi, lang_errors


@pytest.mark.parametrize("word", ["anh", "dạ", "kiểm", "người", "nghiêng", "khuya", "quyết", "Đồng", "giữa"])
def test_vietnamese_syllables(word):
    assert is_vi(word)


@pytest.mark.parametrize("word", ["deadline", "gpu", "fine", "tuning", "api", "runtime", "nvidia", "2024", ""])
def test_english_and_other_words(word):
    assert not is_vi(word)


def test_perfect_match():
    r = lang_errors(["anh chạy trên gpu nhé"], ["anh chạy trên gpu nhé"])
    assert r == {"vi_wer": 0.0, "cs_wer": 0.0, "n_vi_words": 4, "n_en_words": 1}


def test_deleted_english_word_counts_as_cs_error():
    r = lang_errors(["chạy trên gpu"], ["chạy trên"])
    assert r["cs_wer"] == 100.0 and r["vi_wer"] == 0.0


def test_transliterated_english_word():
    # "google" bị phiên âm thành "gu gồ": 1 lỗi thay thế (EN) + 1 từ Việt chèn thêm (VI)
    r = lang_errors(["tìm trên google"], ["tìm trên gu gồ"])
    assert r["cs_wer"] == 100.0
    assert r["vi_wer"] == 50.0


def test_no_english_words_gives_none():
    r = lang_errors(["xin chào"], ["xin chào okay"])
    assert r["cs_wer"] is None and r["n_en_words"] == 0
    assert r["vi_wer"] == 0.0     # từ chèn "okay" là EN, không tính vào VI-WER


def test_empty_references_are_skipped():
    assert lang_errors(["", "  "], ["a", "b"]) == {}
