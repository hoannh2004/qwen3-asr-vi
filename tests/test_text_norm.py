from make_jsonl import norm_text, norm_wer


def test_norm_text():
    assert norm_text("Xin chào, GPU!  Deadline: thứ Sáu.") == "xin chào gpu deadline thứ sáu"


def test_norm_text_nfc():
    decomposed = "tiếng".encode().decode()  # cùng chuỗi, kiểm tra NFD -> NFC
    import unicodedata
    assert norm_text(unicodedata.normalize("NFD", decomposed)) == "tiếng"


def test_norm_wer_vietnamese_numbers():
    assert norm_wer("98%") == norm_wer("chín mươi tám phần trăm")
    assert norm_wer("1.000 người") == norm_wer("một nghìn người")


def test_norm_wer_english_year_and_thousands():
    assert norm_wer("In 1999, 1,250 people", "English") == "in nineteen ninety nine one thousand two hundred and fifty people"
