"""Kiểm thử tiền xử lý: chuẩn hóa, viết tắt, tách từ, đầu vào rỗng, idempotent, cấu hình."""
import unicodedata

import pytest

from src.preprocess import DEFAULT_CONFIG, PreprocessConfig, clean_text, clean_texts

NO_SEG = PreprocessConfig(segment=False)


@pytest.mark.parametrize("empty", [None, "", "   ", "\n\t"])
def test_empty_input_returns_empty_string(empty):
    assert clean_text(empty) == ""


def test_unicode_nfc_normalization():
    decomposed = unicodedata.normalize("NFD", "giảng viên")
    assert clean_text(decomposed, NO_SEG) == "giảng viên"


def test_lowercase_default_and_switch_off():
    assert clean_text("GIẢNG VIÊN Tốt", NO_SEG) == "giảng viên tốt"
    keep = PreprocessConfig(segment=False, lowercase=False)
    assert clean_text("GIẢNG VIÊN Tốt", keep) == "GIẢNG VIÊN Tốt"


def test_abbreviation_expansion_whole_word_only():
    assert clean_text("gv dạy ko hay", NO_SEG) == "giảng viên dạy không hay"
    # "k" nằm trong từ khác thì không bị thay
    assert clean_text("kiến thức", NO_SEG) == "kiến thức"


def test_repeated_characters_collapsed():
    assert clean_text("hay quááááá", NO_SEG) == "hay quá"


def test_urls_and_emails_removed():
    out = clean_text("xem http://abc.com hoặc mail a.b@x.com nhé", NO_SEG)
    assert "http" not in out and "@" not in out


def test_whitespace_collapsed():
    assert clean_text("  thầy   dạy \n hay ", NO_SEG) == "thầy dạy hay"


def test_segmentation_joins_compound_words():
    out = clean_text("Sinh viên rất hài lòng")
    assert "sinh_viên" in out.split()


def test_idempotent():
    samples = ["Giảng viên dạy rất nhiệt tình!!!", "ko hiểu bài, gv nói nhanh quááááá",
               "Phòng học nóng, máy chiếu hỏng :(", "Chương trình đào tạo nặng lý thuyết"]
    for s in samples:
        once = clean_text(s)
        assert clean_text(once) == once


def test_deterministic():
    s = "Thầy dạy dễ hiểu, cơ sở vật chất ổn"
    assert clean_text(s) == clean_text(s)


def test_clean_texts_batch_matches_single():
    xs = ["Thầy hay", "", "phòng học nóng"]
    assert clean_texts(xs) == [clean_text(x) for x in xs]


def test_config_to_dict_and_default():
    d = DEFAULT_CONFIG.to_dict()
    assert d["lowercase"] is True and d["segment"] is True
