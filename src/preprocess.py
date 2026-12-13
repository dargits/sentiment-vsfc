"""NGUỒN DUY NHẤT cho tiền xử lý văn bản (dùng chung train, evaluate và app).

Thư viện tách từ duy nhất của dự án: `pyvi` (ViTokenizer), không cần Java.
Hạn chế (ghi trong docs/limitations.md): PhoBERT gốc được huấn luyện với đầu vào
tách bằng VnCoreNLP/RDRSegmenter, còn ở đây dùng pyvi nên có sai khác nhỏ.

Các bước chuẩn hóa điều khiển bằng `PreprocessConfig` (có giá trị mặc định), để
có thể thử nghiệm lại mà không sửa code.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from functools import lru_cache

from src.abbreviations import ABBREVIATIONS

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_REPEAT_RE = re.compile(r"(.)\1{2,}")  # ký tự lặp >= 3 lần liên tiếp
_SPACE_RE = re.compile(r"\s+")
_ABBR_RE = re.compile(
    r"(?<![\w])(" + "|".join(sorted(map(re.escape, ABBREVIATIONS), key=len, reverse=True)) + r")(?![\w])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PreprocessConfig:
    """Các tùy chọn tiền xử lý; mặc định là cấu hình dùng cho mọi mô hình."""

    normalize_unicode: bool = True   # NFC để chữ có dấu tổ hợp/dựng sẵn thống nhất
    lowercase: bool = True           # hạ chữ thường
    remove_urls_emails: bool = True  # bỏ URL/email (cũng tránh lưu thông tin cá nhân)
    collapse_repeats: bool = True    # "quááááá" -> "quá"
    expand_abbreviations: bool = True
    segment: bool = True             # tách từ bằng pyvi (nối bằng "_")

    def to_dict(self) -> dict[str, bool]:
        """Dạng dict để ghi vào log.json."""
        return asdict(self)


DEFAULT_CONFIG = PreprocessConfig()


@lru_cache(maxsize=1)
def _get_tokenizer():
    """Nạp pyvi một lần (import chậm)."""
    from pyvi import ViTokenizer
    return ViTokenizer


def _expand_abbr(text: str) -> str:
    return _ABBR_RE.sub(lambda m: ABBREVIATIONS[m.group(1).lower()], text)


def clean_text(text: str | None, config: PreprocessConfig = DEFAULT_CONFIG) -> str:
    """Chuẩn hóa một câu và (tùy chọn) tách từ. Đầu vào None/rỗng trả về "".

    Tính chất: `clean_text(clean_text(x)) == clean_text(x)` (idempotent), vì dấu "_"
    do bước tách từ tạo ra được đổi lại thành khoảng trắng trước khi tách lại.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    if config.normalize_unicode:
        text = unicodedata.normalize("NFC", text)
    if config.lowercase:
        text = text.lower()
    if config.remove_urls_emails:
        text = _EMAIL_RE.sub(" ", _URL_RE.sub(" ", text))
    text = text.replace("_", " ")  # bỏ dấu nối của lần tách từ trước (idempotent)
    if config.collapse_repeats:
        text = _REPEAT_RE.sub(r"\1", text)
    if config.expand_abbreviations:
        text = _expand_abbr(text)
    text = _SPACE_RE.sub(" ", text).strip()
    if config.segment and text:
        text = _SPACE_RE.sub(" ", _get_tokenizer().tokenize(text)).strip()
    return text


def clean_texts(texts: list[str], config: PreprocessConfig = DEFAULT_CONFIG) -> list[str]:
    """Áp `clean_text` cho danh sách câu."""
    return [clean_text(t, config) for t in texts]
