"""Đọc UIT-VSFC (train/validation/test gốc) và tập tự soạn `custom_100.csv`.

DataFrame trả về có cột: `text` (chưa tiền xử lý), `sentiment` (id), `topic` (id).
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src.config import (CUSTOM_CSV, RAW_DIR, SENTIMENT2ID, SENTIMENT_LABELS, SPLITS,
                        TOPIC2ID, TOPIC_LABELS)

logger = logging.getLogger(__name__)
REQUIRED_COLUMNS = ["text", "sentiment", "topic"]


def load_split(split: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Đọc một split gốc ('train' | 'validation' | 'test')."""
    if split not in SPLITS:
        raise ValueError(f"split phải thuộc {SPLITS}, nhận được {split!r}")
    path = Path(raw_dir) / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Không thấy {path}. Hãy chạy `python data/download.py` trước.")
    df = pd.read_csv(path, encoding="utf-8")
    df["text"] = df["text"].fillna("").astype(str)
    return df[REQUIRED_COLUMNS].reset_index(drop=True)


def load_vsfc(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Đọc cả 3 split: {'train':..., 'validation':..., 'test':...}."""
    return {s: load_split(s, raw_dir) for s in SPLITS}


def _to_id(series: pd.Series, name2id: dict[str, int], labels: list[str], col: str) -> pd.Series:
    """Chấp nhận nhãn dạng id (0,1,2) hoặc tên ('tích cực'); báo lỗi rõ nếu sai."""
    def conv(v: object) -> int:
        s = str(v).strip().lower()
        if s in name2id:
            return name2id[s]
        if s.isdigit() and int(s) < len(labels):
            return int(s)
        raise ValueError(f"Cột '{col}' có giá trị không hợp lệ {v!r}; hợp lệ: {labels}")
    return series.map(conv)


def load_custom(path: Path = CUSTOM_CSV) -> pd.DataFrame | None:
    """Đọc tập tự soạn; trả về None (kèm cảnh báo) nếu file chưa có hoặc chưa có nhãn.

    Cột bắt buộc: text, sentiment, topic (nhãn là id hoặc tên tiếng Việt).
    """
    path = Path(path)
    if not path.exists():
        logger.warning("Chưa có %s (tập tự soạn) — bỏ qua đánh giá trên tập này.", path)
        return None
    df = pd.read_csv(path, encoding="utf-8")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} thiếu cột {missing}; cần {REQUIRED_COLUMNS}")
    df = df.dropna(subset=["text", "sentiment", "topic"]).copy()
    if df.empty:
        logger.warning("%s chưa có dòng nào đã gán nhãn — bỏ qua.", path)
        return None
    df["text"] = df["text"].astype(str)
    df["sentiment"] = _to_id(df["sentiment"], SENTIMENT2ID, SENTIMENT_LABELS, "sentiment")
    df["topic"] = _to_id(df["topic"], TOPIC2ID, TOPIC_LABELS, "topic")
    return df[REQUIRED_COLUMNS].reset_index(drop=True)
