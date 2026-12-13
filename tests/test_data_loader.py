"""Kiểm thử data_loader: tập tự soạn thiếu/sai định dạng, nhãn dạng tên hoặc id."""
import pandas as pd
import pytest

from src.data_loader import load_custom, load_split


def test_custom_missing_returns_none(tmp_path):
    assert load_custom(tmp_path / "khong_ton_tai.csv") is None


def test_custom_empty_labels_returns_none(tmp_path):
    p = tmp_path / "c.csv"
    pd.DataFrame({"text": ["a"], "sentiment": [None], "topic": [None]}).to_csv(p, index=False)
    assert load_custom(p) is None


def test_custom_accepts_names_and_ids(tmp_path):
    p = tmp_path / "c.csv"
    pd.DataFrame({"text": ["a", "b"], "sentiment": ["tích cực", 0],
                  "topic": [0, "cơ sở vật chất"]}).to_csv(p, index=False)
    df = load_custom(p)
    assert df["sentiment"].tolist() == [2, 0]
    assert df["topic"].tolist() == [0, 2]


def test_custom_bad_label_raises_clear_error(tmp_path):
    p = tmp_path / "c.csv"
    pd.DataFrame({"text": ["a"], "sentiment": ["vui"], "topic": [0]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="sentiment"):
        load_custom(p)


def test_load_split_errors(tmp_path):
    with pytest.raises(ValueError):
        load_split("dev")
    with pytest.raises(FileNotFoundError, match="download.py"):
        load_split("train", raw_dir=tmp_path)
