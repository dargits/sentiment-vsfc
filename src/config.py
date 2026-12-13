"""Hằng số dùng chung toàn dự án (đường dẫn, nhãn, seed, độ dài tối đa).

Mọi đường dẫn tính tương đối từ vị trí file này nên chạy được cả local lẫn Colab.
Một số giá trị có thể ghi đè bằng biến môi trường (dùng cho app/Docker).
"""
from __future__ import annotations

import os
from pathlib import Path

# ---- Đường dẫn ----
ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
CUSTOM_DIR: Path = DATA_DIR / "custom"
CUSTOM_CSV: Path = CUSTOM_DIR / "custom_100.csv"
MODELS_DIR: Path = ROOT_DIR / "models"
RESULTS_DIR: Path = ROOT_DIR / "results"
FIGURES_DIR: Path = ROOT_DIR / "docs" / "figures"

# ---- Nhãn ----
# Thứ tự id trùng với bộ UIT-VSFC gốc (0,1,2 / 0,1,2,3).
SENTIMENT_LABELS: list[str] = ["tiêu cực", "trung tính", "tích cực"]
TOPIC_LABELS: list[str] = ["giảng viên", "chương trình đào tạo", "cơ sở vật chất", "khác"]

SENTIMENT2ID: dict[str, int] = {n: i for i, n in enumerate(SENTIMENT_LABELS)}
ID2SENTIMENT: dict[int, str] = {i: n for n, i in SENTIMENT2ID.items()}
TOPIC2ID: dict[str, int] = {n: i for i, n in enumerate(TOPIC_LABELS)}
ID2TOPIC: dict[int, str] = {i: n for n, i in TOPIC2ID.items()}

# Tên tác vụ -> danh sách nhãn (dùng chung cho train/evaluate)
TASK_LABELS: dict[str, list[str]] = {
    "sentiment": SENTIMENT_LABELS,
    "topic": TOPIC_LABELS,
}

# Tên split của UIT-VSFC
SPLITS: tuple[str, ...] = ("train", "validation", "test")

# ---- Huấn luyện / suy luận ----
DEFAULT_SEED: int = 42
MAX_LEN: int = 128          # số token tối đa cho mô hình học sâu
MAX_CHARS: int = int(os.environ.get("MAX_CHARS", 1000))  # độ dài văn bản tối đa app chấp nhận
