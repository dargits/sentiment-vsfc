"""Tải UIT-VSFC về `data/raw/{train,validation,test}.csv` (cột: text, sentiment, topic).

Nguồn: Hugging Face `uitnlp/vietnamese_students_feedback` (bản parquet tự động chuyển đổi
ở nhánh `refs/convert/parquet`, vì bản gốc dùng loading script tải từ Google Drive mà
`datasets>=4` không còn hỗ trợ). Phương án dự phòng: `datasets.load_dataset`.

Giấy phép trên dataset card: `unknown` (không rõ). Chỉ dùng cho mục đích học thuật.
Dữ liệu KHÔNG được commit (đã nằm trong .gitignore).

Chạy: `python data/download.py [--force]` (local hoặc Colab).
"""
from __future__ import annotations

import argparse
import io
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import RAW_DIR, SPLITS  # noqa: E402
from src.utils import write_json  # noqa: E402

REPO_ID = "uitnlp/vietnamese_students_feedback"
PARQUET_URL = (
    "https://huggingface.co/datasets/" + REPO_ID
    + "/resolve/refs%2Fconvert%2Fparquet/default/{split}/0000.parquet"
)
# Tên cột gốc -> tên cột của dự án
COLUMN_MAP = {"sentence": "text", "sentiment": "sentiment", "topic": "topic"}


def _from_http(split: str) -> pd.DataFrame:
    """Tải file parquet của một split qua HTTP."""
    with urllib.request.urlopen(PARQUET_URL.format(split=split), timeout=60) as resp:
        return pd.read_parquet(io.BytesIO(resp.read()))


def _from_datasets() -> dict[str, pd.DataFrame]:
    """Dự phòng: dùng thư viện `datasets` (bản parquet)."""
    from datasets import load_dataset

    ds = load_dataset(REPO_ID, revision="refs/convert/parquet")
    return {s: ds[s].to_pandas() for s in SPLITS}


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(COLUMN_MAP) - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột {missing}; cột hiện có: {list(df.columns)}")
    return df[list(COLUMN_MAP)].rename(columns=COLUMN_MAP)


def download(out_dir: Path = RAW_DIR, force: bool = False) -> dict[str, int]:
    """Tải và lưu 3 split; trả về số câu mỗi split."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not force and all((out_dir / f"{s}.csv").exists() for s in SPLITS):
        print(f"Đã có dữ liệu trong {out_dir}; dùng --force để tải lại.")
    else:
        try:
            frames = {s: _from_http(s) for s in SPLITS}
        except Exception as exc:  # noqa: BLE001 - mọi lỗi mạng đều chuyển sang dự phòng
            print(f"Tải HTTP lỗi ({exc!r}); thử `datasets`...")
            frames = _from_datasets()
        for split, df in frames.items():
            _normalize(df).to_csv(out_dir / f"{split}.csv", index=False, encoding="utf-8")
        write_json({"source": f"https://huggingface.co/datasets/{REPO_ID}",
                    "license": "unknown (theo dataset card); chỉ dùng cho học thuật",
                    "citation": "Nguyen et al., UIT-VSFC, KSE 2018, doi:10.1109/KSE.2018.8573337"},
                   out_dir / "SOURCE.json")
    sizes = {s: len(pd.read_csv(out_dir / f"{s}.csv")) for s in SPLITS}
    print("Số câu:", sizes)
    return sizes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RAW_DIR, help="thư mục lưu dữ liệu thô")
    parser.add_argument("--force", action="store_true", help="tải lại dù đã có")
    args = parser.parse_args()
    download(args.out, args.force)
