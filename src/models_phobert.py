"""Mô hình PhoBERT (`vinai/phobert-base`) cho phân loại cảm xúc và chủ đề.

Nguyên tắc:
- Không tiền xử lý ở đây; đầu vào phải qua `src/preprocess.py` (tách từ bằng pyvi, nối bằng "_").
- `max_len` mặc định 256 (an toàn dưới giới hạn 258 vị trí của PhoBERT).
- Padding động theo batch (`collate_phobert_batch`) để tăng tốc huấn luyện và suy luận.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PHOBERT_MODEL_NAME = "vinai/phobert-base"
PHOBERT_MAX_LEN = 256


def load_phobert_tokenizer(model_name: str = PHOBERT_MODEL_NAME):
    """Nạp tokenizer của PhoBERT."""
    return AutoTokenizer.from_pretrained(model_name)


def build_phobert_model(
    num_classes: int,
    model_name: str = PHOBERT_MODEL_NAME,
):
    """Nạp `vinai/phobert-base` kèm đầu phân loại `num_classes` lớp."""
    return AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_classes
    )


class PhoBERTDataset(Dataset):
    """Dataset mã hóa câu đã tiền xử lý sang token id (chưa pad để pad động theo batch)."""

    def __init__(
        self,
        cleaned_texts: list[str],
        labels: list[int] | None,
        tokenizer: Any,
        max_len: int = PHOBERT_MAX_LEN,
    ) -> None:
        self.encodings = tokenizer(
            cleaned_texts,
            truncation=True,
            max_length=max_len,
            padding=False,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
        }
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def make_phobert_collator(pad_token_id: int):
    """Tạo hàm collate padding động theo câu dài nhất trong từng batch."""

    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :seq_len] = torch.tensor(
                item["attention_mask"], dtype=torch.long
            )
        out: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "labels" in batch[0]:
            out["labels"] = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
        return out

    return _collate


def save_phobert(model: Any, tokenizer: Any, out_dir: str | Path) -> Path:
    """Lưu trọng số và tokenizer vào thư mục `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return out_dir


def load_phobert(model_dir: str | Path, device: torch.device | str = "cpu"):
    """Nạp PhoBERT đã fine-tune từ thư mục `model_dir` ở chế độ eval()."""
    model_dir = Path(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()
    return model, tokenizer


def dir_size_mb(path: Path) -> float:
    """Tổng kích thước các file trong thư mục (MB)."""
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 4)
