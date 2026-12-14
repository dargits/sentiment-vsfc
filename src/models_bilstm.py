"""Kiến trúc BiLSTM + Vocabulary xây chỉ từ tập train (không rò rỉ dữ liệu).

- Embedding khởi tạo ngẫu nhiên mặc định, không phụ thuộc vector tải ngoài.
- Hỗ trợ padding động theo batch và masked mean pooling (bỏ qua vị trí <pad>).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1


class Vocab:
    """Từ điển ánh xạ token -> id, chỉ xây dựng trên tập train."""

    def __init__(self, itos: list[str] | None = None) -> None:
        self.itos: list[str] = list(itos) if itos is not None else [PAD_TOKEN, UNK_TOKEN]
        self.stoi: dict[str, int] = {tok: i for i, tok in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(
        cls,
        cleaned_texts: list[str],
        min_freq: int = 2,
        max_size: int | None = None,
    ) -> "Vocab":
        """Xây từ vựng từ danh sách câu ĐÃ tiền xử lý (chỉ gọi trên tập train)."""
        counter: Counter[str] = Counter()
        for text in cleaned_texts:
            counter.update(text.split())
        tokens = [tok for tok, freq in counter.most_common() if freq >= min_freq]
        if max_size is not None:
            tokens = tokens[: max(0, max_size - 2)]
        return cls([PAD_TOKEN, UNK_TOKEN, *tokens])

    def encode(self, cleaned_text: str, max_len: int) -> list[int]:
        """Chuyển câu đã tiền xử lý sang danh sách id (cắt ở max_len)."""
        ids = [self.stoi.get(tok, UNK_ID) for tok in cleaned_text.split()[:max_len]]
        return ids if ids else [UNK_ID]

    def to_dict(self) -> dict[str, Any]:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Vocab":
        return cls(data["itos"])


class BiLSTMDataset(Dataset):
    """Dataset trả về (token_ids, label) cho từng câu."""

    def __init__(
        self,
        cleaned_texts: list[str],
        labels: list[int] | None,
        vocab: Vocab,
        max_len: int = 128,
    ) -> None:
        self.encoded = [vocab.encode(t, max_len) for t in cleaned_texts]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        label = int(self.labels[idx]) if self.labels is not None else -1
        return self.encoded[idx], label


def collate_bilstm_batch(
    batch: list[tuple[list[int], int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Padding động theo câu dài nhất trong batch -> (input_ids, lengths, labels)."""
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    max_len = int(lengths.max().item())
    padded = torch.full((len(seqs), max_len), PAD_ID, dtype=torch.long)
    for i, seq in enumerate(seqs):
        padded[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return padded, lengths, torch.tensor(labels, dtype=torch.long)


class BiLSTMClassifier(nn.Module):
    """Embedding -> BiLSTM -> Masked Mean Pooling -> Dropout -> Linear."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_id: int = PAD_ID,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.emb_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Trả về logits có kích thước (batch_size, num_classes)."""
        emb = self.emb_dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(
            emb, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=input_ids.size(1)
        )
        # Masked mean pooling chỉ tính trung bình trên token thật (khác <pad>)
        mask = (input_ids != self.pad_id).unsqueeze(-1).float()
        summed = (out * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / denom
        return self.fc(self.dropout(pooled))


def compute_class_weights(
    labels: list[int], num_classes: int, device: torch.device
) -> torch.Tensor:
    """Tính trọng số lớp dạng balanced: N / (C * n_c) để xử lý mất cân bằng."""
    counts = Counter(int(y) for y in labels)
    total = len(labels)
    weights = [
        total / (num_classes * max(counts.get(c, 0), 1)) for c in range(num_classes)
    ]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def save_bilstm_checkpoint(
    path: str | Path,
    model: BiLSTMClassifier,
    vocab: Vocab,
    model_config: dict[str, Any],
) -> Path:
    """Lưu trọng số mô hình, từ vựng và cấu hình kiến trúc."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab": vocab.to_dict(),
            "model_config": model_config,
        },
        path,
    )
    return path


def load_bilstm_checkpoint(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[BiLSTMClassifier, Vocab, dict[str, Any]]:
    """Nạp BiLSTM đã lưu về `device` ở chế độ eval()."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    vocab = Vocab.from_dict(ckpt["vocab"])
    cfg = ckpt["model_config"]
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        num_classes=cfg["num_classes"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, vocab, cfg
