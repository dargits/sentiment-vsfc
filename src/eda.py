"""Thống kê và hình EDA cho UIT-VSFC; notebook `01_eda.ipynb` chỉ gọi `run_eda()`.

Chạy: `python -m src.eda` -> hình ở docs/figures/, số liệu ở results/eda_stats.json.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import (FIGURES_DIR, RESULTS_DIR, SENTIMENT_LABELS, SPLITS,  # noqa: E402
                        TOPIC_LABELS)
from src.data_loader import load_vsfc  # noqa: E402
from src.utils import write_json  # noqa: E402


def label_distribution(df: pd.DataFrame, col: str, labels: list[str]) -> dict[str, int]:
    """Số câu theo từng nhãn của cột `col`."""
    counts = df[col].value_counts().reindex(range(len(labels)), fill_value=0)
    return {labels[i]: int(c) for i, c in counts.items()}


def imbalance_ratio(counts: dict[str, int]) -> float:
    """Tỷ lệ lớp đông nhất / lớp ít nhất."""
    vals = [v for v in counts.values() if v > 0]
    return max(vals) / min(vals)


def compute_stats(data: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Tổng hợp số câu, phân bố nhãn, độ dài, mức mất cân bằng."""
    stats: dict[str, Any] = {"n_sentences": {s: len(d) for s, d in data.items()}}
    stats["n_total"] = sum(stats["n_sentences"].values())
    for col, labels in (("sentiment", SENTIMENT_LABELS), ("topic", TOPIC_LABELS)):
        per_split = {s: label_distribution(d, col, labels) for s, d in data.items()}
        total = {l: sum(per_split[s][l] for s in data) for l in labels}
        stats[f"{col}_distribution"] = {"per_split": per_split, "total": total,
                                        "imbalance_ratio": imbalance_ratio(total)}
    all_df = pd.concat(data.values(), ignore_index=True)
    words = all_df["text"].str.split().str.len()
    chars = all_df["text"].str.len()
    stats["length_words"] = {k: float(v) for k, v in words.describe().items()}
    stats["length_chars"] = {k: float(v) for k, v in chars.describe().items()}
    stats["empty_sentences"] = int((words == 0).sum())
    stats["duplicate_texts"] = int(all_df["text"].duplicated().sum())
    # rò rỉ: câu test trùng nguyên văn câu train
    train_texts = set(data["train"]["text"])
    stats["test_texts_in_train"] = int(data["test"]["text"].isin(train_texts).sum())
    return stats


def _bar(ax: plt.Axes, per_split: dict[str, dict[str, int]], labels: list[str], title: str) -> None:
    x = np.arange(len(labels))
    width = 0.27
    for i, split in enumerate(SPLITS):
        vals = [per_split[split][l] for l in labels]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=split)
        ax.bar_label(bars, fontsize=7)
    ax.set_xticks(x, labels, rotation=15)
    ax.set_title(title)
    ax.set_ylabel("số câu")
    ax.legend()


def plot_all(data: dict[str, pd.DataFrame], stats: dict[str, Any], out_dir: Path) -> list[Path]:
    """Vẽ và lưu các hình EDA; trả về danh sách file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    _bar(axes[0], stats["sentiment_distribution"]["per_split"], SENTIMENT_LABELS, "Phân bố cảm xúc")
    _bar(axes[1], stats["topic_distribution"]["per_split"], TOPIC_LABELS, "Phân bố chủ đề")
    fig.tight_layout()
    paths.append(out_dir / "eda_label_distribution.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    all_df = pd.concat(data.values(), ignore_index=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    words = all_df["text"].str.split().str.len()
    ax.hist(words.clip(upper=60), bins=40)
    ax.axvline(words.median(), color="r", ls="--", label=f"trung vị = {words.median():.0f}")
    ax.set(title="Độ dài câu (số từ, cắt ở 60)", xlabel="số từ", ylabel="số câu")
    ax.legend()
    fig.tight_layout()
    paths.append(out_dir / "eda_length.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)

    cross = pd.crosstab(all_df["topic"], all_df["sentiment"]).reindex(
        index=range(len(TOPIC_LABELS)), columns=range(len(SENTIMENT_LABELS)), fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(cross.values, cmap="Blues")
    ax.set_xticks(range(len(SENTIMENT_LABELS)), SENTIMENT_LABELS)
    ax.set_yticks(range(len(TOPIC_LABELS)), TOPIC_LABELS)
    for i in range(cross.shape[0]):
        for j in range(cross.shape[1]):
            ax.text(j, i, int(cross.values[i, j]), ha="center", va="center")
    ax.set_title("Chủ đề × cảm xúc (toàn bộ dữ liệu)")
    fig.colorbar(im)
    fig.tight_layout()
    paths.append(out_dir / "eda_topic_sentiment.png")
    fig.savefig(paths[-1], dpi=150)
    plt.close(fig)
    return paths


def examples(df: pd.DataFrame, n: int = 3, seed: int = 42) -> dict[str, list[str]]:
    """Lấy n câu ví dụ cho mỗi nhãn cảm xúc."""
    out: dict[str, list[str]] = {}
    for i, label in enumerate(SENTIMENT_LABELS):
        sub = df[df["sentiment"] == i]
        out[label] = sub["text"].sample(min(n, len(sub)), random_state=seed).tolist()
    return out


def run_eda(figures_dir: Path = FIGURES_DIR, results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    """Chạy toàn bộ EDA: in tóm tắt, lưu hình và `eda_stats.json`."""
    data = load_vsfc()
    stats = compute_stats(data)
    stats["examples"] = examples(data["train"])
    figs = plot_all(data, stats, figures_dir)
    write_json(stats, results_dir / "eda_stats.json")
    print("Số câu:", stats["n_sentences"], "| tổng:", stats["n_total"])
    for col in ("sentiment", "topic"):
        d = stats[f"{col}_distribution"]
        print(f"{col}: {d['total']} | mất cân bằng (max/min) = {d['imbalance_ratio']:.1f}")
    print("Độ dài (từ):", {k: round(v, 1) for k, v in stats["length_words"].items()})
    print("Test trùng nguyên văn với train:", stats["test_texts_in_train"])
    print("Hình:", [str(p) for p in figs])
    return stats


if __name__ == "__main__":
    run_eda()
