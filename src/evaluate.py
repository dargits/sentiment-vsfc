"""Đánh giá mô hình phân loại dùng chung cho SVM, BiLSTM và PhoBERT.

Cung cấp:
- Accuracy, Precision/Recall/F1 từng lớp, macro-F1, weighted-F1, ma trận nhầm lẫn.
- Đường cơ sở tối thiểu (dự đoán lớp đa số theo tập train).
- Lưu kết quả JSON/CSV vào `results/` và hình ma trận nhầm lẫn vào `docs/figures/`.
- Gộp kết quả nhiều seed (mean ± std) cho các mô hình học sâu ở Giai đoạn 3–4.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import FIGURES_DIR, RESULTS_DIR, TASK_LABELS  # noqa: E402
from src.utils import write_json  # noqa: E402


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: list[str],
) -> dict[str, Any]:
    """Tính đầy đủ chỉ số đánh giá cho bài toán phân loại nhiều lớp."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    if len(y_true_arr) == 0:
        raise ValueError("Danh sách nhãn rỗng, không thể tính chỉ số.")
    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(
            f"Độ dài y_true ({len(y_true_arr)}) khác y_pred ({len(y_pred_arr)})."
        )

    label_ids = list(range(len(labels)))
    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=label_ids, average=None, zero_division=0
    )
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=label_ids, average="macro", zero_division=0
    )
    _, _, f1_wt, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=label_ids, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=label_ids)

    per_class: dict[str, dict[str, float | int]] = {}
    for i, name in enumerate(labels):
        per_class[name] = {
            "precision": float(p_cls[i]),
            "recall": float(r_cls[i]),
            "f1": float(f1_cls[i]),
            "support": int(sup_cls[i]),
        }

    return {
        "n_samples": int(len(y_true_arr)),
        "accuracy": acc,
        "macro_precision": float(p_mac),
        "macro_recall": float(r_mac),
        "macro_f1": float(f1_mac),
        "weighted_f1": float(f1_wt),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": list(labels),
    }


def evaluate_majority_baseline(
    y_train: Sequence[int],
    y_eval: Sequence[int],
    labels: list[str],
) -> dict[str, Any]:
    """Đường cơ sở tối thiểu: luôn dự đoán lớp xuất hiện nhiều nhất trên train."""
    if len(y_train) == 0:
        raise ValueError("y_train rỗng.")
    majority_id, _ = Counter(int(y) for y in y_train).most_common(1)[0]
    y_pred = [majority_id] * len(y_eval)
    metrics = compute_metrics(y_eval, y_pred, labels)
    metrics["majority_class_id"] = majority_id
    metrics["majority_class_name"] = labels[majority_id]
    return metrics


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    labels: list[str],
    out_path: str | Path,
    title: str = "Ma trận nhầm lẫn",
) -> Path:
    """Vẽ và lưu hình ma trận nhầm lẫn (số lượng + tỷ lệ theo hàng)."""
    cm_arr = np.asarray(cm, dtype=int)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(
        cm_arr, row_sums, out=np.zeros_like(cm_arr, dtype=float), where=row_sums > 0
    )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(title)

    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            val = cm_arr[i, j]
            pct = cm_norm[i, j] * 100.0
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(
                j, i, f"{val}\n({pct:.1f}%)",
                ha="center", va="center", color=color, fontsize=9,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Tỷ lệ theo lớp thật")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_evaluation(
    metrics: dict[str, Any],
    prefix: str,
    out_dir: str | Path = RESULTS_DIR,
    figures_dir: str | Path | None = FIGURES_DIR,
    title: str | None = None,
) -> dict[str, Path]:
    """Lưu chỉ số ra JSON, bảng từng lớp ra CSV và (tùy chọn) hình ma trận nhầm lẫn."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    json_path = write_json(metrics, out_dir / f"{prefix}_metrics.json")
    saved["metrics_json"] = json_path

    rows = [
        {"label": label, **vals}
        for label, vals in metrics["per_class"].items()
    ]
    csv_path = out_dir / f"{prefix}_per_class.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8")
    saved["per_class_csv"] = csv_path

    if figures_dir is not None and "confusion_matrix" in metrics:
        fig_path = Path(figures_dir) / f"cm_{prefix}.png"
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            metrics["labels"],
            fig_path,
            title=title or f"Ma trận nhầm lẫn — {prefix}",
        )
        saved["confusion_matrix_png"] = fig_path

    return saved


def aggregate_seeds(seed_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Gộp kết quả nhiều seed thành mean, std và chuỗi 'mean ± std'.

    Dùng cho BiLSTM và PhoBERT (chạy >= 2 seed theo docs/SPEC.md).
    """
    if not seed_metrics:
        raise ValueError("Danh sách kết quả seed rỗng.")

    def _stats(vals: list[float]) -> dict[str, float | str]:
        arr = np.asarray(vals, dtype=float)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        return {"mean": mean, "std": std, "formatted": f"{mean:.4f} ± {std:.4f}"}

    scalar_keys = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")
    summary: dict[str, Any] = {
        "n_seeds": len(seed_metrics),
        "metrics": {k: _stats([m[k] for m in seed_metrics]) for k in scalar_keys},
    }

    labels = seed_metrics[0]["labels"]
    per_class: dict[str, dict[str, Any]] = {}
    for label in labels:
        per_class[label] = {
            metric_name: _stats([m["per_class"][label][metric_name] for m in seed_metrics])
            for metric_name in ("precision", "recall", "f1")
        }
    summary["per_class"] = per_class
    return summary


def evaluate_predictions(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    task: str,
    prefix: str,
    out_dir: str | Path = RESULTS_DIR,
    figures_dir: str | Path | None = FIGURES_DIR,
    title: str | None = None,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Hàm tiện ích: tính chỉ số theo `task` rồi lưu ra đĩa."""
    if task not in TASK_LABELS:
        raise ValueError(f"task phải thuộc {list(TASK_LABELS)}, nhận {task!r}")
    metrics = compute_metrics(y_true, y_pred, TASK_LABELS[task])
    saved = save_evaluation(
        metrics, prefix=prefix, out_dir=out_dir, figures_dir=figures_dir, title=title
    )
    return metrics, saved
