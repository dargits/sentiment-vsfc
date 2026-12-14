"""Huấn luyện, tinh chỉnh và đánh giá BiLSTM cho UIT-VSFC (cảm xúc và chủ đề).

Nguyên tắc:
- Tiền xử lý chỉ gọi `src/preprocess.py`.
- Từ vựng xây CHỈ từ tập train (không rò rỉ validation/test).
- Chọn cấu hình và early stopping theo `val_macro_f1`.
- Đánh giá test đúng MỘT lần cho cấu hình tốt nhất (hoặc mỗi seed khi chạy nhiều seed).
- Hỗ trợ `--max-samples` để kiểm thử nhanh trên CPU, GPU tự động dùng khi có CUDA.

Ví dụ:
    # Kiểm thử nhanh trên CPU (40 mẫu, 1 epoch):
    python -m src.train_bilstm --task sentiment --max-samples 40 --epochs 1 --batch-size 8

    # Chạy thật trên Colab GPU (quét cấu hình với seed 42, rồi chạy 3 seed cho cấu hình tốt nhất):
    python -m src.train_bilstm --task sentiment --sweep --seed 42 --seeds 42 123 2024
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.config import (  # noqa: E402
    DEFAULT_SEED,
    FIGURES_DIR,
    MAX_LEN,
    MODELS_DIR,
    RESULTS_DIR,
    TASK_LABELS,
)
from src.data_loader import load_vsfc  # noqa: E402
from src.evaluate import aggregate_seeds, compute_metrics, save_evaluation  # noqa: E402
from src.models_bilstm import (  # noqa: E402
    BiLSTMClassifier,
    BiLSTMDataset,
    Vocab,
    collate_bilstm_batch,
    compute_class_weights,
    save_bilstm_checkpoint,
)
from src.preprocess import DEFAULT_CONFIG, clean_texts  # noqa: E402
from src.utils import Timer, set_seed, write_json, write_log  # noqa: E402

# 4 cấu hình mặc định: >= 3 tổ hợp siêu tham số + đối chứng class_weight (none vs balanced)
DEFAULT_SWEEP_CONFIGS: list[dict[str, Any]] = [
    {"name": "h128_d0.3_lr1e-3_none",     "embed_dim": 128, "hidden_dim": 128, "num_layers": 2, "dropout": 0.3, "lr": 1e-3, "class_weight": None},
    {"name": "h128_d0.3_lr1e-3_balanced", "embed_dim": 128, "hidden_dim": 128, "num_layers": 2, "dropout": 0.3, "lr": 1e-3, "class_weight": "balanced"},
    {"name": "h256_d0.5_lr1e-3_balanced", "embed_dim": 128, "hidden_dim": 256, "num_layers": 2, "dropout": 0.5, "lr": 1e-3, "class_weight": "balanced"},
    {"name": "h128_d0.4_lr5e-4_balanced", "embed_dim": 128, "hidden_dim": 128, "num_layers": 2, "dropout": 0.4, "lr": 5e-4, "class_weight": "balanced"},
]


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


@torch.no_grad()
def _predict_loader(
    model: BiLSTMClassifier, loader: DataLoader, device: torch.device
) -> list[int]:
    model.eval()
    preds: list[int] = []
    for input_ids, lengths, _ in loader:
        logits = model(input_ids.to(device), lengths.to(device))
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
    return preds


def _plot_learning_curve(history: list[dict[str, Any]], out_path: Path, title: str) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(6.4, 4.0))
    ax1.plot(epochs, [h["train_loss"] for h in history], "o-", color="tab:blue", label="Train loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train loss", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(epochs, [h["val_macro_f1"] for h in history], "s--", color="tab:orange", label="Val macro-F1")
    ax2.set_ylabel("Val macro-F1", color="tab:orange")
    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _measure_inference(
    model: BiLSTMClassifier,
    vocab: Vocab,
    raw_texts: list[str],
    max_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Đo thời gian suy luận (bao gồm tiền xử lý) trên 1 câu và toàn bộ tập test."""
    model.eval()
    sample = raw_texts[: min(30, len(raw_texts))]
    with Timer() as t_one:
        for text in sample:
            ids = vocab.encode(clean_texts([text], DEFAULT_CONFIG)[0], max_len)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            lengths = torch.tensor([len(ids)], dtype=torch.long, device=device)
            with torch.no_grad():
                model(inp, lengths)
    avg_one_ms = (t_one.elapsed / len(sample)) * 1000.0

    with Timer() as t_all:
        cleaned = clean_texts(raw_texts, DEFAULT_CONFIG)
        ds = BiLSTMDataset(cleaned, None, vocab, max_len=max_len)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_bilstm_batch)
        _predict_loader(model, loader, device)

    return {
        "infer_1_sentence_ms": round(avg_one_ms, 3),
        "infer_test_total_s": round(t_all.elapsed, 4),
        "infer_test_n": len(raw_texts),
        "infer_1000_est_s": round(t_all.elapsed * (1000.0 / max(len(raw_texts), 1)), 4),
        "device": str(device),
    }


def train_single_bilstm(
    *,
    cfg: dict[str, Any],
    train_clean: list[str],
    y_train: list[int],
    val_clean: list[str],
    y_val: list[int],
    labels: list[str],
    vocab: Vocab,
    seed: int,
    epochs: int,
    batch_size: int,
    max_len: int,
    patience: int,
    device: torch.device,
) -> tuple[BiLSTMClassifier, dict[str, Any], list[dict[str, Any]], float]:
    """Huấn luyện 1 cấu hình BiLSTM với early stopping theo val_macro_f1."""
    set_seed(seed)
    num_classes = len(labels)
    train_ds = BiLSTMDataset(train_clean, y_train, vocab, max_len=max_len)
    val_ds = BiLSTMDataset(val_clean, y_val, vocab, max_len=max_len)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_bilstm_batch
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_bilstm_batch
    )

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        num_classes=num_classes,
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    ).to(device)

    weight = (
        compute_class_weights(y_train, num_classes, device)
        if cfg["class_weight"] == "balanced"
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)

    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_val_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    no_improve = 0

    with Timer() as t_train:
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            n_batches = 0
            for input_ids, lengths, batch_y in train_loader:
                optimizer.zero_grad()
                logits = model(input_ids.to(device), lengths.to(device))
                loss = criterion(logits, batch_y.to(device))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item())
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            val_preds = _predict_loader(model, val_loader, device)
            val_m = compute_metrics(y_val, val_preds, labels)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(avg_loss, 4),
                    "val_accuracy": round(val_m["accuracy"], 4),
                    "val_macro_f1": round(val_m["macro_f1"], 4),
                }
            )
            if val_m["macro_f1"] > best_f1:
                best_f1 = val_m["macro_f1"]
                best_state = copy.deepcopy(model.state_dict())
                best_val_metrics = val_m
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    model.load_state_dict(best_state)
    return model, best_val_metrics, history, t_train.elapsed


def run_bilstm_experiment(
    *,
    task: str,
    seed: int = DEFAULT_SEED,
    seeds: list[int] | None = None,
    out_dir: Path | None = None,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    configs: list[dict[str, Any]] | None = None,
    epochs: int = 15,
    batch_size: int = 64,
    max_len: int = MAX_LEN,
    min_freq: int = 2,
    patience: int = 4,
    device_arg: str = "auto",
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Chạy tinh chỉnh trên validation (nếu nhiều cấu hình) và đánh giá test theo seed."""
    if task not in TASK_LABELS:
        raise ValueError(f"task phải thuộc {list(TASK_LABELS)}, nhận {task!r}")
    labels = TASK_LABELS[task]
    device = _resolve_device(device_arg)
    out_dir = out_dir or (MODELS_DIR / "bilstm" / task)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    configs = configs or DEFAULT_SWEEP_CONFIGS

    data = load_vsfc()
    if max_samples is not None:
        data = {k: df.iloc[:max_samples].reset_index(drop=True) for k, df in data.items()}

    train_raw = data["train"]["text"].tolist()
    val_raw = data["validation"]["text"].tolist()
    test_raw = data["test"]["text"].tolist()
    y_train = data["train"][task].tolist()
    y_val = data["validation"][task].tolist()
    y_test = data["test"][task].tolist()

    # Tiền xử lý MỘT nơi (src/preprocess.py); từ vựng xây CHỈ từ tập train
    train_clean = clean_texts(train_raw, DEFAULT_CONFIG)
    val_clean = clean_texts(val_raw, DEFAULT_CONFIG)
    test_clean = clean_texts(test_raw, DEFAULT_CONFIG)
    vocab = Vocab.build(train_clean, min_freq=min_freq)

    # 1. Quét cấu hình trên VALIDATION với `seed` (tuyệt đối không dùng test)
    sweep_rows: list[dict[str, Any]] = []
    best_cfg = configs[0]
    best_score = -1.0
    cached_best: tuple[BiLSTMClassifier, dict[str, Any], list[dict[str, Any]], float] | None = None

    for cfg in configs:
        model, val_m, hist, train_s = train_single_bilstm(
            cfg=cfg,
            train_clean=train_clean,
            y_train=y_train,
            val_clean=val_clean,
            y_val=y_val,
            labels=labels,
            vocab=vocab,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            max_len=max_len,
            patience=patience,
            device=device,
        )
        row: dict[str, Any] = {
            "config": cfg["name"],
            "hidden_dim": cfg["hidden_dim"],
            "dropout": cfg["dropout"],
            "lr": cfg["lr"],
            "class_weight": cfg["class_weight"] or "none",
            "epochs_ran": len(hist),
            "val_accuracy": round(val_m["accuracy"], 4),
            "val_macro_f1": round(val_m["macro_f1"], 4),
            "train_time_s": round(train_s, 2),
        }
        for lbl in labels:
            row[f"f1_{lbl}"] = round(val_m["per_class"][lbl]["f1"], 4)
        sweep_rows.append(row)
        print(f"[BiLSTM val] {cfg['name']}: acc={row['val_accuracy']:.4f}, macro-F1={row['val_macro_f1']:.4f} ({train_s:.1f}s)")

        if val_m["macro_f1"] > best_score:
            best_score = val_m["macro_f1"]
            best_cfg = cfg
            cached_best = (model, val_m, hist, train_s)

    if len(configs) > 1:
        pd.DataFrame(sweep_rows).to_csv(
            results_dir / f"bilstm_{task}_val_sweep.csv", index=False, encoding="utf-8"
        )
        write_json(
            {"task": task, "seed": seed, "selected": best_cfg, "sweep": sweep_rows},
            results_dir / f"bilstm_{task}_val_sweep.json",
        )

    # 2. Đánh giá TEST cho cấu hình tốt nhất (1 seed hoặc nhiều seed)
    run_seeds = seeds if seeds else [seed]
    test_ds = BiLSTMDataset(test_clean, y_test, vocab, max_len=max_len)
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_bilstm_batch
    )

    seed_test_metrics: list[dict[str, Any]] = []
    seed_summaries: list[dict[str, Any]] = []
    best_overall_val = -1.0

    for s in run_seeds:
        if s == seed and cached_best is not None:
            model, val_m, hist, train_s = cached_best
        else:
            model, val_m, hist, train_s = train_single_bilstm(
                cfg=best_cfg,
                train_clean=train_clean,
                y_train=y_train,
                val_clean=val_clean,
                y_val=y_val,
                labels=labels,
                vocab=vocab,
                seed=s,
                epochs=epochs,
                batch_size=batch_size,
                max_len=max_len,
                patience=patience,
                device=device,
            )

        y_test_pred = _predict_loader(model, test_loader, device)
        test_m = compute_metrics(y_test, y_test_pred, labels)
        seed_test_metrics.append(test_m)

        seed_dir = out_dir / f"seed_{s}"
        model_cfg = {
            "task": task,
            "num_classes": len(labels),
            "embed_dim": best_cfg["embed_dim"],
            "hidden_dim": best_cfg["hidden_dim"],
            "num_layers": best_cfg["num_layers"],
            "dropout": best_cfg["dropout"],
            "max_len": max_len,
        }
        ckpt_path = save_bilstm_checkpoint(seed_dir / "model.pt", model, vocab, model_cfg)
        size_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 4)
        infer_stats = _measure_inference(model, vocab, test_raw, max_len, batch_size, device)

        _plot_learning_curve(
            hist,
            figures_dir / f"curve_bilstm_{task}_seed{s}.png",
            title=f"BiLSTM ({task}, seed={s})",
        )
        save_evaluation(
            test_m,
            prefix=f"bilstm_{task}_seed{s}_test",
            out_dir=results_dir,
            figures_dir=figures_dir if val_m["macro_f1"] > best_overall_val else None,
            title=f"Ma trận nhầm lẫn — BiLSTM ({task}, seed={s}, test)",
        )
        write_log(
            seed_dir,
            seed=s,
            hparams={
                "model": "BiLSTM",
                "task": task,
                **best_cfg,
                "epochs": epochs,
                "batch_size": batch_size,
                "max_len": max_len,
                "min_freq": min_freq,
                "vocab_size": len(vocab),
                "max_samples": max_samples,
                "device": str(device),
                "preprocess": DEFAULT_CONFIG.to_dict(),
            },
            metrics={"validation": val_m, "test": test_m, "history": hist},
            train_time_s=round(train_s, 3),
            extra={
                "model_file": ckpt_path.name,
                "model_size_mb": size_mb,
                "inference": infer_stats,
            },
        )
        if val_m["macro_f1"] > best_overall_val:
            best_overall_val = val_m["macro_f1"]
            save_bilstm_checkpoint(out_dir / "best_model.pt", model, vocab, model_cfg)

        seed_summaries.append(
            {
                "seed": s,
                "val_accuracy": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
                "test_accuracy": test_m["accuracy"],
                "test_macro_f1": test_m["macro_f1"],
                "train_time_s": round(train_s, 3),
                "model_size_mb": size_mb,
                "inference": infer_stats,
            }
        )

    agg = aggregate_seeds(seed_test_metrics)
    summary = {
        "model": "BiLSTM",
        "task": task,
        "selected_config": best_cfg,
        "device": str(device),
        "max_samples": max_samples,
        "seeds": run_seeds,
        "per_seed": seed_summaries,
        "aggregated_test": agg,
    }
    write_json(summary, results_dir / f"bilstm_{task}_summary.json")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(TASK_LABELS), default="sentiment")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="danh sách seed chạy cho cấu hình tốt nhất")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--sweep", action="store_true", help="quét 4 cấu hình trên validation")
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-samples", type=int, default=None, help="giới hạn số mẫu mỗi split để kiểm thử CPU")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.sweep:
        configs = DEFAULT_SWEEP_CONFIGS
    else:
        cw = None if args.class_weight == "none" else args.class_weight
        name = f"h{args.hidden_dim}_d{args.dropout}_lr{args.lr}_{args.class_weight}"
        configs = [
            {
                "name": name,
                "embed_dim": args.embed_dim,
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "dropout": args.dropout,
                "lr": args.lr,
                "class_weight": cw,
            }
        ]

    summary = run_bilstm_experiment(
        task=args.task,
        seed=args.seed,
        seeds=args.seeds,
        out_dir=args.out,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        configs=configs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_len=args.max_len,
        min_freq=args.min_freq,
        patience=args.patience,
        device_arg=args.device,
        max_samples=args.max_samples,
    )
    agg = summary["aggregated_test"]["metrics"]
    print(f"\n=== KẾT QUẢ BiLSTM ({args.task}) ===")
    print("Cấu hình chọn:", summary["selected_config"]["name"], "| Seeds:", summary["seeds"])
    print(f"Test Accuracy: {agg['accuracy']['formatted']} | Test Macro-F1: {agg['macro_f1']['formatted']}")


if __name__ == "__main__":
    main()
