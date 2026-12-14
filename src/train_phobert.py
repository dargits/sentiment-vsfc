"""Fine-tune, tinh chỉnh và đánh giá PhoBERT (`vinai/phobert-base`) cho UIT-VSFC.

Nguyên tắc:
- Tiền xử lý chỉ gọi `src/preprocess.py` (tách từ pyvi).
- `max_len=256`, padding động theo batch, fp16 tự bật khi có GPU CUDA.
- Chọn cấu hình và epoch tốt nhất theo `val_macro_f1`; chỉ lưu checkpoint tốt nhất.
- Đánh giá test đúng MỘT lần cho cấu hình tốt nhất (mỗi seed khi chạy nhiều seed).

Ví dụ:
    # Kiểm thử nhanh trên CPU (16 mẫu, 1 epoch):
    python -m src.train_phobert --task sentiment --max-samples 16 --epochs 1 --batch-size 4

    # Chạy thật trên Colab GPU T4 (quét cấu hình với seed 42, rồi chạy 3 seed cho cấu hình tốt nhất):
    python -m src.train_phobert --task sentiment --sweep --seed 42 --seeds 42 123 2024
"""
from __future__ import annotations

import argparse
import contextlib
import gc
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import get_linear_schedule_with_warmup  # noqa: E402

from src.config import (  # noqa: E402
    DEFAULT_SEED,
    FIGURES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    TASK_LABELS,
)
from src.data_loader import load_vsfc  # noqa: E402
from src.evaluate import aggregate_seeds, compute_metrics, save_evaluation  # noqa: E402
from src.models_bilstm import compute_class_weights  # noqa: E402
from src.models_phobert import (  # noqa: E402
    PHOBERT_MAX_LEN,
    PHOBERT_MODEL_NAME,
    PhoBERTDataset,
    build_phobert_model,
    dir_size_mb,
    load_phobert_tokenizer,
    make_phobert_collator,
    save_phobert,
)
from src.preprocess import DEFAULT_CONFIG, clean_texts  # noqa: E402
from src.utils import Timer, set_seed, write_json, write_log  # noqa: E402

# 4 cấu hình mặc định: >= 3 tổ hợp siêu tham số + đối chứng class_weight
DEFAULT_SWEEP_CONFIGS: list[dict[str, Any]] = [
    {"name": "lr2e-5_ep4_bs32_none",     "lr": 2e-5, "epochs": 4, "batch_size": 32, "class_weight": None},
    {"name": "lr2e-5_ep4_bs32_balanced", "lr": 2e-5, "epochs": 4, "batch_size": 32, "class_weight": "balanced"},
    {"name": "lr3e-5_ep4_bs32_balanced", "lr": 3e-5, "epochs": 4, "batch_size": 32, "class_weight": "balanced"},
    {"name": "lr2e-5_ep5_bs16_balanced", "lr": 2e-5, "epochs": 5, "batch_size": 16, "class_weight": "balanced"},
]


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _amp_ctx(use_fp16: bool):
    return torch.amp.autocast("cuda") if use_fp16 else contextlib.nullcontext()


def _pad_id(tokenizer: Any) -> int:
    return int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0


@torch.no_grad()
def _predict_loader(
    model: Any, loader: DataLoader, device: torch.device, use_fp16: bool
) -> list[int]:
    model.eval()
    preds: list[int] = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with _amp_ctx(use_fp16):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
    return preds


def _plot_learning_curve(history: list[dict[str, Any]], out_path: Path, title: str) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(6.4, 4.0))
    ax1.plot(epochs, [h["train_loss"] for h in history], "o-", color="tab:blue")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train loss", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(epochs, [h["val_macro_f1"] for h in history], "s--", color="tab:orange")
    ax2.set_ylabel("Val macro-F1", color="tab:orange")
    ax1.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _measure_inference(
    model: Any,
    tokenizer: Any,
    raw_texts: list[str],
    max_len: int,
    batch_size: int,
    device: torch.device,
    use_fp16: bool,
) -> dict[str, float]:
    """Đo thời gian suy luận (bao gồm tiền xử lý) trên 1 câu và tập test."""
    model.eval()
    sample = raw_texts[: min(20, len(raw_texts))]
    with Timer() as t_one:
        for text in sample:
            cleaned = clean_texts([text], DEFAULT_CONFIG)[0]
            enc = tokenizer(
                cleaned, truncation=True, max_length=max_len, return_tensors="pt"
            )
            with torch.no_grad(), _amp_ctx(use_fp16):
                model(
                    input_ids=enc["input_ids"].to(device),
                    attention_mask=enc["attention_mask"].to(device),
                )
    avg_one_ms = (t_one.elapsed / max(len(sample), 1)) * 1000.0

    collator = make_phobert_collator(_pad_id(tokenizer))
    with Timer() as t_all:
        cleaned_all = clean_texts(raw_texts, DEFAULT_CONFIG)
        ds = PhoBERTDataset(cleaned_all, None, tokenizer, max_len=max_len)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
        _predict_loader(model, loader, device, use_fp16)

    return {
        "infer_1_sentence_ms": round(avg_one_ms, 3),
        "infer_test_total_s": round(t_all.elapsed, 4),
        "infer_test_n": len(raw_texts),
        "infer_1000_est_s": round(t_all.elapsed * (1000.0 / max(len(raw_texts), 1)), 4),
        "device": str(device),
    }


def train_single_phobert(
    *,
    cfg: dict[str, Any],
    train_ds: PhoBERTDataset,
    val_ds: PhoBERTDataset,
    y_train: list[int],
    y_val: list[int],
    labels: list[str],
    tokenizer: Any,
    model_name: str,
    seed: int,
    warmup_ratio: float,
    weight_decay: float,
    device: torch.device,
    use_fp16: bool,
    save_best_dir: Path | None = None,
) -> tuple[Any, dict[str, Any], list[dict[str, Any]], float]:
    """Fine-tune 1 cấu hình PhoBERT, chọn epoch tốt nhất theo val_macro_f1."""
    set_seed(seed)
    collator = make_phobert_collator(_pad_id(tokenizer))
    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collator
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collator
    )

    model = build_phobert_model(len(labels), model_name=model_name).to(device)
    weight = (
        compute_class_weights(y_train, len(labels), device)
        if cfg["class_weight"] == "balanced"
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=weight_decay
    )
    total_steps = max(len(train_loader) * cfg["epochs"], 1)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda") if use_fp16 else None

    best_f1 = -1.0
    best_state_cpu: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []

    with Timer() as t_train:
        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            total_loss = 0.0
            n_batches = 0
            for batch in train_loader:
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                batch_y = batch["labels"].to(device)
                with _amp_ctx(use_fp16):
                    logits = model(
                        input_ids=input_ids, attention_mask=attention_mask
                    ).logits
                    loss = criterion(logits, batch_y)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                total_loss += float(loss.item())
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            val_preds = _predict_loader(model, val_loader, device, use_fp16)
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
                best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_metrics = val_m

    if best_state_cpu is not None:
        model.load_state_dict(best_state_cpu)
    if save_best_dir is not None:
        save_phobert(model, tokenizer, save_best_dir)
    return model, best_val_metrics, history, t_train.elapsed


def run_phobert_experiment(
    *,
    task: str,
    seed: int = DEFAULT_SEED,
    seeds: list[int] | None = None,
    out_dir: Path | None = None,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    model_name: str = PHOBERT_MODEL_NAME,
    configs: list[dict[str, Any]] | None = None,
    max_len: int = PHOBERT_MAX_LEN,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    device_arg: str = "auto",
    no_fp16: bool = False,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Quét cấu hình trên validation (nếu nhiều cấu hình) và đánh giá test theo seed."""
    if task not in TASK_LABELS:
        raise ValueError(f"task phải thuộc {list(TASK_LABELS)}, nhận {task!r}")
    labels = TASK_LABELS[task]
    device = _resolve_device(device_arg)
    use_fp16 = (device.type == "cuda") and (not no_fp16)
    out_dir = out_dir or (MODELS_DIR / "phobert" / task)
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

    # Tiền xử lý MỘT nơi (src/preprocess.py)
    train_clean = clean_texts(train_raw, DEFAULT_CONFIG)
    val_clean = clean_texts(val_raw, DEFAULT_CONFIG)
    test_clean = clean_texts(test_raw, DEFAULT_CONFIG)

    tokenizer = load_phobert_tokenizer(model_name)
    train_ds = PhoBERTDataset(train_clean, y_train, tokenizer, max_len=max_len)
    val_ds = PhoBERTDataset(val_clean, y_val, tokenizer, max_len=max_len)
    test_ds = PhoBERTDataset(test_clean, y_test, tokenizer, max_len=max_len)

    # 1. Quét cấu hình trên VALIDATION với `seed`
    sweep_rows: list[dict[str, Any]] = []
    best_cfg = configs[0]
    best_score = -1.0
    best_sweep_dir = out_dir / "_tmp_best_sweep"
    cached_sweep_meta: tuple[dict[str, Any], list[dict[str, Any]], float] | None = None

    for cfg in configs:
        model, val_m, hist, train_s = train_single_phobert(
            cfg=cfg,
            train_ds=train_ds,
            val_ds=val_ds,
            y_train=y_train,
            y_val=y_val,
            labels=labels,
            tokenizer=tokenizer,
            model_name=model_name,
            seed=seed,
            warmup_ratio=warmup_ratio,
            weight_decay=weight_decay,
            device=device,
            use_fp16=use_fp16,
        )
        row: dict[str, Any] = {
            "config": cfg["name"],
            "lr": cfg["lr"],
            "epochs": cfg["epochs"],
            "batch_size": cfg["batch_size"],
            "class_weight": cfg["class_weight"] or "none",
            "val_accuracy": round(val_m["accuracy"], 4),
            "val_macro_f1": round(val_m["macro_f1"], 4),
            "train_time_s": round(train_s, 2),
        }
        for lbl in labels:
            row[f"f1_{lbl}"] = round(val_m["per_class"][lbl]["f1"], 4)
        sweep_rows.append(row)
        print(f"[PhoBERT val] {cfg['name']}: acc={row['val_accuracy']:.4f}, macro-F1={row['val_macro_f1']:.4f} ({train_s:.1f}s)")

        if val_m["macro_f1"] > best_score:
            best_score = val_m["macro_f1"]
            best_cfg = cfg
            save_phobert(model, tokenizer, best_sweep_dir)
            cached_sweep_meta = (val_m, hist, train_s)

        del model
        _free_memory()

    if len(configs) > 1:
        pd.DataFrame(sweep_rows).to_csv(
            results_dir / f"phobert_{task}_val_sweep.csv", index=False, encoding="utf-8"
        )
        write_json(
            {"task": task, "seed": seed, "selected": best_cfg, "sweep": sweep_rows},
            results_dir / f"phobert_{task}_val_sweep.json",
        )

    # 2. Đánh giá TEST cho cấu hình tốt nhất trên danh sách seed
    run_seeds = seeds if seeds else [seed]
    collator = make_phobert_collator(_pad_id(tokenizer))
    test_loader = DataLoader(
        test_ds, batch_size=best_cfg["batch_size"], shuffle=False, collate_fn=collator
    )

    seed_test_metrics: list[dict[str, Any]] = []
    seed_summaries: list[dict[str, Any]] = []
    best_overall_val = -1.0

    for s in run_seeds:
        seed_dir = out_dir / f"seed_{s}"
        if s == seed and cached_sweep_meta is not None and best_sweep_dir.exists():
            from src.models_phobert import load_phobert

            model, _ = load_phobert(best_sweep_dir, device=device)
            val_m, hist, train_s = cached_sweep_meta
        else:
            model, val_m, hist, train_s = train_single_phobert(
                cfg=best_cfg,
                train_ds=train_ds,
                val_ds=val_ds,
                y_train=y_train,
                y_val=y_val,
                labels=labels,
                tokenizer=tokenizer,
                model_name=model_name,
                seed=s,
                warmup_ratio=warmup_ratio,
                weight_decay=weight_decay,
                device=device,
                use_fp16=use_fp16,
            )

        y_test_pred = _predict_loader(model, test_loader, device, use_fp16)
        test_m = compute_metrics(y_test, y_test_pred, labels)
        seed_test_metrics.append(test_m)

        # Chỉ lưu checkpoint đầy đủ cho seed tốt nhất trên validation (tiết kiệm dung lượng Drive)
        is_best_seed = val_m["macro_f1"] > best_overall_val
        if is_best_seed:
            best_overall_val = val_m["macro_f1"]
            best_ckpt_dir = save_phobert(model, tokenizer, out_dir / "best_model")
            size_mb = dir_size_mb(best_ckpt_dir)
        else:
            size_mb = dir_size_mb(out_dir / "best_model") if (out_dir / "best_model").exists() else 0.0

        infer_stats = _measure_inference(
            model, tokenizer, test_raw, max_len, best_cfg["batch_size"], device, use_fp16
        )
        _plot_learning_curve(
            hist,
            figures_dir / f"curve_phobert_{task}_seed{s}.png",
            title=f"PhoBERT ({task}, seed={s})",
        )
        save_evaluation(
            test_m,
            prefix=f"phobert_{task}_seed{s}_test",
            out_dir=results_dir,
            figures_dir=figures_dir if is_best_seed else None,
            title=f"Ma trận nhầm lẫn — PhoBERT ({task}, seed={s}, test)",
        )
        write_log(
            seed_dir,
            seed=s,
            hparams={
                "model": model_name,
                "task": task,
                **best_cfg,
                "max_len": max_len,
                "warmup_ratio": warmup_ratio,
                "weight_decay": weight_decay,
                "fp16": use_fp16,
                "max_samples": max_samples,
                "device": str(device),
                "preprocess": DEFAULT_CONFIG.to_dict(),
            },
            metrics={"validation": val_m, "test": test_m, "history": hist},
            train_time_s=round(train_s, 3),
            extra={
                "best_model_dir": str((out_dir / "best_model").name) if is_best_seed else None,
                "model_size_mb": size_mb,
                "inference": infer_stats,
            },
        )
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
        del model
        _free_memory()

    # Dọn thư mục tạm của bước sweep
    if best_sweep_dir.exists():
        import shutil
        shutil.rmtree(best_sweep_dir, ignore_errors=True)

    agg = aggregate_seeds(seed_test_metrics)
    summary = {
        "model": model_name,
        "task": task,
        "selected_config": best_cfg,
        "device": str(device),
        "fp16": use_fp16,
        "max_samples": max_samples,
        "seeds": run_seeds,
        "per_seed": seed_summaries,
        "aggregated_test": agg,
    }
    write_json(summary, results_dir / f"phobert_{task}_summary.json")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(TASK_LABELS), default="sentiment")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--model-name", type=str, default=PHOBERT_MODEL_NAME)
    parser.add_argument("--sweep", action="store_true", help="quét 4 cấu hình trên validation")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=PHOBERT_MAX_LEN)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None, help="giới hạn số mẫu mỗi split để kiểm thử CPU")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.sweep:
        configs = DEFAULT_SWEEP_CONFIGS
    else:
        cw = None if args.class_weight == "none" else args.class_weight
        name = f"lr{args.lr}_ep{args.epochs}_bs{args.batch_size}_{args.class_weight}"
        configs = [
            {
                "name": name,
                "lr": args.lr,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "class_weight": cw,
            }
        ]

    summary = run_phobert_experiment(
        task=args.task,
        seed=args.seed,
        seeds=args.seeds,
        out_dir=args.out,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        model_name=args.model_name,
        configs=configs,
        max_len=args.max_len,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        device_arg=args.device,
        no_fp16=args.no_fp16,
        max_samples=args.max_samples,
    )
    agg = summary["aggregated_test"]["metrics"]
    print(f"\n=== KẾT QUẢ PhoBERT ({args.task}) ===")
    print("Cấu hình chọn:", summary["selected_config"]["name"], "| Seeds:", summary["seeds"])
    print(f"Test Accuracy: {agg['accuracy']['formatted']} | Test Macro-F1: {agg['macro_f1']['formatted']}")


if __name__ == "__main__":
    main()
