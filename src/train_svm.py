"""Huấn luyện, tinh chỉnh trên validation và đánh giá SVM + TF-IDF cho UIT-VSFC.

Nguyên tắc:
- TF-IDF chỉ fit trên tập train.
- Chọn cấu hình theo macro-F1 trên VALIDATION.
- Đánh giá trên TEST đúng MỘT lần cho cấu hình đã chọn.
- Ghi `log.json` (seed, siêu tham số, chỉ số, thời gian, kích thước mô hình, phiên bản thư viện).

Ví dụ chạy:
    python -m src.train_svm --task sentiment --sweep --seed 42
    python -m src.train_svm --task topic --sweep --seed 42
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    DEFAULT_SEED,
    FIGURES_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    TASK_LABELS,
)
from src.data_loader import load_vsfc
from src.evaluate import (
    compute_metrics,
    evaluate_majority_baseline,
    save_evaluation,
)
from src.models_svm import build_svm_pipeline, fit_svm, predict_svm, save_svm
from src.preprocess import DEFAULT_CONFIG, clean_texts
from src.utils import Timer, set_seed, write_json, write_log

# Tập cấu hình tinh chỉnh mặc định: >= 3 cấu hình khác nhau + đối chứng class_weight
DEFAULT_SWEEP_CONFIGS: list[dict[str, Any]] = [
    {"name": "word_1_1_C1.0_balanced", "ngram_max": 1, "c": 1.0, "class_weight": "balanced", "use_char": False},
    {"name": "word_1_2_C1.0_none",     "ngram_max": 2, "c": 1.0, "class_weight": None,       "use_char": False},
    {"name": "word_1_2_C1.0_balanced", "ngram_max": 2, "c": 1.0, "class_weight": "balanced", "use_char": False},
    {"name": "word_1_2_C0.5_balanced", "ngram_max": 2, "c": 0.5, "class_weight": "balanced", "use_char": False},
    {"name": "word_1_3_C1.0_balanced", "ngram_max": 3, "c": 1.0, "class_weight": "balanced", "use_char": False},
    {"name": "word_char_C0.5_balanced", "ngram_max": 2, "c": 0.5, "class_weight": "balanced", "use_char": True},
    {"name": "word_char_C1.0_balanced", "ngram_max": 2, "c": 1.0, "class_weight": "balanced", "use_char": True},
]


def _measure_inference(pipeline: Any, raw_texts: list[str]) -> dict[str, float]:
    """Đo thời gian suy luận (bao gồm tiền xử lý) cho 1 câu và toàn bộ tập test."""
    sample = raw_texts[: min(50, len(raw_texts))]
    with Timer() as t_one:
        for text in sample:
            predict_svm(pipeline, [text], already_cleaned=False)
    avg_one_ms = (t_one.elapsed / len(sample)) * 1000.0

    with Timer() as t_all:
        predict_svm(pipeline, raw_texts, already_cleaned=False)

    return {
        "infer_1_sentence_ms": round(avg_one_ms, 3),
        "infer_test_total_s": round(t_all.elapsed, 4),
        "infer_test_n": len(raw_texts),
        "infer_1000_est_s": round(t_all.elapsed * (1000.0 / len(raw_texts)), 4),
    }


def _train_one_config(
    cfg: dict[str, Any],
    train_clean: list[str],
    y_train: list[int],
    val_clean: list[str],
    y_val: list[int],
    labels: list[str],
    seed: int,
    min_df: int = 2,
) -> tuple[Any, dict[str, Any], float]:
    """Huấn luyện một cấu hình trên train và đánh giá trên validation."""
    set_seed(seed)
    pipeline = build_svm_pipeline(
        c=cfg["c"],
        ngram_range=(1, cfg["ngram_max"]),
        min_df=min_df,
        sublinear_tf=True,
        class_weight=cfg["class_weight"],
        use_char_ngram=cfg["use_char"],
        seed=seed,
    )
    with Timer() as t_train:
        fit_svm(pipeline, train_clean, y_train, already_cleaned=True)
    y_val_pred = predict_svm(pipeline, val_clean, already_cleaned=True)
    val_metrics = compute_metrics(y_val, y_val_pred, labels)
    return pipeline, val_metrics, t_train.elapsed


def run_svm_experiment(
    *,
    task: str,
    seed: int = DEFAULT_SEED,
    out_dir: Path | None = None,
    results_dir: Path = RESULTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    configs: list[dict[str, Any]] | None = None,
    min_df: int = 2,
) -> dict[str, Any]:
    """Chạy toàn bộ quy trình SVM: baseline đa số, tinh chỉnh val, đánh giá test 1 lần."""
    if task not in TASK_LABELS:
        raise ValueError(f"task phải thuộc {list(TASK_LABELS)}, nhận {task!r}")
    labels = TASK_LABELS[task]
    out_dir = out_dir or (MODELS_DIR / "svm" / task)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    configs = configs or DEFAULT_SWEEP_CONFIGS

    set_seed(seed)
    data = load_vsfc()
    train_raw = data["train"]["text"].tolist()
    val_raw = data["validation"]["text"].tolist()
    test_raw = data["test"]["text"].tolist()
    y_train = data["train"][task].tolist()
    y_val = data["validation"][task].tolist()
    y_test = data["test"][task].tolist()

    # Tiền xử lý MỘT nơi (src/preprocess.py), chạy một lần cho mỗi split
    train_clean = clean_texts(train_raw, DEFAULT_CONFIG)
    val_clean = clean_texts(val_raw, DEFAULT_CONFIG)
    test_clean = clean_texts(test_raw, DEFAULT_CONFIG)

    # 1. Đường cơ sở tối thiểu (dự đoán lớp đa số theo train)
    maj_val = evaluate_majority_baseline(y_train, y_val, labels)
    maj_test = evaluate_majority_baseline(y_train, y_test, labels)
    write_json(
        {"task": task, "validation": maj_val, "test": maj_test},
        results_dir / f"baseline_majority_{task}_metrics.json",
    )

    # 2. Tinh chỉnh trên VALIDATION (không đụng tới test)
    sweep_rows: list[dict[str, Any]] = []
    best_pipeline = None
    best_cfg: dict[str, Any] = {}
    best_val_metrics: dict[str, Any] = {}
    best_train_time: float = 0.0
    best_score: float = -1.0

    for cfg in configs:
        pipeline, val_m, train_s = _train_one_config(
            cfg, train_clean, y_train, val_clean, y_val, labels, seed=seed, min_df=min_df
        )
        row: dict[str, Any] = {
            "config": cfg["name"],
            "ngram_max": cfg["ngram_max"],
            "use_char": cfg["use_char"],
            "c": cfg["c"],
            "class_weight": cfg["class_weight"] or "none",
            "val_accuracy": round(val_m["accuracy"], 4),
            "val_macro_f1": round(val_m["macro_f1"], 4),
            "train_time_s": round(train_s, 3),
        }
        for lbl in labels:
            row[f"f1_{lbl}"] = round(val_m["per_class"][lbl]["f1"], 4)
        sweep_rows.append(row)

        if val_m["macro_f1"] > best_score:
            best_score = val_m["macro_f1"]
            best_pipeline = pipeline
            best_cfg = cfg
            best_val_metrics = val_m
            best_train_time = train_s

    pd.DataFrame(sweep_rows).to_csv(
        results_dir / f"svm_{task}_val_sweep.csv", index=False, encoding="utf-8"
    )
    write_json(
        {"task": task, "seed": seed, "selected": best_cfg, "sweep": sweep_rows},
        results_dir / f"svm_{task}_val_sweep.json",
    )

    # 3. Đánh giá trên TEST đúng MỘT lần cho cấu hình tốt nhất
    y_test_pred = predict_svm(best_pipeline, test_clean, already_cleaned=True)
    test_metrics = compute_metrics(y_test, y_test_pred, labels)
    save_evaluation(
        test_metrics,
        prefix=f"svm_{task}_test",
        out_dir=results_dir,
        figures_dir=figures_dir,
        title=f"Ma trận nhầm lẫn — SVM ({task}, test)",
    )

    # 4. Lưu mô hình và đo kích thước + thời gian suy luận
    model_path = save_svm(best_pipeline, out_dir / "model.joblib")
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 4)
    infer_stats = _measure_inference(best_pipeline, test_raw)

    hparams = {
        "model": "LinearSVC+TF-IDF",
        "task": task,
        **best_cfg,
        "min_df": min_df,
        "sublinear_tf": True,
        "preprocess": DEFAULT_CONFIG.to_dict(),
    }
    summary = {
        "task": task,
        "seed": seed,
        "selected_config": best_cfg,
        "model_size_mb": model_size_mb,
        "train_time_s": round(best_train_time, 4),
        "inference": infer_stats,
        "majority_baseline_test": {
            "majority_class": maj_test["majority_class_name"],
            "accuracy": maj_test["accuracy"],
            "macro_f1": maj_test["macro_f1"],
        },
        "validation": {
            "accuracy": best_val_metrics["accuracy"],
            "macro_f1": best_val_metrics["macro_f1"],
            "per_class": best_val_metrics["per_class"],
        },
        "test": {
            "accuracy": test_metrics["accuracy"],
            "macro_f1": test_metrics["macro_f1"],
            "per_class": test_metrics["per_class"],
        },
    }
    write_log(
        out_dir,
        seed=seed,
        hparams=hparams,
        metrics={"validation": best_val_metrics, "test": test_metrics},
        train_time_s=round(best_train_time, 4),
        extra={
            "model_file": str(model_path.name),
            "model_size_mb": model_size_mb,
            "inference": infer_stats,
            "majority_baseline_test": summary["majority_baseline_test"],
        },
    )
    write_json(summary, results_dir / f"svm_{task}_summary.json")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(TASK_LABELS), default="sentiment")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=None, help="thư mục lưu mô hình + log.json")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--sweep", action="store_true", help="thử toàn bộ cấu hình trên validation")
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    parser.add_argument("--use-char", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.sweep:
        configs = DEFAULT_SWEEP_CONFIGS
    else:
        cw = None if args.class_weight == "none" else args.class_weight
        name = f"word_1_{args.ngram_max}{'_char' if args.use_char else ''}_C{args.c}_{args.class_weight}"
        configs = [{"name": name, "ngram_max": args.ngram_max, "c": args.c,
                    "class_weight": cw, "use_char": args.use_char}]

    summary = run_svm_experiment(
        task=args.task,
        seed=args.seed,
        out_dir=args.out,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        configs=configs,
        min_df=args.min_df,
    )
    print(f"\n=== KẾT QUẢ SVM ({args.task}) ===")
    print("Cấu hình chọn (theo val macro-F1):", summary["selected_config"]["name"])
    print(
        f"Baseline đa số (test): acc={summary['majority_baseline_test']['accuracy']:.4f}, "
        f"macro-F1={summary['majority_baseline_test']['macro_f1']:.4f}"
    )
    print(
        f"Validation: acc={summary['validation']['accuracy']:.4f}, "
        f"macro-F1={summary['validation']['macro_f1']:.4f}"
    )
    print(
        f"Test:       acc={summary['test']['accuracy']:.4f}, "
        f"macro-F1={summary['test']['macro_f1']:.4f}"
    )
    print("F1 từng lớp (test):")
    for lbl, vals in summary["test"]["per_class"].items():
        print(f"  - {lbl}: P={vals['precision']:.4f}, R={vals['recall']:.4f}, F1={vals['f1']:.4f} (n={vals['support']})")
    print(
        f"Thời gian train: {summary['train_time_s']:.3f}s | "
        f"Suy luận 1 câu: {summary['inference']['infer_1_sentence_ms']:.2f}ms | "
        f"Test ({summary['inference']['infer_test_n']} câu): {summary['inference']['infer_test_total_s']:.2f}s | "
        f"Kích thước: {summary['model_size_mb']:.3f} MB"
    )


if __name__ == "__main__":
    main()
