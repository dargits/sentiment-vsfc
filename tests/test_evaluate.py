"""Kiểm thử src/evaluate.py và pipeline SVM cơ bản với đáp án biết trước."""
from pathlib import Path

import numpy as np
import pytest

from src.evaluate import (
    aggregate_seeds,
    compute_metrics,
    evaluate_majority_baseline,
    save_evaluation,
)
from src.models_svm import build_svm_pipeline, fit_svm, predict_proba_svm, predict_svm

LABELS_3 = ["tiêu cực", "trung tính", "tích cực"]


def test_compute_metrics_perfect_predictions():
    y_true = [0, 0, 1, 1, 2, 2]
    m = compute_metrics(y_true, y_true, LABELS_3)
    assert m["accuracy"] == pytest.approx(1.0)
    assert m["macro_f1"] == pytest.approx(1.0)
    assert m["confusion_matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
    assert m["per_class"]["trung tính"]["support"] == 2


def test_compute_metrics_known_errors():
    # Lớp 0: 2/2 đúng (P=2/3, R=1.0, F1=0.8)
    # Lớp 1: 0/1 đúng (bị đoán thành 0 -> P=0, R=0, F1=0)
    # Lớp 2: 1/1 đúng (P=1.0, R=1.0, F1=1.0)
    # Accuracy = 3/4 = 0.75; macro-F1 = (0.8 + 0.0 + 1.0) / 3 = 0.6
    y_true = [0, 0, 1, 2]
    y_pred = [0, 0, 0, 2]
    m = compute_metrics(y_true, y_pred, LABELS_3)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["per_class"]["tiêu cực"]["precision"] == pytest.approx(2 / 3)
    assert m["per_class"]["tiêu cực"]["recall"] == pytest.approx(1.0)
    assert m["per_class"]["tiêu cực"]["f1"] == pytest.approx(0.8)
    assert m["per_class"]["trung tính"]["f1"] == pytest.approx(0.0)
    assert m["per_class"]["tích cực"]["f1"] == pytest.approx(1.0)
    assert m["macro_f1"] == pytest.approx(0.6)
    assert m["confusion_matrix"] == [[2, 0, 0], [1, 0, 0], [0, 0, 1]]


def test_compute_metrics_invalid_inputs():
    with pytest.raises(ValueError):
        compute_metrics([], [], LABELS_3)
    with pytest.raises(ValueError):
        compute_metrics([0, 1], [0], LABELS_3)


def test_majority_baseline_uses_train_only():
    # Trên train lớp 2 là đa số (3 lần); trên eval lớp 0 có 2, lớp 2 có 1 -> acc = 1/3
    y_train = [2, 2, 2, 0]
    y_eval = [0, 0, 2]
    m = evaluate_majority_baseline(y_train, y_eval, LABELS_3)
    assert m["majority_class_id"] == 2
    assert m["majority_class_name"] == "tích cực"
    assert m["accuracy"] == pytest.approx(1 / 3)
    assert m["per_class"]["tiêu cực"]["f1"] == pytest.approx(0.0)


def test_aggregate_seeds_mean_std():
    m1 = compute_metrics([0, 1, 2], [0, 1, 2], LABELS_3)  # acc=1.0, macro_f1=1.0
    m2 = compute_metrics([0, 1, 2], [0, 0, 2], LABELS_3)  # acc=2/3
    agg = aggregate_seeds([m1, m2])
    assert agg["n_seeds"] == 2
    expected_mean = (1.0 + 2 / 3) / 2
    expected_std = np.std([1.0, 2 / 3], ddof=1)
    assert agg["metrics"]["accuracy"]["mean"] == pytest.approx(expected_mean)
    assert agg["metrics"]["accuracy"]["std"] == pytest.approx(expected_std)
    assert "±" in agg["metrics"]["macro_f1"]["formatted"]


def test_save_evaluation_creates_json_csv_and_png(tmp_path: Path):
    m = compute_metrics([0, 1, 2, 2], [0, 0, 2, 2], LABELS_3)
    saved = save_evaluation(
        m, prefix="demo", out_dir=tmp_path / "res", figures_dir=tmp_path / "fig"
    )
    assert saved["metrics_json"].exists()
    assert saved["per_class_csv"].exists()
    assert saved["confusion_matrix_png"].exists()


def test_svm_pipeline_fit_predict_and_proba_consistent():
    texts = [
        "giảng viên dạy rất hay và nhiệt tình",
        "thầy giảng dễ hiểu tuyệt vời",
        "phòng học nóng máy chiếu hỏng tệ",
        "bài giảng chán quá không hiểu gì",
        "môn học bình thường không có ý kiến",
        "lịch học vào thứ hai hàng tuần",
    ]
    labels = [2, 2, 0, 0, 1, 1]
    pipe = build_svm_pipeline(min_df=1, ngram_range=(1, 2), seed=42)
    fit_svm(pipe, texts, labels)
    preds = predict_svm(pipe, texts)
    probs = predict_proba_svm(pipe, texts)
    assert probs.shape == (len(texts), 3)
    assert np.allclose(probs.sum(axis=1), 1.0)
    # argmax của probs phải khớp 100% với predict()
    assert np.array_equal(probs.argmax(axis=1), preds)
