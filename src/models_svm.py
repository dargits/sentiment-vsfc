"""Mô hình cơ sở: TF-IDF (word/char n-gram) + Linear SVM.

Thiết kế:
- TF-IDF chỉ được fit trong `Pipeline` trên dữ liệu train (không rò rỉ val/test).
- Dùng `LinearSVC` trực tiếp để giữ nguyên tác dụng của `class_weight="balanced"` cho
  lớp hiếm (trung tính, cơ sở vật chất, khác).
- Xác suất suy luận được tính bằng softmax trên `decision_function`, đảm bảo argmax
  nhất quán 100% với `predict()`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.config import DEFAULT_SEED
from src.preprocess import DEFAULT_CONFIG, PreprocessConfig, clean_texts


def build_svm_pipeline(
    *,
    c: float = 1.0,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    sublinear_tf: bool = True,
    class_weight: str | None = "balanced",
    use_char_ngram: bool = False,
    char_ngram_range: tuple[int, int] = (3, 5),
    seed: int = DEFAULT_SEED,
) -> Pipeline:
    """Khởi tạo pipeline TF-IDF + LinearSVC (chưa fit)."""
    word_tfidf = TfidfVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
        token_pattern=r"(?u)\b\w+\b",  # giữ từ đơn ký tự và từ có dấu "_" của pyvi
    )
    if use_char_ngram:
        vectorizer: Any = FeatureUnion(
            [
                ("word", word_tfidf),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=char_ngram_range,
                        min_df=max(min_df, 3),
                        sublinear_tf=sublinear_tf,
                    ),
                ),
            ]
        )
    else:
        vectorizer = word_tfidf

    clf = LinearSVC(
        C=c,
        class_weight=class_weight,
        random_state=seed,
        dual="auto",
        max_iter=5000,
    )
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def _softmax(scores: np.ndarray) -> np.ndarray:
    """Softmax ổn định số học theo từng hàng."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    return exp_s / exp_s.sum(axis=1, keepdims=True)


def fit_svm(
    pipeline: Pipeline,
    texts: list[str],
    labels: list[int] | np.ndarray,
    *,
    already_cleaned: bool = False,
    preprocess_config: PreprocessConfig = DEFAULT_CONFIG,
) -> Pipeline:
    """Huấn luyện pipeline trên tập train (fit TF-IDF chỉ trên `texts`)."""
    processed = texts if already_cleaned else clean_texts(texts, preprocess_config)
    pipeline.fit(processed, labels)
    return pipeline


def predict_svm(
    pipeline: Pipeline,
    texts: list[str],
    *,
    already_cleaned: bool = False,
    preprocess_config: PreprocessConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Dự đoán nhãn (id) cho danh sách câu."""
    processed = texts if already_cleaned else clean_texts(texts, preprocess_config)
    return pipeline.predict(processed)


def predict_proba_svm(
    pipeline: Pipeline,
    texts: list[str],
    *,
    already_cleaned: bool = False,
    preprocess_config: PreprocessConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Trả về phân phối xác suất giả (softmax trên decision_function)."""
    processed = texts if already_cleaned else clean_texts(texts, preprocess_config)
    scores = pipeline.decision_function(processed)
    return _softmax(scores)


def save_svm(pipeline: Pipeline, path: str | Path) -> Path:
    """Lưu pipeline ra file `.joblib`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path, compress=3)
    return path


def load_svm(path: str | Path) -> Pipeline:
    """Nạp pipeline đã lưu từ file `.joblib`."""
    return joblib.load(Path(path))
