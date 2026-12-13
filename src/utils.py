"""Tiện ích chung: đặt seed, ghi/đọc log.json, đo thời gian, lấy phiên bản thư viện."""
from __future__ import annotations

import json
import os
import platform
import random
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

_TRACKED_PACKAGES = (
    "numpy", "pandas", "scikit-learn", "torch", "transformers", "pyvi", "fastapi",
)


def set_seed(seed: int) -> None:
    """Đặt seed cho random, numpy, torch và torch.cuda (nếu có torch)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:  # SVM chạy được khi chưa cài torch
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_versions() -> dict[str, str]:
    """Phiên bản Python và các thư viện chính (để ghi vào log)."""
    versions = {"python": platform.python_version()}
    for name in _TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def _json_default(obj: Any) -> Any:
    """Chuyển kiểu numpy/Path sang kiểu JSON được."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Không serialize được kiểu {type(obj)}")


def write_json(data: dict[str, Any], path: str | Path) -> Path:
    """Ghi dict ra file JSON (UTF-8), tự tạo thư mục cha."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)
    return path


def read_json(path: str | Path) -> dict[str, Any]:
    """Đọc file JSON (UTF-8)."""
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def write_log(out_dir: str | Path, *, seed: int, hparams: dict[str, Any],
              metrics: dict[str, Any], train_time_s: float | None = None,
              extra: dict[str, Any] | None = None) -> Path:
    """Ghi `log.json` chuẩn: seed, siêu tham số, chỉ số, thời gian, phiên bản thư viện."""
    log: dict[str, Any] = {
        "seed": seed,
        "hparams": hparams,
        "metrics": metrics,
        "train_time_s": train_time_s,
        "versions": get_versions(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if extra:
        log.update(extra)
    return write_json(log, Path(out_dir) / "log.json")


class Timer:
    """Đo thời gian: `with Timer() as t: ...; t.elapsed` (giây)."""

    def __init__(self) -> None:
        self.elapsed: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self._start
