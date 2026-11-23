"""Inference timing and latency benchmarking utilities.

NOTE: Timing measures only the model inference (predict) phase on pre-extracted
NumPy feature arrays; feature extraction cost (URL parsing and live HTTP/HTML
fetching) is explicitly excluded.

Methodology:
1. Convert X_test to a contiguous 2D NumPy array before timing and select both
   batch rows and single rows via a fixed-seed random sample without replacement.
2. Enforce n_jobs=1 for RandomForestClassifier (and any estimator step with n_jobs).
3. Batch timing: 3 warm-up calls, then 30 repeats of predict on 1,000 randomly sampled rows.
4. Single-row timing: dedicated 3-call warm-up on the first sampled row slice, then
   evaluate 200 randomly sampled rows using preallocated 2D slices, repeating each
   row 5 times and taking the median.
5. Compute median and IQR (in ms) across batch repeats and across per-row single medians.
6. Compute serialized model size in KB via joblib.dump and capture CPU platform info.
"""

import contextlib
import io
import os
import platform
import time
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, runtime_checkable

import config
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.metrics import prepare_updated_csv_df, write_csv_temp


class _PredictModel(Protocol):
    def predict(self, X: np.ndarray) -> object: ...


@runtime_checkable
class _HasNJobs(Protocol):
    n_jobs: int | None


def get_cpu_platform_info() -> str:
    """Return CPU model name, machine architecture, and operating system platform string."""
    cpu_model = ""
    cpuinfo_path = Path("/proc/cpuinfo")
    with contextlib.suppress(OSError), cpuinfo_path.open(encoding="utf-8") as f:
        for line in f:
            if "model name" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break
    if not cpu_model:
        cpu_model = platform.processor() or platform.machine()
    return f"{cpu_model} | {platform.machine()} | {platform.platform()}"


def _set_single_thread_jobs(model: object) -> list[tuple[_HasNJobs, int | None]]:
    """Force n_jobs=1 on any Pipeline step or estimator exposing n_jobs; return originals."""
    originals: list[tuple[_HasNJobs, int | None]] = []
    named_steps = getattr(model, "named_steps", None)
    targets: list[object] = list(named_steps.values()) if isinstance(named_steps, dict) else [model]
    for est in targets:
        if isinstance(est, _HasNJobs):
            originals.append((est, est.n_jobs))
            est.n_jobs = 1
            assert est.n_jobs == 1, f"Failed to enforce n_jobs=1 on {type(est).__name__}"
    if isinstance(model, _HasNJobs) and not isinstance(named_steps, dict):
        # Already handled above, kept explicit
        assert model.n_jobs == 1
    return originals


def measure_inference_timing(
    model: Pipeline | _PredictModel,
    X_test: pd.DataFrame | np.ndarray,
    n_warmup: int = 3,
    n_batch_repeats: int = 30,
    batch_size: int = 1000,
    n_single_rows: int = 200,
    n_single_warmup: int = 3,
    n_single_repeats: int = 5,
    seed: int = config.TIMING_SAMPLE_SEED,
) -> dict[str, int | float | str]:
    """Measure predict() latency on fixed-seed random samples of X_test; excludes feature extraction.

    Feature extraction (URL parsing, tldextract lookup, HTTP/HTML fetch) is excluded
    by design so timings isolate classifier inference cost.
    """
    orig_jobs = _set_single_thread_jobs(model)

    try:
        # Convert X_test to a contiguous NumPy array and preallocate sampled 2D arrays before timing
        arr = np.ascontiguousarray(np.asarray(X_test, dtype=np.float64))
        assert arr.ndim == 2 and len(arr) > 0, f"Expected non-empty 2D X_test array, got shape {arr.shape}"

        n_available = len(arr)
        actual_batch_size = min(batch_size, n_available)
        actual_single_rows = min(n_single_rows, n_available)

        # Fixed-seed random sample without replacement for both batch and single rows
        rng = np.random.default_rng(int(seed))
        batch_indices = rng.choice(n_available, size=actual_batch_size, replace=False)
        single_indices = rng.choice(n_available, size=actual_single_rows, replace=False)

        X_batch = np.ascontiguousarray(arr[batch_indices])
        X_singles = [np.ascontiguousarray(arr[int(i) : int(i) + 1]) for i in single_indices]

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="X does not have valid feature names",
                category=UserWarning,
            )

            # 1. Batch warm-up (3 calls)
            warmup_slice = X_batch[: min(10, actual_batch_size)]
            for _ in range(n_warmup):
                _ = model.predict(warmup_slice)

            # 2. Batch latency across 30 repeats of 1,000 sampled rows
            batch_times_ms: list[float] = []
            for _ in range(n_batch_repeats):
                t0 = time.perf_counter()
                _ = model.predict(X_batch)
                t1 = time.perf_counter()
                batch_times_ms.append((t1 - t0) * 1000.0)

            # 3. Dedicated single-row 3-call warm-up on preallocated 2D sampled slice
            single_warmup_slice = X_singles[0]
            for _ in range(n_single_warmup):
                _ = model.predict(single_warmup_slice)

            # 4. Single-row latency: repeat each preallocated sampled slice 5 times, take median
            single_times_ms: list[float] = []
            for row_2d in X_singles:
                row_rep_ms: list[float] = []
                for _ in range(n_single_repeats):
                    t0 = time.perf_counter()
                    _ = model.predict(row_2d)
                    t1 = time.perf_counter()
                    row_rep_ms.append((t1 - t0) * 1000.0)
                single_times_ms.append(float(np.median(row_rep_ms)))

        def _calc_stats(times: list[float]) -> tuple[float, float]:
            vals = np.asarray(times, dtype=float)
            med = float(np.median(vals))
            q25, q75 = np.percentile(vals, [25, 75])
            iqr = float(q75 - q25)
            return med, iqr

        batch_median_ms, batch_iqr_ms = _calc_stats(batch_times_ms)
        single_median_ms, single_iqr_ms = _calc_stats(single_times_ms)

        buf = io.BytesIO()
        _ = joblib.dump(model, buf)
        model_size_kb = float(len(buf.getvalue()) / 1024.0)

        cpu_platform_str = get_cpu_platform_info()

        return {
            "batch_size": actual_batch_size,
            "batch_repeats": n_batch_repeats,
            "batch_latency_ms_median": batch_median_ms,
            "batch_latency_ms_iqr": batch_iqr_ms,
            "single_rows_evaluated": actual_single_rows,
            "single_repeats": n_single_repeats,
            "single_latency_ms_median": single_median_ms,
            "single_latency_ms_iqr": single_iqr_ms,
            "model_size_kb": model_size_kb,
            "cpu_platform": cpu_platform_str,
        }

    finally:
        for est, orig in orig_jobs:
            est.n_jobs = orig


def save_timing_row(csv_path: str | Path, record: Mapping[str, object]) -> None:
    """Atomically append a single timing record to timing_long.csv with key uniqueness check."""
    path = Path(csv_path)
    df_t = prepare_updated_csv_df(path, record)
    tmp_path = write_csv_temp(df_t, path)
    try:
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
