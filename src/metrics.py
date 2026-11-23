"""Evaluation metrics computation, prevalence matching, and atomic persistence.

Phishing (label 0 in raw CSV, mapped to y=1) is strictly the positive class.
Computes:
- Raw metrics: accuracy, precision, recall, F1, macro-F1, ROC-AUC, PR-AUC,
  confusion matrix (TP, FP, TN, FN at threshold 0.5), missed_phishing_rate, false_alarm_rate
- Prevalence-matched (pm_) metrics: subsamples test predictions to fixed 30% phishing share
  over 20 seeded repeats and reports mean F1, precision, PR-AUC, ROC-AUC, recall.

Persists metrics rows to metrics_long.csv, timing rows to timing_long.csv atomically,
and test probability arrays to .npz files.
"""

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

RUN_KEY_COLS = ["experiment_id", "model", "seed"]


def assert_unique_run_keys(csv_path: str | Path, key_cols: Sequence[str] = RUN_KEY_COLS) -> None:
    """Assert that (experiment_id, model, seed) keys are unique in the target CSV."""
    path = Path(csv_path)
    if not path.exists() or path.stat().st_size == 0:
        return
    df = pd.read_csv(path)
    missing = [c for c in key_cols if c not in df.columns]
    assert not missing, f"{path.name} missing key columns {missing}"
    dup_mask = df.duplicated(subset=list(key_cols), keep=False)
    assert not dup_mask.any(), (
        f"Duplicate run keys found in {path}: "
        + f"{df.loc[dup_mask, list(key_cols)].drop_duplicates().to_dict('records')}"
    )


def compute_test_metrics(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, int | float]:
    """Compute all evaluation metrics with Phishing as positive class (y=1)."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_proba_arr = np.asarray(y_proba).astype(float)

    if y_proba_arr.ndim == 2:
        y_proba_pos = y_proba_arr[:, 1]
    else:
        y_proba_pos = y_proba_arr

    y_pred = (y_proba_pos >= threshold).astype(int)

    # Confusion matrix with explicit labels [0, 1]
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    tp, fp, tn, fn = int(tp), int(fp), int(tn), int(fn)

    # Error rates
    missed_phishing_rate = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    false_alarm_rate = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),  # pyright: ignore[reportArgumentType]
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),  # pyright: ignore[reportArgumentType]
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),  # pyright: ignore[reportArgumentType]
        "macro_f1": float(f1_score(y_true_arr, y_pred, average="macro", zero_division=0)),  # pyright: ignore[reportArgumentType]
        "roc_auc": float(roc_auc_score(y_true_arr, y_proba_pos)),
        "pr_auc": float(average_precision_score(y_true_arr, y_proba_pos)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "missed_phishing_rate": missed_phishing_rate,
        "false_alarm_rate": false_alarm_rate,
        "threshold": float(threshold),
    }


def compute_prevalence_matched_metrics(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    target_phishing_share: float = 0.30,
    n_repeats: int = 20,
    seed: int = 11,
    threshold: float = 0.5,
) -> dict[str, int | float]:
    """Subsample the over-represented class in test predictions to a 30% phishing share.

    Evaluated on the single frozen test prediction array without replacement across
    `n_repeats` seeded draws, returning the mean over repeats.
    """
    assert 0.0 < target_phishing_share < 1.0, f"Invalid target_phishing_share: {target_phishing_share}"
    assert n_repeats >= 1, f"n_repeats must be >= 1, got {n_repeats}"

    y_true_arr = np.asarray(y_true).astype(int)
    y_proba_arr = np.asarray(y_proba).astype(float)
    y_proba_pos = y_proba_arr[:, 1] if y_proba_arr.ndim == 2 else y_proba_arr
    y_pred_all = (y_proba_pos >= threshold).astype(int)

    pos_idx = np.flatnonzero(y_true_arr == 1)
    neg_idx = np.flatnonzero(y_true_arr == 0)
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    assert n_pos > 0 and n_neg > 0, "Test set must contain both positive and negative samples"

    raw_share = n_pos / (n_pos + n_neg)
    if raw_share >= target_phishing_share:
        n_neg_sample = n_neg
        n_pos_sample = round(n_neg * target_phishing_share / (1.0 - target_phishing_share))
        n_pos_sample = max(1, min(n_pos, n_pos_sample))
    else:
        n_pos_sample = n_pos
        n_neg_sample = round(n_pos * (1.0 - target_phishing_share) / target_phishing_share)
        n_neg_sample = max(1, min(n_neg, n_neg_sample))

    rng = np.random.default_rng(seed)
    pm_f1s: list[float] = []
    pm_precs: list[float] = []
    pm_recs: list[float] = []
    pm_prs: list[float] = []
    pm_rocs: list[float] = []
    pm_shares: list[float] = []

    for _ in range(n_repeats):
        chosen_pos = rng.choice(pos_idx, size=n_pos_sample, replace=False) if n_pos_sample < n_pos else pos_idx
        chosen_neg = rng.choice(neg_idx, size=n_neg_sample, replace=False) if n_neg_sample < n_neg else neg_idx
        sub_idx = np.concatenate([chosen_pos, chosen_neg])

        y_sub = y_true_arr[sub_idx]
        p_sub = y_proba_pos[sub_idx]
        pred_sub = y_pred_all[sub_idx]

        pm_f1s.append(float(f1_score(y_sub, pred_sub, zero_division=0)))  # pyright: ignore[reportArgumentType]
        pm_precs.append(float(precision_score(y_sub, pred_sub, zero_division=0)))  # pyright: ignore[reportArgumentType]
        pm_recs.append(float(recall_score(y_sub, pred_sub, zero_division=0)))  # pyright: ignore[reportArgumentType]
        pm_prs.append(float(average_precision_score(y_sub, p_sub)))
        pm_rocs.append(float(roc_auc_score(y_sub, p_sub)))
        pm_shares.append(float(y_sub.mean()))

    return {
        "pm_f1": float(np.mean(pm_f1s)),
        "pm_precision": float(np.mean(pm_precs)),
        "pm_pr_auc": float(np.mean(pm_prs)),
        "pm_roc_auc": float(np.mean(pm_rocs)),
        "pm_recall": float(np.mean(pm_recs)),
        "pm_test_phishing_share": float(np.mean(pm_shares)),
        "pm_test_size": n_pos_sample + n_neg_sample,
    }


def prepare_updated_csv_df(csv_path: Path, row_dict: Mapping[str, object]) -> pd.DataFrame:
    """Load existing CSV if non-empty, validate uniqueness, append row_dict, and re-assert uniqueness."""
    df_row = pd.DataFrame([dict(row_dict)])
    if csv_path.exists() and csv_path.stat().st_size > 0:
        assert_unique_run_keys(csv_path)
        df_existing = pd.read_csv(csv_path)
        if set(df_existing.columns) != set(df_row.columns):
            raise ValueError(
                f"Schema mismatch appending to {csv_path.name}: "
                + f"existing={list(df_existing.columns)} vs new={list(df_row.columns)}"
            )
        df_combined = pd.DataFrame(
            pd.concat([df_existing, df_row[df_existing.columns]], ignore_index=True)
        )
    else:
        df_combined = df_row

    dup_mask = df_combined.duplicated(subset=RUN_KEY_COLS, keep=False)
    assert not dup_mask.any(), (
        f"Refusing write that creates duplicate run key in {csv_path.name}: "
        + f"{(row_dict.get('experiment_id'), row_dict.get('model'), row_dict.get('seed'))}"
    )
    return df_combined


def write_csv_temp(df: pd.DataFrame, target_path: Path) -> Path:
    """Write DataFrame to a flushed/fsynced temporary sibling file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False)
        f.flush()
        os.fsync(f.fileno())
    return tmp_path


# Backwards-compatible aliases
_prepare_updated_csv_df = prepare_updated_csv_df
_write_csv_temp = write_csv_temp


def persist_run_records_atomically(
    metrics_csv_path: str | Path,
    metrics_record: Mapping[str, object],
    timing_csv_path: str | Path | None = None,
    timing_record: Mapping[str, object] | None = None,
) -> None:
    """Persist run metric (and optional timing) record(s) atomically per run.

    When timing_record is supplied, both metrics_long.csv and timing_long.csv are
    committed together or rolled back so neither file is left partially updated.
    """
    m_path = Path(metrics_csv_path)
    df_m = prepare_updated_csv_df(m_path, metrics_record)

    t_path = Path(timing_csv_path) if timing_csv_path is not None else None
    if (t_path is None) != (timing_record is None):
        raise ValueError("timing_csv_path and timing_record must either both be provided or both be None")

    df_t = (
        prepare_updated_csv_df(t_path, timing_record)
        if t_path is not None and timing_record is not None
        else None
    )

    m_tmp = write_csv_temp(df_m, m_path)
    t_tmp = write_csv_temp(df_t, t_path) if df_t is not None and t_path is not None else None
    m_backup = m_path.read_bytes() if m_path.exists() else None

    try:
        os.replace(m_tmp, m_path)
        if t_tmp is not None and t_path is not None:
            os.replace(t_tmp, t_path)
    except Exception:
        # Roll back metrics_long.csv so a timed run never lands in one file without the other
        if m_backup is not None:
            _ = m_path.write_bytes(m_backup)
        elif m_path.exists():
            m_path.unlink()
        raise
    finally:
        for leftover in [m_tmp, t_tmp]:
            if leftover is not None and leftover.exists():
                leftover.unlink()


def save_metrics_row(csv_path: str | Path, row_dict: Mapping[str, object]) -> None:
    """Atomically append a single experiment run metric record to metrics_long.csv."""
    persist_run_records_atomically(metrics_csv_path=csv_path, metrics_record=row_dict)


def save_test_probabilities(
    npz_path: str | Path,
    y_test: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    """Save raw test ground truth, probabilities, and binary predictions atomically."""
    path = Path(npz_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(
            tmp_path,
            y_test=np.asarray(y_test).astype(int),
            y_proba=np.asarray(y_proba).astype(float),
            y_pred=np.asarray(y_pred).astype(int),
        )
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
