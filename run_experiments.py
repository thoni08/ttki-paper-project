"""Experiment execution runner for Phishing URL Detection research.

Minimal paper design:
Core experiments (models: lr, rf; default seeds: 11, 22, 33, 44, 55):
- BASE_rand_all:  Scenario A — Random stratified split, no grouping, ALL features (50)
- B_rand_lex:     Random stratified split, no grouping, LEX features (18)
- C2_grp_lex_reg: Grouped split by RegDomain (eTLD+1), LEX features (18)
- A_grp_all_reg:  Grouped split by RegDomain (eTLD+1), ALL features (50)

Minimal ablations (default seeds: 11, 22, 33):
- ABL_lex_noHTTPS: LEX minus IsHTTPS (17), RegDomain-grouped
- ABL_only_USI:    URLSimilarityIndex only (1), RegDomain-grouped

Optional --extra experiments (default seeds: 11, 22, 33):
- ABL_only_HTTPS:  IsHTTPS only (1), RegDomain-grouped
- C_grp_lex_dom:   Grouped split by exact Domain, LEX features (18)

Extended experiments (behind --extended, default off; default seeds: 11, 22, 33):
- ABL_ladder_lex_derived: LEX + DERIVED (22), RegDomain-grouped
- ABL_ladder_lex_page:    LEX + PAGE (46), RegDomain-grouped
- ABL_all_noUSI:          ALL minus URLSimilarityIndex (49), RegDomain-grouped
- ABL_all_noTLDprob:      ALL minus TLDLegitimateProb (49), RegDomain-grouped
- ABL_only_TLDprob:       TLDLegitimateProb only (1), RegDomain-grouped

Enforces:
- Full mode outputs ONLY to results/runs/ and asserts train_size + test_size == 235,795.
- --fast smoke tests write ONLY to results/runs_fast/.
- Hyperparameter tuning via inner 5-fold CV on train only, optimizing phishing PR-AUC.
- Inference timing on fixed-seed random test-set samples (NumPy arrays, feature
  extraction excluded, RF n_jobs=1) recorded for seeds [11, 22, 33].
- Atomic per-run CSV persistence with (experiment_id, model, seed) uniqueness assertions.
- Provenance logging of runtime versions, git_hash, and tuning grids to run_metadata.json.
"""

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd

# Add repo directory to sys.path
REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import config
from src.data import load_data
from src.features import get_feature_names
from src.metrics import (
    assert_unique_run_keys,
    compute_prevalence_matched_metrics,
    compute_test_metrics,
    persist_run_records_atomically,
    save_test_probabilities,
)
from src.models import get_param_grid, tune_and_fit
from src.splits import (
    compute_overlap_metrics,
    get_fast_subsample,
    get_grouped_split,
    get_inner_cv,
    get_random_split,
)
from src.timing import get_cpu_platform_info, measure_inference_timing


class ExperimentSpec(TypedDict):
    split_type: str
    group_col: str | None
    feature_set: str
    expected_n_features: int


class _PreparedExperiment(TypedDict):
    split_type: str
    group_col: str | None
    feature_set: str
    feature_cols: list[str]
    train_idx: pd.Index
    test_idx: pd.Index
    train_share: float
    test_share: float
    inner_groups: pd.Series | None
    overlap_metrics: dict[str, float]
    X_train_np: np.ndarray
    y_train: pd.Series
    X_test_np: np.ndarray
    y_test: pd.Series


# Experiment definitions
EXPERIMENT_SPECS: dict[str, ExperimentSpec] = {
    # Core experiments (minimal paper design)
    "BASE_rand_all": {
        "split_type": "random",
        "group_col": None,
        "feature_set": "all",
        "expected_n_features": 50,
    },
    "B_rand_lex": {
        "split_type": "random",
        "group_col": None,
        "feature_set": "lex",
        "expected_n_features": 18,
    },
    "C2_grp_lex_reg": {
        "split_type": "grouped",
        "group_col": "RegDomain",
        "feature_set": "lex",
        "expected_n_features": 18,
    },
    "A_grp_all_reg": {
        "split_type": "grouped",
        "group_col": "RegDomain",
        "feature_set": "all",
        "expected_n_features": 50,
    },
    # Minimal ablation experiments (RegDomain-grouped)
    "ABL_lex_noHTTPS": {
        "split_type": "grouped",
        "group_col": "RegDomain",
        "feature_set": "lex_noHTTPS",
        "expected_n_features": 17,
    },
    "ABL_only_USI": {
        "split_type": "grouped",
        "group_col": "RegDomain",
        "feature_set": "only_USI",
        "expected_n_features": 1,
    },
    # Optional --extra experiments
    "ABL_only_HTTPS": {
        "split_type": "grouped",
        "group_col": "RegDomain",
        "feature_set": "only_HTTPS",
        "expected_n_features": 1,
    },
    "C_grp_lex_dom": {
        "split_type": "grouped",
        "group_col": "Domain",
        "feature_set": "lex",
        "expected_n_features": 18,
    },
    # Extended experiments (gated behind --extended, default off)
    "ABL_ladder_lex_derived": {
        "split_type": "grouped",
        "group_col": "RegDomain",
        "feature_set": "ladder_lex_derived",
        "expected_n_features": 22,
    },
    "ABL_ladder_lex_page": {
        "split_type": "grouped",
        "group_col": "RegDomain",
        "feature_set": "ladder_lex_page",
        "expected_n_features": 46,
    },
    "ABL_all_noUSI": {
        "split_type": "grouped",
        "group_col": "RegDomain",
        "feature_set": "all_noUSI",
        "expected_n_features": 49,
    },
    "ABL_all_noTLDprob": {
        "split_type": "grouped",
        "group_col": "RegDomain",
        "feature_set": "all_noTLDprob",
        "expected_n_features": 49,
    },
    "ABL_only_TLDprob": {
        "split_type": "grouped",
        "group_col": "RegDomain",
        "feature_set": "only_TLDprob",
        "expected_n_features": 1,
    },
}

CORE_EXPERIMENTS = [
    "BASE_rand_all",
    "B_rand_lex",
    "C2_grp_lex_reg",
    "A_grp_all_reg",
]
ABLATION_EXPERIMENTS = [
    "ABL_lex_noHTTPS",
    "ABL_only_USI",
]
EXTRA_EXPERIMENTS = [
    "ABL_only_HTTPS",
    "C_grp_lex_dom",
]
EXTENDED_EXPERIMENTS = [
    "ABL_ladder_lex_derived",
    "ABL_ladder_lex_page",
    "ABL_all_noUSI",
    "ABL_all_noTLDprob",
    "ABL_only_TLDprob",
]


def get_git_commit_hash() -> str:
    """Retrieve git commit hash if available; return 'uncommitted' or 'missing' without failing."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
        if (REPO_DIR / ".git").exists():
            return "uncommitted"
        return "missing"
    except (OSError, subprocess.SubprocessError):
        return "missing"


def load_existing_run_keys(
    metrics_csv_path: Path,
    timing_csv_path: Path | None = None,
) -> set[tuple[str, str, int]]:
    """Read completed (experiment_id, model, seed) keys using metrics_long.csv only.

    Also enforces uniqueness of (experiment_id, model, seed) in metrics_long.csv
    (and timing_long.csv if supplied and non-empty).
    """
    metrics_keys: set[tuple[str, str, int]] = set()
    if metrics_csv_path.exists() and metrics_csv_path.stat().st_size > 0:
        assert_unique_run_keys(metrics_csv_path)
        df_m = pd.read_csv(metrics_csv_path)
        exp_ids: list[str] = df_m["experiment_id"].astype(str).tolist()
        model_names: list[str] = df_m["model"].astype(str).tolist()
        seeds: list[int] = df_m["seed"].astype(int).tolist()
        for exp_id_val, model_val, seed_val in zip(exp_ids, model_names, seeds):
            metrics_keys.add((exp_id_val, model_val, seed_val))

    if timing_csv_path is not None and timing_csv_path.exists() and timing_csv_path.stat().st_size > 0:
        assert_unique_run_keys(timing_csv_path)

    return metrics_keys


def write_run_metadata(
    runs_dir: Path,
    run_mode: str,
    versions: dict[str, str],
    git_hash: str,
    cpu_platform: str,
    exp_list: list[str],
    models: list[str],
    exp_seeds_map: dict[str, list[int]],
    extra: bool,
    extended: bool,
) -> Path:
    """Atomically write provenance metadata and tuning grids to <runs_dir>/run_metadata.json."""
    meta_path = runs_dir / config.RUN_METADATA_FILENAME
    now_iso = datetime.datetime.now(datetime.UTC).isoformat()
    param_grids = {m: get_param_grid(m) for m in models}
    all_seeds_union = sorted({s for seeds in exp_seeds_map.values() for s in seeds})

    invocations: list[dict[str, object]] = []
    if meta_path.exists() and meta_path.stat().st_size > 0:
        try:
            existing: object = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                raw_invocations = existing.get("invocations")
                if isinstance(raw_invocations, list):
                    invocations = [item for item in raw_invocations if isinstance(item, dict)]
        except (OSError, ValueError):
            invocations = []

    current_invocation: dict[str, object] = {
        "timestamp_utc": now_iso,
        "run_mode": run_mode,
        "git_hash": git_hash,
        "experiments": exp_list,
        "models": models,
        "seeds": all_seeds_union,
        "experiment_seeds": exp_seeds_map,
        "param_grids": param_grids,
        "inner_cv_folds": 5,
        "timing_seeds": list(config.TIMING_SEEDS),
        "timing_row_selection": "fixed_seed_random_sample_without_replacement",
        "extra_enabled": bool(extra),
        "extended_enabled": bool(extended),
        "enable_hgb": bool(config.ENABLE_HGB),
        **versions,
    }
    invocations.append(current_invocation)

    payload: dict[str, object] = {
        **versions,
        "git_hash": git_hash,
        "timestamp_utc": now_iso,
        "run_mode": run_mode,
        "expected_full_rows": int(config.EXPECTED_FULL_ROWS),
        "enable_hgb": bool(config.ENABLE_HGB),
        "core_seeds": list(config.SEEDS),
        "ablation_seeds": list(config.ABLATION_SEEDS),
        "timing_seeds": list(config.TIMING_SEEDS),
        "timing_row_selection": "fixed_seed_random_sample_without_replacement",
        "inner_cv_folds": 5,
        "param_grids": param_grids,
        "extra_enabled": bool(extra),
        "extended_enabled": bool(extended),
        "platform": platform.platform(),
        "cpu_platform": cpu_platform,
        "experiments": exp_list,
        "models": models,
        "seeds": all_seeds_union,
        "experiment_seeds": exp_seeds_map,
        "invocations": invocations,
    }

    tmp_path = meta_path.with_name(f".{meta_path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, meta_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    return meta_path


def _split_and_slice_experiment(
    exp_id: str,
    spec: ExperimentSpec,
    seed: int,
    df: pd.DataFrame,
    y: pd.Series,
    run_mode: str,
) -> _PreparedExperiment:
    """Validate feature set, perform split, verify full-row invariants, and prepare NumPy arrays."""
    split_type = spec["split_type"]
    group_col = spec["group_col"]
    feature_set = spec["feature_set"]
    expected_n_features = spec["expected_n_features"]

    # 1. Feature selection and strict safety checks
    feature_cols = get_feature_names(feature_set)
    assert len(feature_cols) == expected_n_features, (
        f"Feature count mismatch for {exp_id}: expected {expected_n_features}, got {len(feature_cols)}"
    )
    assert not any(col in feature_cols for col in config.BANNED_COLUMNS), (
        f"Banned columns found in feature set for {exp_id}"
    )

    # 2. Partition train and test
    if split_type == "random":
        train_idx, test_idx, train_share, test_share = get_random_split(
            df=df, y=y, seed=seed, test_size=config.TEST_SIZE
        )
        inner_groups: pd.Series | None = None
    elif split_type == "grouped":
        assert group_col is not None, f"Grouped experiment '{exp_id}' requires a non-null group_col"
        train_idx, test_idx, train_share, test_share = get_grouped_split(
            df=df, y=y, group_col=group_col, seed=seed, n_splits=4
        )
        inner_groups = pd.Series(df.loc[train_idx, group_col])
    else:
        raise ValueError(f"Unknown split type: {split_type}")

    # Enforce strict full-dataset size invariant in full mode
    if run_mode == "full":
        assert len(train_idx) + len(test_idx) == config.EXPECTED_FULL_ROWS, (
            f"Full mode assertion failed for {exp_id}/seed={seed}: "
            + f"train_size + test_size = {len(train_idx) + len(test_idx)} != {config.EXPECTED_FULL_ROWS}"
        )

    overlap_metrics = compute_overlap_metrics(df, train_idx, test_idx)

    # Convert validated feature slices to contiguous float64 NumPy arrays
    X_train_np = np.ascontiguousarray(df.loc[train_idx, feature_cols].to_numpy(dtype=np.float64))
    y_train = pd.Series(y.loc[train_idx])
    X_test_np = np.ascontiguousarray(df.loc[test_idx, feature_cols].to_numpy(dtype=np.float64))
    y_test = pd.Series(y.loc[test_idx])

    return {
        "split_type": split_type,
        "group_col": group_col,
        "feature_set": feature_set,
        "feature_cols": feature_cols,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "train_share": train_share,
        "test_share": test_share,
        "inner_groups": inner_groups,
        "overlap_metrics": overlap_metrics,
        "X_train_np": X_train_np,
        "y_train": y_train,
        "X_test_np": X_test_np,
        "y_test": y_test,
    }


def run_single_experiment(
    exp_id: str,
    spec: ExperimentSpec,
    model_name: str,
    seed: int,
    df: pd.DataFrame,
    y: pd.Series,
    runs_dir: Path,
    git_hash: str,
    versions: dict[str, str],
    run_mode: str,
    timing_seeds: set[int],
) -> tuple[dict[str, int | float | str], dict[str, int | float | str] | None]:
    """Execute tuning, refitting, single-test evaluation, timing, and atomic persistence."""
    prep = _split_and_slice_experiment(
        exp_id=exp_id,
        spec=spec,
        seed=seed,
        df=df,
        y=y,
        run_mode=run_mode,
    )

    inner_cv = get_inner_cv(
        is_grouped=(prep["split_type"] == "grouped"),
        seed=seed,
        n_splits=5,
    )

    t0_fit = time.perf_counter()
    best_estimator, best_params, best_cv_pr_auc = tune_and_fit(
        model_name=model_name,
        seed=seed,
        X_train=prep["X_train_np"],
        y_train=prep["y_train"],
        inner_cv=inner_cv,
        groups=prep["inner_groups"],
    )
    fit_duration_s = time.perf_counter() - t0_fit

    # Evaluate on test set EXACTLY ONCE
    t0_eval = time.perf_counter()
    y_test_proba = best_estimator.predict_proba(prep["X_test_np"])[:, 1]
    eval_duration_s = time.perf_counter() - t0_eval

    test_metrics = compute_test_metrics(y_true=prep["y_test"], y_proba=y_test_proba, threshold=0.5)
    pm_metrics = compute_prevalence_matched_metrics(
        y_true=prep["y_test"],
        y_proba=y_test_proba,
        target_phishing_share=config.PM_TARGET_PHISHING_SHARE,
        n_repeats=config.PM_REPEATS,
        seed=seed,
        threshold=0.5,
    )

    # Save test probabilities atomically for the first seed (seed 11)
    first_seed = config.SEEDS[0]
    if seed == first_seed:
        probs_file = runs_dir / f"probs_{exp_id}_{model_name}.npz"
        y_test_pred = (y_test_proba >= 0.5).astype(int)
        save_test_probabilities(probs_file, y_test=prep["y_test"], y_proba=y_test_proba, y_pred=y_test_pred)

    # Measure inference timing strictly for configured timing seeds (11, 22, 33)
    # using fixed-seed random sampling of the test set (not the first rows)
    timing_metrics: dict[str, int | float | str] | None = None
    if seed in timing_seeds:
        timing_metrics = measure_inference_timing(
            model=best_estimator,
            X_test=prep["X_test_np"],
            n_warmup=3,
            n_batch_repeats=30,
            batch_size=1000,
            n_single_rows=200,
            n_single_warmup=3,
            n_single_repeats=5,
            seed=seed,
        )

    now_iso = datetime.datetime.now(datetime.UTC).isoformat()
    n_features = len(prep["feature_cols"])
    train_size = len(prep["train_idx"])
    test_size = len(prep["test_idx"])

    metrics_record: dict[str, int | float | str] = {
        "experiment_id": exp_id,
        "model": model_name,
        "seed": seed,
        "split_type": prep["split_type"],
        "group_col": str(prep["group_col"]),
        "feature_set": prep["feature_set"],
        "n_features": n_features,
        "train_size": train_size,
        "test_size": test_size,
        "train_phishing_share": prep["train_share"],
        "test_phishing_share": prep["test_share"],
        "train_phishing_ratio": prep["train_share"],
        "test_phishing_ratio": prep["test_share"],
        "domain_overlap_share": prep["overlap_metrics"]["domain_overlap_share"],
        "regdomain_overlap_share": prep["overlap_metrics"]["regdomain_overlap_share"],
        "best_cv_pr_auc": best_cv_pr_auc,
        "best_params": json.dumps(best_params),
        "fit_time_seconds": fit_duration_s,
        "test_eval_time_seconds": eval_duration_s,
        "git_hash": git_hash,
        "timestamp_utc": now_iso,
        **versions,
        **test_metrics,
        **pm_metrics,
    }

    timing_record: dict[str, int | float | str] | None = None
    if timing_metrics is not None:
        timing_record = {
            "experiment_id": exp_id,
            "model": model_name,
            "seed": seed,
            "n_features": n_features,
            "batch_size": timing_metrics["batch_size"],
            "batch_repeats": timing_metrics["batch_repeats"],
            "batch_latency_ms_median": timing_metrics["batch_latency_ms_median"],
            "batch_latency_ms_iqr": timing_metrics["batch_latency_ms_iqr"],
            "single_rows_evaluated": timing_metrics["single_rows_evaluated"],
            "single_repeats": timing_metrics["single_repeats"],
            "single_latency_ms_median": timing_metrics["single_latency_ms_median"],
            "single_latency_ms_iqr": timing_metrics["single_latency_ms_iqr"],
            "model_size_kb": timing_metrics["model_size_kb"],
            "cpu_platform": timing_metrics["cpu_platform"],
            "git_hash": git_hash,
            "timestamp_utc": now_iso,
            **versions,
        }

    # Atomic commit (updates both metrics_long.csv and timing_long.csv together when timed, or neither)
    persist_run_records_atomically(
        metrics_csv_path=runs_dir / "metrics_long.csv",
        metrics_record=metrics_record,
        timing_csv_path=(runs_dir / "timing_long.csv") if timing_record is not None else None,
        timing_record=timing_record,
    )

    return metrics_record, timing_record


def run_benchmark(
    exp_id: str,
    model_name: str,
    seed: int,
    versions: dict[str, str],
    git_hash: str,
) -> None:
    """Run ONE (experiment, model, seed) on FULL data and print wall-clock tuning & fit times."""
    print("=" * 70)
    print(" FULL-DATA RUNTIME BENCHMARK (no files written to results/runs/)")
    print("=" * 70)
    print(f"Target run:   {exp_id} | Model: {model_name.upper()} | Seed: {seed}")
    print(f"Param grid:   {json.dumps(get_param_grid(model_name))}")
    print(f"Git hash:     {git_hash}")
    print(f"Versions:     {json.dumps(versions)}")
    print(f"CPU platform: {get_cpu_platform_info()}\n")

    t0_load = time.perf_counter()
    df, y = load_data()
    load_seconds = time.perf_counter() - t0_load

    t0_split = time.perf_counter()
    prep = _split_and_slice_experiment(
        exp_id=exp_id,
        spec=EXPERIMENT_SPECS[exp_id],
        seed=seed,
        df=df,
        y=y,
        run_mode="full",
    )
    split_seconds = time.perf_counter() - t0_split

    inner_cv = get_inner_cv(
        is_grouped=(prep["split_type"] == "grouped"),
        seed=seed,
        n_splits=5,
    )

    best_estimator, best_params, best_cv_pr_auc, fit_timing = tune_and_fit(
        model_name=model_name,
        seed=seed,
        X_train=prep["X_train_np"],
        y_train=prep["y_train"],
        inner_cv=inner_cv,
        groups=prep["inner_groups"],
        return_timing=True,
    )

    t0_eval = time.perf_counter()
    y_test_proba = best_estimator.predict_proba(prep["X_test_np"])[:, 1]
    raw_metrics = compute_test_metrics(y_true=prep["y_test"], y_proba=y_test_proba, threshold=0.5)
    eval_seconds = time.perf_counter() - t0_eval

    t0_timing = time.perf_counter()
    timing_metrics = measure_inference_timing(
        model=best_estimator,
        X_test=prep["X_test_np"],
        n_warmup=3,
        n_batch_repeats=30,
        batch_size=1000,
        n_single_rows=200,
        n_single_warmup=3,
        n_single_repeats=5,
        seed=seed,
    )
    bench_timing_seconds = time.perf_counter() - t0_timing

    total_run_seconds = split_seconds + fit_timing["total_wall_seconds"] + eval_seconds + bench_timing_seconds

    print("\n--- BENCHMARK RESULTS (FULL 235,795 ROWS) ---")
    print(f"Dataset shape:              {df.shape[0]:,} rows (train={len(prep['train_idx']):,}, test={len(prep['test_idx']):,})")
    print(f"Best CV PR-AUC (train):     {best_cv_pr_auc:.4f} | Best params: {best_params}")
    print(f"Test F1 / PR-AUC:           {raw_metrics['f1']:.4f} / {raw_metrics['pr_auc']:.4f}")
    print(f"Data load + RegDomain:      {load_seconds:.2f}s")
    print(f"Split + slice:              {split_seconds:.2f}s")
    print(f"CV tuning wall time:        {fit_timing['tuning_wall_seconds']:.2f}s")
    print(f"Final refit wall time:      {fit_timing['refit_wall_seconds']:.2f}s")
    print(f"Total tune + refit time:    {fit_timing['total_wall_seconds']:.2f}s")
    print(f"Test eval time:             {eval_seconds:.2f}s")
    print(
        f"Inference timing bench:     {bench_timing_seconds:.2f}s "
        + f"(Batch1k={timing_metrics['batch_latency_ms_median']:.2f}ms, "
        + f"Single={timing_metrics['single_latency_ms_median']:.4f}ms)"
    )
    print(f"Total 1-run wall time:      {total_run_seconds:.2f}s ({total_run_seconds / 60.0:.2f} min)")
    print("Benchmark mode: no files written to results/runs/.")


def resolve_experiments(
    exp_arg: str,
    extra: bool = False,
    extended: bool = False,
) -> list[str]:
    """Resolve --experiments respecting minimal defaults, --extra, and --extended gates."""
    active_ablations = list(ABLATION_EXPERIMENTS) + (list(EXTRA_EXPERIMENTS) if extra else [])
    active_extended = list(EXTENDED_EXPERIMENTS) if extended else []
    active_all = list(CORE_EXPERIMENTS) + active_ablations + active_extended

    normalized = exp_arg.strip()
    lower = normalized.lower()
    if lower == "all":
        return active_all
    if lower == "core":
        return list(CORE_EXPERIMENTS)
    if lower == "ablations":
        return active_ablations
    if lower == "extended":
        if not extended:
            raise ValueError("Extended experiments are disabled by default; pass --extended to enable them.")
        return list(EXTENDED_EXPERIMENTS)

    resolved: list[str] = []
    for token in [t.strip() for t in normalized.split(",") if t.strip()]:
        tl = token.lower()
        if tl == "core":
            candidates = list(CORE_EXPERIMENTS)
        elif tl == "ablations":
            candidates = active_ablations
        elif tl == "extra":
            if not extra:
                raise ValueError("Extra experiments require --extra.")
            candidates = list(EXTRA_EXPERIMENTS)
        elif tl == "extended":
            if not extended:
                raise ValueError("Extended experiments require --extended.")
            candidates = list(EXTENDED_EXPERIMENTS)
        else:
            if token not in EXPERIMENT_SPECS:
                raise ValueError(
                    f"Unknown experiment ID: '{token}'. "
                    + f"Valid minimal IDs: {CORE_EXPERIMENTS + ABLATION_EXPERIMENTS}; "
                    + f"--extra IDs: {EXTRA_EXPERIMENTS}; --extended IDs: {EXTENDED_EXPERIMENTS}"
                )
            if token in EXTRA_EXPERIMENTS and not extra:
                raise ValueError(
                    f"Experiment '{token}' is gated behind --extra. Re-run with --extra to include it."
                )
            if token in EXTENDED_EXPERIMENTS and not extended:
                raise ValueError(
                    f"Experiment '{token}' is gated behind --extended (default off). "
                    + "Re-run with --extended to include it."
                )
            candidates = [token]
        for c in candidates:
            if c not in resolved:
                resolved.append(c)

    if not resolved:
        raise ValueError("No valid experiments resolved from --experiments")
    return resolved


def resolve_models(models_arg: str) -> list[str]:
    """Resolve --models CLI argument respecting config.ENABLE_HGB (default OFF)."""
    lower = models_arg.strip().lower()
    if lower == "all":
        models = ["lr", "rf"]
        if config.ENABLE_HGB:
            models.append("hgb")
        return models

    models = [m.strip().lower() for m in lower.split(",") if m.strip()]
    for m in models:
        if m not in {"lr", "rf", "hgb"}:
            raise ValueError(f"Unknown model '{m}'. Supported: lr, rf, hgb (when enabled in config.py)")
        if m == "hgb" and not config.ENABLE_HGB:
            raise RuntimeError(
                "HistGradientBoosting ('hgb') is disabled (config.ENABLE_HGB = False). "
                + "Set ENABLE_HGB = True in config.py to enable it."
            )
    if not models:
        raise ValueError("No valid models resolved from --models")
    return models


def resolve_experiment_seeds(exp_list: list[str], seeds_arg: str) -> dict[str, list[int]]:
    """Resolve per-experiment seeds.

    'auto' (default): Core experiments use config.SEEDS ([11,22,33,44,55]);
                      Ablations, --extra, and --extended use config.ABLATION_SEEDS ([11,22,33]).
    'all':            All selected experiments use config.SEEDS.
    Comma-separated:  Explicit validated subset of config.SEEDS applied to all selected experiments.
    """
    normalized = seeds_arg.strip().lower()
    if normalized == "auto":
        core_set = set(CORE_EXPERIMENTS)
        return {
            exp_id: (list(config.SEEDS) if exp_id in core_set else list(config.ABLATION_SEEDS))
            for exp_id in exp_list
        }
    if normalized == "all":
        explicit = list(config.SEEDS)
    else:
        explicit = [int(s.strip()) for s in seeds_arg.split(",") if s.strip()]
        if not explicit:
            raise ValueError("No valid seeds specified in --seeds")
        invalid = [s for s in explicit if s not in config.SEEDS]
        if invalid:
            raise ValueError(
                f"Seeds {invalid} are not in configured fixed seeds config.SEEDS={config.SEEDS}"
            )
    return {exp_id: list(explicit) for exp_id in exp_list}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phishing URL Detection Experiments (Minimal Paper Design)"
    )
    _ = parser.add_argument(
        "--experiments",
        type=str,
        default="all",
        help=(
            "Comma-separated experiment IDs, 'core', 'ablations', 'extended' (with --extended), or 'all'. "
            + f"Minimal core: {', '.join(CORE_EXPERIMENTS)}; "
            + f"Minimal ablations: {', '.join(ABLATION_EXPERIMENTS)}."
        ),
    )
    _ = parser.add_argument(
        "--extra",
        action="store_true",
        help=f"Include optional extra experiments: {', '.join(EXTRA_EXPERIMENTS)} (seeds {config.ABLATION_SEEDS})",
    )
    _ = parser.add_argument(
        "--extended",
        action="store_true",
        help=f"Enable extended experiments (default off): {', '.join(EXTENDED_EXPERIMENTS)}",
    )
    _ = parser.add_argument(
        "--seeds",
        type=str,
        default="auto",
        help=(
            f"Comma-separated subset of {config.SEEDS}, 'all', or 'auto' (default: "
            + f"core={config.SEEDS}, ablations/extra/extended={config.ABLATION_SEEDS})"
        ),
    )
    _ = parser.add_argument(
        "--models",
        type=str,
        default="all",
        help="Comma-separated models ('lr', 'rf', or 'all'; 'hgb' excluded unless config.ENABLE_HGB=True)",
    )
    _ = parser.add_argument(
        "--fast",
        action="store_true",
        help="Run on 10%% stratified-by-group subsample for smoke testing (writes ONLY to results/runs_fast/)",
    )
    _ = parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run ONE (experiment, model, seed) on full data and print wall-clock fit and tuning times without writing runs/",
    )
    _ = parser.add_argument(
        "--force",
        action="store_true",
        help="Delete existing rows for the requested (experiment_id, model, seed) targets before rerunning",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fast and args.benchmark:
        raise ValueError("--benchmark must run on full data and cannot be combined with --fast")

    git_hash = get_git_commit_hash()
    versions = config.get_runtime_versions()

    exp_list = resolve_experiments(args.experiments, extra=args.extra, extended=args.extended)
    exp_seeds_map = resolve_experiment_seeds(exp_list, args.seeds)

    if args.benchmark:
        if args.models.strip().lower() == "all":
            bench_model = "rf"
        else:
            bench_model = resolve_models(args.models)[0]
        bench_exp = exp_list[0]
        bench_seed = exp_seeds_map[bench_exp][0]
        run_benchmark(
            exp_id=bench_exp,
            model_name=bench_model,
            seed=bench_seed,
            versions=versions,
            git_hash=git_hash,
        )
        return

    models = resolve_models(args.models)
    run_mode = "fast" if args.fast else "full"
    runs_dir = config.get_runs_dir(fast=args.fast)
    runs_dir.mkdir(parents=True, exist_ok=True)

    if args.fast:
        print("=" * 70)
        print(" [WARNING] FAST MODE ENABLED")
        print(" Running on a 10% stratified-by-group smoke-test subsample.")
        print(f" Results will be saved ONLY to: {runs_dir}")
        print(" THESE RESULTS MUST NEVER BE USED IN THE RESEARCH PAPER.")
        print("=" * 70)
    else:
        assert "runs_fast" not in runs_dir.parts, f"Full mode cannot write to {runs_dir}"

    metrics_csv_path = runs_dir / "metrics_long.csv"
    timing_csv_path = runs_dir / "timing_long.csv"

    if args.force:
        target_keys = {
            (e, m, s)
            for e in exp_list
            for m in models
            for s in exp_seeds_map[e]
        }
        for csv_p in [metrics_csv_path, timing_csv_path]:
            if csv_p.exists() and csv_p.stat().st_size > 0:
                df_cur = pd.read_csv(csv_p)
                cur_exps: list[str] = df_cur["experiment_id"].astype(str).tolist()
                cur_models: list[str] = df_cur["model"].astype(str).tolist()
                cur_seeds: list[int] = df_cur["seed"].astype(int).tolist()
                keep_mask = [
                    (exp_val, model_val, seed_val) not in target_keys
                    for exp_val, model_val, seed_val in zip(cur_exps, cur_models, cur_seeds)
                ]
                df_kept = df_cur.loc[keep_mask].reset_index(drop=True)
                if len(df_kept) == 0:
                    csv_p.unlink()
                else:
                    tmp_p = csv_p.with_name(f".{csv_p.name}.{os.getpid()}.tmp")
                    _ = df_kept.to_csv(tmp_p, index=False)
                    os.replace(tmp_p, csv_p)
        first_seed = config.SEEDS[0]
        for e in exp_list:
            if first_seed in exp_seeds_map[e]:
                for m in models:
                    npz_p = runs_dir / f"probs_{e}_{m}.npz"
                    if npz_p.exists():
                        npz_p.unlink()
        existing_runs = load_existing_run_keys(metrics_csv_path, timing_csv_path)
    else:
        existing_runs = load_existing_run_keys(metrics_csv_path, timing_csv_path)

    cpu_platform = get_cpu_platform_info()
    meta_path = write_run_metadata(
        runs_dir=runs_dir,
        run_mode=run_mode,
        versions=versions,
        git_hash=git_hash,
        cpu_platform=cpu_platform,
        exp_list=exp_list,
        models=models,
        exp_seeds_map=exp_seeds_map,
        extra=args.extra,
        extended=args.extended,
    )

    timing_seeds_set = set(config.TIMING_SEEDS)
    param_grids = {m: get_param_grid(m) for m in models}

    print("\n--- EXPERIMENT RUN CONFIGURATION ---")
    print(f"Run Mode:     {run_mode.upper()}")
    print(f"Git Hash:     {git_hash}")
    print(f"Versions:     {json.dumps(versions)}")
    print(f"Param Grids:  {json.dumps(param_grids)}")
    print(f"Metadata:     {meta_path}")
    print(f"Experiments:  {exp_list}")
    print(f"Models:       {models}")
    print(f"Exp Seeds:    {exp_seeds_map}")
    print(f"Timing Seeds: {sorted(timing_seeds_set)} (fixed-seed random test sample)")
    print(f"Extra Flag:   {args.extra} | Extended Flag: {args.extended}")
    print(f"HGB Enabled:  {config.ENABLE_HGB}")
    print(f"Output Dir:   {runs_dir}")
    print(f"Existing completed runs: {len(existing_runs)}\n")

    print("Loading PhiUSIIL dataset...")
    df, y = load_data()
    print(f"Dataset loaded: {df.shape[0]:,} rows, positive class share: {y.mean():.4f}")

    if args.fast:
        print("Subsampling 10% stratified-by-group (RegDomain) for smoke testing...")
        df, y = get_fast_subsample(df, y, group_col="RegDomain", seed=42, n_splits=10)
        print(f"Fast subsample ready: {df.shape[0]:,} rows, positive class share: {y.mean():.4f}\n")
    else:
        assert df.shape[0] == config.EXPECTED_FULL_ROWS, (
            f"Expected {config.EXPECTED_FULL_ROWS} rows in full mode, got {df.shape[0]}"
        )

    total_runs = sum(len(exp_seeds_map[e]) for e in exp_list) * len(models)
    current_run = 0

    for exp_id in exp_list:
        spec = EXPERIMENT_SPECS[exp_id]
        exp_seeds = exp_seeds_map[exp_id]

        for model_name in models:
            for seed in exp_seeds:
                current_run += 1
                run_key = (exp_id, model_name, seed)

                if run_key in existing_runs:
                    print(
                        f"[{current_run}/{total_runs}] Skipping {exp_id} | Model: {model_name.upper()} | "
                        + f"Seed: {seed} (already in metrics_long.csv)"
                    )
                    continue

                print(f"[{current_run}/{total_runs}] Running {exp_id} | Model: {model_name.upper()} | Seed: {seed}...")

                m_rec, t_rec = run_single_experiment(
                    exp_id=exp_id,
                    spec=spec,
                    model_name=model_name,
                    seed=seed,
                    df=df,
                    y=y,
                    runs_dir=runs_dir,
                    git_hash=git_hash,
                    versions=versions,
                    run_mode=run_mode,
                    timing_seeds=timing_seeds_set,
                )

                existing_runs.add(run_key)

                timing_str = (
                    f" | Batch1k: {t_rec['batch_latency_ms_median']:.1f}ms (IQR {t_rec['batch_latency_ms_iqr']:.1f}ms)"
                    + f" | Single: {t_rec['single_latency_ms_median']:.3f}ms (IQR {t_rec['single_latency_ms_iqr']:.3f}ms)"
                    + f" | Size: {t_rec['model_size_kb']:.1f}KB"
                    if t_rec is not None
                    else " | Timing: skipped (seed not in TIMING_SEEDS)"
                )
                print(
                    f"    Done in {m_rec['fit_time_seconds']:.1f}s fit, {m_rec['test_eval_time_seconds']:.2f}s eval"
                    + f" | F1: {m_rec['f1']:.4f} | PR-AUC: {m_rec['pr_auc']:.4f}"
                    + f" | ROC-AUC: {m_rec['roc_auc']:.4f} | MissedPhish: {m_rec['missed_phishing_rate']:.4f}"
                    + timing_str
                )

    assert_unique_run_keys(metrics_csv_path)
    if timing_csv_path.exists() and timing_csv_path.stat().st_size > 0:
        assert_unique_run_keys(timing_csv_path)

    print("\n" + "=" * 70)
    print("All requested experiments completed!")
    print(f"Metadata saved to: {meta_path}")
    print(f"Metrics saved to:  {metrics_csv_path}")
    if timing_csv_path.exists():
        print(f"Timing saved to:   {timing_csv_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
