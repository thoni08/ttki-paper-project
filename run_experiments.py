"""Experiment runner for Phishing URL Detection on the PhiUSIIL dataset.

Core experiments (models: lr, rf; default seeds: 11, 22, 33, 44, 55):
- BASE_rand_all:  Scenario A — Random stratified split (75/25), ALL features (50)
- B_rand_lex:     Scenario B — Random stratified split (75/25), LEX features (18)
- C2_grp_lex_reg: Scenario C2 — RegDomain-grouped split (eTLD+1), LEX features (18)
- A_grp_all_reg:  Scenario A-grp — RegDomain-grouped split (eTLD+1), ALL features (50)

Ablation experiments (models: lr, rf; default seeds: 11, 22, 33):
- ABL_lex_noHTTPS: LEX minus IsHTTPS (17), RegDomain-grouped
- ABL_only_USI:    URLSimilarityIndex only (1), RegDomain-grouped

Protocol invariants:
- Outputs strictly to results/runs/ and asserts train_size + test_size == 235,795.
- Hyperparameter tuning uses inner 5-fold CV on train only, optimizing phishing PR-AUC.
- Inference timing runs on fixed-seed random test samples (pre-extracted NumPy arrays,
  RF n_jobs=1, feature extraction excluded) for seeds [11, 22, 33].
- Per-run atomic CSV persistence with (experiment_id, model, seed) uniqueness checks.
- Provenance metadata (package versions, git_hash, param grids) logged to run_metadata.json.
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

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import config
from src.data import load_data
from src.features import get_feature_names
from src.metrics import (
    assert_unique_run_keys,
    compute_test_metrics,
    persist_run_records_atomically,
    save_test_probabilities,
)
from src.models import get_param_grid, tune_and_fit
from src.splits import (
    compute_overlap_metrics,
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


EXPERIMENT_SPECS: dict[str, ExperimentSpec] = {
    # Core 2x2 experiments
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
    # Ablation experiments (RegDomain-grouped)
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
SUPPORTED_MODELS = ["lr", "rf"]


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
    """Read completed (experiment_id, model, seed) keys from metrics_long.csv and verify uniqueness."""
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
    versions: dict[str, str],
    git_hash: str,
    cpu_platform: str,
    exp_list: list[str],
    models: list[str],
    exp_seeds_map: dict[str, list[int]],
) -> Path:
    """Atomically write provenance metadata and tuning grids to results/runs/run_metadata.json."""
    meta_path = config.RUN_METADATA_PATH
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
        "run_mode": "full",
        "git_hash": git_hash,
        "experiments": exp_list,
        "models": models,
        "seeds": all_seeds_union,
        "experiment_seeds": exp_seeds_map,
        "param_grids": param_grids,
        "inner_cv_folds": 5,
        "timing_seeds": list(config.TIMING_SEEDS),
        "timing_row_selection": "fixed_seed_random_sample_without_replacement",
        **versions,
    }
    invocations.append(current_invocation)

    payload: dict[str, object] = {
        **versions,
        "git_hash": git_hash,
        "timestamp_utc": now_iso,
        "run_mode": "full",
        "expected_full_rows": int(config.EXPECTED_FULL_ROWS),
        "core_seeds": list(config.SEEDS),
        "ablation_seeds": list(config.ABLATION_SEEDS),
        "timing_seeds": list(config.TIMING_SEEDS),
        "timing_row_selection": "fixed_seed_random_sample_without_replacement",
        "inner_cv_folds": 5,
        "param_grids": param_grids,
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
) -> _PreparedExperiment:
    """Validate feature set, perform split, verify full-row invariant, and prepare NumPy arrays."""
    split_type = spec["split_type"]
    group_col = spec["group_col"]
    feature_set = spec["feature_set"]
    expected_n_features = spec["expected_n_features"]

    feature_cols = get_feature_names(feature_set)
    assert len(feature_cols) == expected_n_features, (
        f"Feature count mismatch for {exp_id}: expected {expected_n_features}, got {len(feature_cols)}"
    )
    assert not any(col in feature_cols for col in config.BANNED_COLUMNS), (
        f"Banned columns found in feature set for {exp_id}"
    )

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

    assert len(train_idx) + len(test_idx) == config.EXPECTED_FULL_ROWS, (
        f"Full-dataset row count invariant failed for {exp_id}/seed={seed}: "
        + f"train_size + test_size = {len(train_idx) + len(test_idx)} != {config.EXPECTED_FULL_ROWS}"
    )

    overlap_metrics = compute_overlap_metrics(df, train_idx, test_idx)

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
    git_hash: str,
    versions: dict[str, str],
    timing_seeds: set[int],
) -> tuple[dict[str, int | float | str], dict[str, int | float | str] | None]:
    """Execute tuning, refitting, single-test evaluation, timing, and atomic persistence."""
    prep = _split_and_slice_experiment(
        exp_id=exp_id,
        spec=spec,
        seed=seed,
        df=df,
        y=y,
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

    # Evaluate on the held-out test set exactly once
    t0_eval = time.perf_counter()
    y_test_proba = best_estimator.predict_proba(prep["X_test_np"])[:, 1]
    eval_duration_s = time.perf_counter() - t0_eval

    test_metrics = compute_test_metrics(y_true=prep["y_test"], y_proba=y_test_proba, threshold=0.5)

    # Save test probabilities atomically for seed 11 (used for illustrative PR curves)
    if seed == config.SEEDS[0]:
        probs_file = config.RUNS_DIR / f"probs_{exp_id}_{model_name}.npz"
        y_test_pred = (y_test_proba >= 0.5).astype(int)
        save_test_probabilities(probs_file, y_test=prep["y_test"], y_proba=y_test_proba, y_pred=y_test_pred)

    # Measure inference timing for configured timing seeds (11, 22, 33)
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

    metrics_record: dict[str, int | float | str] = {
        "experiment_id": exp_id,
        "model": model_name,
        "seed": seed,
        "split_type": prep["split_type"],
        "group_col": str(prep["group_col"]),
        "feature_set": prep["feature_set"],
        "n_features": n_features,
        "train_size": len(prep["train_idx"]),
        "test_size": len(prep["test_idx"]),
        "train_phishing_share": prep["train_share"],
        "test_phishing_share": prep["test_share"],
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

    persist_run_records_atomically(
        metrics_csv_path=config.RUNS_DIR / "metrics_long.csv",
        metrics_record=metrics_record,
        timing_csv_path=(config.RUNS_DIR / "timing_long.csv") if timing_record is not None else None,
        timing_record=timing_record,
    )

    return metrics_record, timing_record


def resolve_experiments(exp_arg: str) -> list[str]:
    """Resolve --experiments into an ordered list of validated experiment IDs."""
    normalized = exp_arg.strip()
    lower = normalized.lower()
    if lower == "all":
        return list(CORE_EXPERIMENTS) + list(ABLATION_EXPERIMENTS)
    if lower == "core":
        return list(CORE_EXPERIMENTS)
    if lower == "ablations":
        return list(ABLATION_EXPERIMENTS)

    resolved: list[str] = []
    for token in [t.strip() for t in normalized.split(",") if t.strip()]:
        tl = token.lower()
        if tl == "core":
            candidates = list(CORE_EXPERIMENTS)
        elif tl == "ablations":
            candidates = list(ABLATION_EXPERIMENTS)
        else:
            if token not in EXPERIMENT_SPECS:
                raise ValueError(
                    f"Unknown experiment ID: '{token}'. Valid IDs: {list(EXPERIMENT_SPECS)}"
                )
            candidates = [token]
        for c in candidates:
            if c not in resolved:
                resolved.append(c)

    if not resolved:
        raise ValueError("No valid experiments resolved from --experiments")
    return resolved


def resolve_models(models_arg: str) -> list[str]:
    """Resolve --models CLI argument into a validated subset of ['lr', 'rf']."""
    lower = models_arg.strip().lower()
    if lower == "all":
        return list(SUPPORTED_MODELS)

    models = [m.strip().lower() for m in lower.split(",") if m.strip()]
    for m in models:
        if m not in SUPPORTED_MODELS:
            raise ValueError(f"Unknown model '{m}'. Supported: {SUPPORTED_MODELS}")
    if not models:
        raise ValueError("No valid models resolved from --models")
    return models


def resolve_experiment_seeds(exp_list: list[str], seeds_arg: str) -> dict[str, list[int]]:
    """Resolve per-experiment seeds ('auto', 'all', or comma-separated subset of config.SEEDS)."""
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
        description="Run Phishing URL Detection Experiments on the PhiUSIIL Dataset"
    )
    _ = parser.add_argument(
        "--experiments",
        type=str,
        default="all",
        help=(
            "Comma-separated experiment IDs, 'core', 'ablations', or 'all'. "
            + f"Core: {', '.join(CORE_EXPERIMENTS)}; "
            + f"Ablations: {', '.join(ABLATION_EXPERIMENTS)}."
        ),
    )
    _ = parser.add_argument(
        "--seeds",
        type=str,
        default="auto",
        help=(
            f"Comma-separated subset of {config.SEEDS}, 'all', or 'auto' (default: "
            + f"core={config.SEEDS}, ablations={config.ABLATION_SEEDS})"
        ),
    )
    _ = parser.add_argument(
        "--models",
        type=str,
        default="all",
        help="Comma-separated models ('lr', 'rf', or 'all')",
    )
    _ = parser.add_argument(
        "--force",
        action="store_true",
        help="Delete existing rows for the requested (experiment_id, model, seed) targets before rerunning",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    git_hash = get_git_commit_hash()
    versions = config.get_runtime_versions()

    exp_list = resolve_experiments(args.experiments)
    exp_seeds_map = resolve_experiment_seeds(exp_list, args.seeds)
    models = resolve_models(args.models)

    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_csv_path = config.RUNS_DIR / "metrics_long.csv"
    timing_csv_path = config.RUNS_DIR / "timing_long.csv"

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
                    npz_p = config.RUNS_DIR / f"probs_{e}_{m}.npz"
                    if npz_p.exists():
                        npz_p.unlink()

    existing_runs = load_existing_run_keys(metrics_csv_path, timing_csv_path)

    cpu_platform = get_cpu_platform_info()
    meta_path = write_run_metadata(
        versions=versions,
        git_hash=git_hash,
        cpu_platform=cpu_platform,
        exp_list=exp_list,
        models=models,
        exp_seeds_map=exp_seeds_map,
    )

    timing_seeds_set = set(config.TIMING_SEEDS)
    param_grids = {m: get_param_grid(m) for m in models}

    print("\n--- EXPERIMENT RUN CONFIGURATION ---")
    print(f"Git Hash:     {git_hash}")
    print(f"Versions:     {json.dumps(versions)}")
    print(f"Param Grids:  {json.dumps(param_grids)}")
    print(f"Metadata:     {config.rel_path(meta_path)}")
    print(f"Experiments:  {exp_list}")
    print(f"Models:       {models}")
    print(f"Exp Seeds:    {exp_seeds_map}")
    print(f"Timing Seeds: {sorted(timing_seeds_set)} (fixed-seed random test sample)")
    print(f"Output Dir:   {config.rel_path(config.RUNS_DIR)}")
    print(f"Existing completed runs: {len(existing_runs)}\n")

    print("Loading PhiUSIIL dataset...")
    df, y = load_data()
    print(f"Dataset loaded: {df.shape[0]:,} rows, positive class share: {y.mean():.4f}")

    assert df.shape[0] == config.EXPECTED_FULL_ROWS, (
        f"Expected {config.EXPECTED_FULL_ROWS} rows, got {df.shape[0]}"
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
                    git_hash=git_hash,
                    versions=versions,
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
    print(f"Metadata saved to: {config.rel_path(meta_path)}")
    print(f"Metrics saved to:  {config.rel_path(metrics_csv_path)}")
    if timing_csv_path.exists():
        print(f"Timing saved to:   {config.rel_path(timing_csv_path)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
