"""Model pipelines, hyperparameter search grids, and inner CV tuning.

Rules enforced:
1. All preprocessing lives inside an sklearn Pipeline fit on train only.
2. No SMOTE; class_weight="balanced" or "balanced_subsample".
3. Fixed random seeds passed to models and splitters.
4. Selection metric: PR-AUC of phishing class (average_precision).
5. Refit on full train only, never touching test data.
6. Configurable model list (LR, RF, and optional HistGradientBoosting).
"""

from typing import Dict, Any, Tuple, Optional, Literal
import time
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV

import config

ModelName = Literal["lr", "rf", "hgb", "logistic_regression", "random_forest", "hist_gradient_boosting"]


def get_model_pipeline(model_name: str, seed: int) -> Pipeline:
    """Return sklearn Pipeline with classifier and appropriate preprocessing."""
    normalized_name = model_name.lower().replace("-", "_")

    if normalized_name in ["lr", "logistic_regression"]:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=seed,
                solver="lbfgs",
            )),
        ])

    elif normalized_name in ["rf", "random_forest"]:
        return Pipeline([
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            )),
        ])

    elif normalized_name in ["hgb", "hist_gradient_boosting"]:
        if not config.ENABLE_HGB:
            raise RuntimeError(
                "HistGradientBoosting is disabled (config.ENABLE_HGB=False). "
                "Set ENABLE_HGB = True in config.py to enable it."
            )
        return Pipeline([
            ("classifier", HistGradientBoostingClassifier(
                class_weight="balanced",
                random_state=seed,
            )),
        ])

    else:
        raise ValueError(f"Unknown model name: '{model_name}'. Supported: ['lr', 'rf', 'hgb']")


def get_param_grid(model_name: str) -> Dict[str, list]:
    """Return small hyperparameter grid for inner 5-fold CV tuning."""
    normalized_name = model_name.lower().replace("-", "_")

    if normalized_name in ["lr", "logistic_regression"]:
        return {
            "classifier__C": [0.1, 1.0, 10.0],
        }

    elif normalized_name in ["rf", "random_forest"]:
        return {
            "classifier__max_depth": [None, 20],
            "classifier__min_samples_leaf": [1, 5],
        }

    elif normalized_name in ["hgb", "hist_gradient_boosting"]:
        return {
            "classifier__max_iter": [100, 200],
            "classifier__learning_rate": [0.05, 0.1],
        }

    else:
        raise ValueError(f"Unknown model name: '{model_name}'")


def tune_and_fit(
    model_name: str,
    seed: int,
    X_train,
    y_train,
    inner_cv,
    groups: Optional[Any] = None,
    grid_jobs: Optional[int] = None,
    return_timing: bool = False,
):
    """Perform inner 5-fold CV on train only, optimize PR-AUC, and refit on full train.

    Returns:
        (best_estimator, best_params, best_cv_score) or
        (best_estimator, best_params, best_cv_score, timing_breakdown) when return_timing=True.
    """
    pipeline = get_model_pipeline(model_name, seed)
    param_grid = get_param_grid(model_name)

    # Determine concurrency:
    # If RF (which already runs n_jobs=-1 for 200 trees), run folds sequentially or with small n_jobs
    if grid_jobs is None:
        normalized_name = model_name.lower().replace("-", "_")
        if normalized_name in ["rf", "random_forest"]:
            grid_jobs = 2
        else:
            grid_jobs = -1

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=inner_cv,
        scoring="average_precision",  # PR-AUC for phishing (y=1)
        refit=True,                   # Automatically refits best estimator on full train
        n_jobs=grid_jobs,
        verbose=0,
    )

    t0 = time.perf_counter()
    if groups is not None:
        grid_search.fit(X_train, y_train, groups=groups)
    else:
        grid_search.fit(X_train, y_train)
    total_wall_seconds = float(time.perf_counter() - t0)

    best_estimator = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_cv_score = float(grid_search.best_score_)

    if return_timing:
        refit_seconds = float(getattr(grid_search, "refit_time_", 0.0))
        tuning_seconds = max(0.0, total_wall_seconds - refit_seconds)
        timing_breakdown = {
            "total_wall_seconds": total_wall_seconds,
            "tuning_wall_seconds": tuning_seconds,
            "refit_wall_seconds": refit_seconds,
        }
        return best_estimator, best_params, best_cv_score, timing_breakdown

    return best_estimator, best_params, best_cv_score
