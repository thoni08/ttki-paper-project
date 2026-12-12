"""Model pipelines, hyperparameter search grids, and inner CV tuning.

Protocol enforced:
1. All preprocessing lives inside an sklearn Pipeline fit on train only.
2. Class imbalance is handled via class_weight (no SMOTE).
3. Fixed random seeds are passed to models and splitters.
4. Model selection optimizes phishing PR-AUC (average_precision) via inner 5-fold CV.
5. The selected configuration is refit on full train only, never touching test data.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def get_model_pipeline(model_name: str, seed: int) -> Pipeline:
    """Return sklearn Pipeline with classifier and preprocessing for 'lr' or 'rf'."""
    name = model_name.lower()

    if name == "lr":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=seed,
                solver="lbfgs",
            )),
        ])

    if name == "rf":
        return Pipeline([
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=1,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            )),
        ])

    raise ValueError(f"Unknown model name: '{model_name}'. Supported: ['lr', 'rf']")


def get_param_grid(model_name: str) -> dict[str, list[int | float | None]]:
    """Return hyperparameter search grid for inner 5-fold CV tuning."""
    name = model_name.lower()

    if name == "lr":
        return {
            "classifier__C": [0.1, 1.0, 10.0],
        }

    if name == "rf":
        return {
            "classifier__max_depth": [None, 20],
            "classifier__min_samples_leaf": [1],
        }

    raise ValueError(f"Unknown model name: '{model_name}'. Supported: ['lr', 'rf']")


def tune_and_fit(
    model_name: str,
    seed: int,
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    inner_cv: StratifiedKFold | StratifiedGroupKFold | int,
    groups: pd.Series | np.ndarray | None = None,
    grid_jobs: int | None = None,
) -> tuple[Pipeline, dict[str, object], float]:
    """Perform inner 5-fold CV on train only, optimize phishing PR-AUC, and refit on full train."""
    pipeline = get_model_pipeline(model_name, seed)
    param_grid = get_param_grid(model_name)

    # Limit outer grid concurrency for RF because each forest already uses n_jobs=-1
    if grid_jobs is None:
        grid_jobs = 2 if model_name.lower() == "rf" else -1

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=inner_cv,
        scoring="average_precision",
        refit=True,
        n_jobs=grid_jobs,
        verbose=0,
    )

    if groups is not None:
        _ = grid_search.fit(X_train, y_train, groups=groups)
    else:
        _ = grid_search.fit(X_train, y_train)

    best_estimator: Pipeline = grid_search.best_estimator_
    best_params: dict[str, object] = dict(grid_search.best_params_)
    best_cv_score = float(grid_search.best_score_)

    return best_estimator, best_params, best_cv_score
