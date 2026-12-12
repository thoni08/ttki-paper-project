"""Train-validation-test split strategies.

Implements:
1. Random split: Stratified train_test_split (75/25).
2. Grouped split: StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed), first fold as test.
3. Zero group-overlap assertion and train/test phishing share reporting.
4. Calculation of exact Domain and RegDomain overlap shares for every split.
5. Inner 5-fold CV splitter for hyperparameter tuning on train only.
"""

import pandas as pd
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)

import config


def get_random_split(
    df: pd.DataFrame,
    y: pd.Series,
    seed: int,
    test_size: float = config.TEST_SIZE,
) -> tuple[pd.Index, pd.Index, float, float]:
    """Perform stratified random split returning (train_idx, test_idx, train_share, test_share)."""
    train_idx_raw, test_idx_raw = train_test_split(
        df.index,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
    train_idx = pd.Index(train_idx_raw)
    test_idx = pd.Index(test_idx_raw)
    train_share = float(y.loc[train_idx].mean())
    test_share = float(y.loc[test_idx].mean())
    return train_idx, test_idx, train_share, test_share


def get_grouped_split(
    df: pd.DataFrame,
    y: pd.Series,
    group_col: str,
    seed: int,
    n_splits: int = 4,
) -> tuple[pd.Index, pd.Index, float, float]:
    """Perform grouped split via StratifiedGroupKFold(n_splits=4), using the first fold as test.

    Returns:
        (train_idx, test_idx, train_phishing_share, test_phishing_share)
    """
    if group_col not in df.columns:
        raise KeyError(f"Grouping column '{group_col}' not found in dataframe")

    groups = df[group_col]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_pos, test_pos = next(sgkf.split(df, y, groups=groups))

    train_idx = df.index[train_pos]
    test_idx = df.index[test_pos]

    # Assert zero group overlap between train and test
    train_groups = set(df.loc[train_idx, group_col])
    test_groups = set(df.loc[test_idx, group_col])
    overlap = train_groups.intersection(test_groups)
    assert len(overlap) == 0, (
        f"Domain leakage error! {len(overlap)} overlapping groups found in '{group_col}'"
    )

    train_share = float(y.loc[train_idx].mean())
    test_share = float(y.loc[test_idx].mean())
    return train_idx, test_idx, train_share, test_share


def compute_overlap_metrics(
    df: pd.DataFrame,
    train_idx: pd.Index,
    test_idx: pd.Index,
) -> dict[str, float]:
    """Compute share of test rows whose Domain or RegDomain also appears in train."""
    train_domains = set(df.loc[train_idx, "Domain"])
    test_domains = df.loc[test_idx, "Domain"]
    domain_overlap_share = float(test_domains.isin(train_domains).mean())

    train_regdomains = set(df.loc[train_idx, "RegDomain"])
    test_regdomains = df.loc[test_idx, "RegDomain"]
    regdomain_overlap_share = float(test_regdomains.isin(train_regdomains).mean())

    return {
        "domain_overlap_share": domain_overlap_share,
        "regdomain_overlap_share": regdomain_overlap_share,
    }


def get_inner_cv(
    is_grouped: bool,
    seed: int,
    n_splits: int = 5,
) -> StratifiedGroupKFold | StratifiedKFold:
    """Return inner CV splitter for hyperparameter tuning on train only."""
    if is_grouped:
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
