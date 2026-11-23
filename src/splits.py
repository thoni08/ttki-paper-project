"""Train-validation-test split strategies.

Implements:
1. Random split: Stratified train_test_split (TEST_SIZE).
2. Grouped split: StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed), first fold as test.
3. Assertions for zero group overlap and reporting of train/test class ratios.
4. Calculation of domain_overlap_share and regdomain_overlap_share for every run.
5. Inner 5-fold CV for hyperparameter tuning on train only.
6. 10% stratified-by-group subsample generator for fast smoke tests.
"""

import config
import pandas as pd
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)


def get_random_split(
    df: pd.DataFrame,
    y: pd.Series,
    seed: int,
    test_size: float = config.TEST_SIZE,
) -> tuple[pd.Index, pd.Index, float, float]:
    """Perform stratified random split returning (train_idx, test_idx, train_ratio, test_ratio)."""
    train_idx_raw, test_idx_raw = train_test_split(
        df.index,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
    train_idx = pd.Index(train_idx_raw)
    test_idx = pd.Index(test_idx_raw)
    train_ratio = float(y.loc[train_idx].mean())
    test_ratio = float(y.loc[test_idx].mean())
    return train_idx, test_idx, train_ratio, test_ratio


def get_grouped_split(
    df: pd.DataFrame,
    y: pd.Series,
    group_col: str,
    seed: int,
    n_splits: int = 4,
) -> tuple[pd.Index, pd.Index, float, float]:
    """Perform grouped split via StratifiedGroupKFold(n_splits=4), using first fold as test.

    Returns:
        (train_idx, test_idx, train_phishing_ratio, test_phishing_ratio)
    """
    if group_col not in df.columns:
        raise KeyError(f"Grouping column '{group_col}' not found in dataframe")

    groups = df[group_col]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_pos, test_pos = next(sgkf.split(df, y, groups=groups))

    train_idx = df.index[train_pos]
    test_idx = df.index[test_pos]

    # Strict assertion: Zero group overlap between train and test
    train_groups = set(df.loc[train_idx, group_col])
    test_groups = set(df.loc[test_idx, group_col])
    overlap = train_groups.intersection(test_groups)
    assert len(overlap) == 0, (
        f"Domain leakage error! {len(overlap)} overlapping groups found in '{group_col}'"
    )

    train_ratio = float(y.loc[train_idx].mean())
    test_ratio = float(y.loc[test_idx].mean())

    return train_idx, test_idx, train_ratio, test_ratio


def compute_overlap_metrics(
    df: pd.DataFrame,
    train_idx: pd.Index,
    test_idx: pd.Index,
) -> dict[str, float]:
    """Record domain_overlap_share and regdomain_overlap_share for any split.

    Defined as the share of test rows whose group value also appears in train.
    """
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
    else:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def get_fast_subsample(
    df: pd.DataFrame,
    y: pd.Series,
    group_col: str = "RegDomain",
    seed: int = 42,
    n_splits: int = 10,
) -> tuple[pd.DataFrame, pd.Series]:
    """Sample an exact ~10% slice stratified-by-group for fast smoke tests only."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, sample_pos = next(sgkf.split(df, y, groups=df[group_col]))
    sub_df = df.iloc[sample_pos].copy().reset_index(drop=True)
    sub_y = y.iloc[sample_pos].copy().reset_index(drop=True)
    return sub_df, sub_y
