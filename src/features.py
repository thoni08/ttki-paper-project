"""Feature extraction and column subset utilities.

Provides functions to select feature subsets (URL-only, Lexical, Derived, Page, All,
and Ablation subsets) and enforces strict safety assertions preventing banned metadata
columns from leaking into feature matrices.
"""

from typing import Literal

import config
import pandas as pd

FeatureSubset = Literal[
    "lex",
    "derived",
    "page",
    "url",
    "all",
    "lex_noHTTPS",
    "ladder_lex_derived",
    "ladder_lex_page",
    "all_noUSI",
    "all_noTLDprob",
    "only_USI",
    "only_TLDprob",
    "only_HTTPS",
]

_VALID_SUBSETS = [
    "lex",
    "derived",
    "page",
    "url",
    "all",
    "lex_noHTTPS",
    "ladder_lex_derived",
    "ladder_lex_page",
    "all_noUSI",
    "all_noTLDprob",
    "only_USI",
    "only_TLDprob",
    "only_HTTPS",
]


def get_feature_names(subset: str = "all") -> list[str]:
    """Return the list of feature column names for a given subset."""
    if subset == "lex":
        features = list(config.FEATURES_LEX)
    elif subset == "derived":
        features = list(config.FEATURES_DERIVED)
    elif subset == "page":
        features = list(config.FEATURES_PAGE)
    elif subset == "url":
        features = list(config.FEATURES_URL)
    elif subset == "all":
        features = list(config.FEATURES_ALL)
    elif subset in ["lex_noHTTPS", "lex_no_https"]:
        features = [col for col in config.FEATURES_LEX if col != "IsHTTPS"]
    elif subset in ["ladder_lex_derived", "lex_derived"]:
        features = list(config.FEATURES_LEX) + list(config.FEATURES_DERIVED)
    elif subset in ["ladder_lex_page", "lex_page"]:
        features = list(config.FEATURES_LEX) + list(config.FEATURES_PAGE)
    elif subset in ["all_noUSI", "all_no_usi"]:
        features = [col for col in config.FEATURES_ALL if col != "URLSimilarityIndex"]
    elif subset in ["all_noTLDprob", "all_no_tldprob"]:
        features = [col for col in config.FEATURES_ALL if col != "TLDLegitimateProb"]
    elif subset in ["only_USI", "only_usi"]:
        features = ["URLSimilarityIndex"]
    elif subset in ["only_TLDprob", "only_tldprob"]:
        features = ["TLDLegitimateProb"]
    elif subset in ["only_HTTPS", "only_https"]:
        features = ["IsHTTPS"]
    else:
        raise ValueError(
            f"Unknown feature subset: '{subset}'. Must be one of: {_VALID_SUBSETS}"
        )

    # Enforce strict prohibition on banned columns
    assert not any(col in features for col in config.BANNED_COLUMNS), (
        f"Security violation: Banned columns detected in feature subset '{subset}'"
    )
    return features


def select_features(df: pd.DataFrame, subset: str = "all") -> pd.DataFrame:
    """Return DataFrame containing only the selected feature columns."""
    cols = get_feature_names(subset)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"DataFrame is missing required feature columns for subset '{subset}': {missing}")
    return pd.DataFrame(df[cols].copy())
