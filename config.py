"""Configuration module for Phishing URL Detection experiments.

Centralizes paths, random seeds, split parameters, feature definitions,
and results directory paths. Follows strict reproducibility and environment rules.
"""

import os
import sys
from pathlib import Path
from typing import Dict

# Repository root directory
REPO_DIR = Path(__file__).resolve().parent

# Candidate locations for dataset CSV (local, Colab, Kaggle)
_DEFAULT_CSV = Path("./PhiUSIIL_Phishing_URL_Dataset.csv")

DATA_CSV_PATH = _DEFAULT_CSV

# Reproducibility seeds, split parameters & dataset expectations
SEEDS = [11, 22, 33, 44, 55]
TIMING_SEEDS = [11, 22, 33]
TEST_SIZE = 0.25
EXPECTED_FULL_ROWS = 235795

# Prevalence-matching configuration for test set evaluation
PM_TARGET_PHISHING_SHARE = 0.30
PM_REPEATS = 20

# Optional classifier flag (excluded unless explicitly enabled here)
ENABLE_HGB = False

# Banned columns: never use as features
BANNED_COLUMNS = [
    "FILENAME",
    "URL",
    "Domain",
    "TLD",
    "Title",
    "label",
    "RegDomain",
]

# Non-feature grouping columns
GROUPING_COLUMNS = [
    "Domain",
    "RegDomain",
]

# Feature Groups (Keep dataset spellings, e.g. 'Degits', 'Spacial')
# Lexical URL features (18)
FEATURES_LEX = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
]

# Derived features (4)
FEATURES_DERIVED = [
    "URLSimilarityIndex",
    "CharContinuationRate",
    "TLDLegitimateProb",
    "URLCharProb",
]

# Page-content features (28)
FEATURES_PAGE = [
    "LineOfCode",
    "LargestLineLength",
    "HasTitle",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",
    "HasFavicon",
    "Robots",
    "IsResponsive",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
    "HasDescription",
    "NoOfPopup",
    "NoOfiFrame",
    "HasExternalFormSubmit",
    "HasSocialNet",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasPasswordField",
    "Bank",
    "Pay",
    "Crypto",
    "HasCopyrightInfo",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "NoOfSelfRef",
    "NoOfEmptyRef",
    "NoOfExternalRef",
]

# URL-only feature subset (LEX + DERIVED = 22)
FEATURES_URL = FEATURES_LEX + FEATURES_DERIVED

# All 50 numeric features
FEATURES_ALL = FEATURES_LEX + FEATURES_DERIVED + FEATURES_PAGE

# Assert counts
assert len(FEATURES_LEX) == 18, f"Expected 18 LEX features, got {len(FEATURES_LEX)}"
assert len(FEATURES_DERIVED) == 4, f"Expected 4 DERIVED features, got {len(FEATURES_DERIVED)}"
assert len(FEATURES_PAGE) == 28, f"Expected 28 PAGE features, got {len(FEATURES_PAGE)}"
assert len(FEATURES_URL) == 22, f"Expected 22 URL-only features, got {len(FEATURES_URL)}"
assert len(FEATURES_ALL) == 50, f"Expected 50 ALL features, got {len(FEATURES_ALL)}"
assert not any(col in FEATURES_ALL for col in BANNED_COLUMNS), "Banned column found in feature list!"

# Results directory structure (all paths derived strictly from config.py)
RESULTS_DIR = REPO_DIR / "results"
AUDIT_DIR = RESULTS_DIR / "audit"
RUNS_DIR = RESULTS_DIR / "runs"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
SUMMARY_PATH = RESULTS_DIR / "summary.md"

# Isolated --fast smoke-test output paths (never mixed with full results)
RUNS_FAST_DIR = RESULTS_DIR / "runs_fast"
TABLES_FAST_DIR = RESULTS_DIR / "tables_fast"
FIGURES_FAST_DIR = RESULTS_DIR / "figures_fast"
SUMMARY_FAST_PATH = RESULTS_DIR / "summary_fast.md"

RUN_METADATA_FILENAME = "run_metadata.json"
RUN_METADATA_PATH = RUNS_DIR / RUN_METADATA_FILENAME
RUN_FAST_METADATA_PATH = RUNS_FAST_DIR / RUN_METADATA_FILENAME

# Ensure full results directories exist (fast dirs are created only when --fast runs)
for _dir in [RESULTS_DIR, AUDIT_DIR, RUNS_DIR, TABLES_DIR, FIGURES_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


def get_runs_dir(fast: bool = False) -> Path:
    """Return isolated runs directory for full or --fast smoke-test mode."""
    return RUNS_FAST_DIR if fast else RUNS_DIR


def get_run_metadata_path(fast: bool = False) -> Path:
    """Return run_metadata.json path inside the appropriate runs directory."""
    return get_runs_dir(fast=fast) / RUN_METADATA_FILENAME


def get_runtime_versions() -> Dict[str, str]:
    """Collect runtime Python and core dependency version strings."""
    import numpy as np
    import pandas as pd
    import sklearn
    import tldextract

    return {
        "python_version": sys.version.split()[0],
        "numpy_version": str(np.__version__),
        "pandas_version": str(pd.__version__),
        "scikit_learn_version": str(sklearn.__version__),
        "tldextract_version": str(tldextract.__version__),
    }
