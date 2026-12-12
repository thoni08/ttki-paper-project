"""Configuration module for Phishing URL Detection experiments.

Centralizes fixed repository paths, random seeds, split parameters,
and feature group definitions for reproducible execution.
"""

import os
import sys
from pathlib import Path

# Repository root directory
REPO_DIR = Path(__file__).resolve().parent

# Fixed dataset CSV path (place PhiUSIIL_Phishing_URL_Dataset.csv at the repository root)
DATA_CSV_PATH = REPO_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"

# Reproducibility seeds, split parameters & dataset expectations
SEEDS = [11, 22, 33, 44, 55]
ABLATION_SEEDS = [11, 22, 33]
TIMING_SEEDS = [11, 22, 33]
TIMING_SAMPLE_SEED = SEEDS[0]
TEST_SIZE = 0.25
EXPECTED_FULL_ROWS = 235795

# Banned columns: metadata and target columns that must never be used as features
BANNED_COLUMNS = [
    "FILENAME",
    "URL",
    "Domain",
    "TLD",
    "Title",
    "label",
    "RegDomain",
]

# Feature Groups (preserves dataset spellings such as 'Degits' and 'Spacial')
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

# Derived URL features provided by the dataset (4)
FEATURES_DERIVED = [
    "URLSimilarityIndex",
    "CharContinuationRate",
    "TLDLegitimateProb",
    "URLCharProb",
]

# Page-content features requiring HTTP/HTML retrieval (28)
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

# Dataset-provided URL-derived features (LEX + DERIVED), not used in core experiments (22)
FEATURES_URL_LABEL = "dataset-provided URL-derived (LEX + DERIVED), not used in core experiments"
FEATURES_URL = FEATURES_LEX + FEATURES_DERIVED

# All 50 numeric features
FEATURES_ALL = FEATURES_LEX + FEATURES_DERIVED + FEATURES_PAGE

# Validate feature partition counts and safety invariants
assert len(FEATURES_LEX) == 18, f"Expected 18 LEX features, got {len(FEATURES_LEX)}"
assert len(FEATURES_DERIVED) == 4, f"Expected 4 DERIVED features, got {len(FEATURES_DERIVED)}"
assert len(FEATURES_PAGE) == 28, f"Expected 28 PAGE features, got {len(FEATURES_PAGE)}"
assert len(FEATURES_URL) == 22, (
    f"Expected 22 {FEATURES_URL_LABEL} features, got {len(FEATURES_URL)}"
)
assert len(FEATURES_ALL) == 50, f"Expected 50 ALL features, got {len(FEATURES_ALL)}"
assert not any(col in FEATURES_ALL for col in BANNED_COLUMNS), "Banned column found in feature list!"

# Fixed results directory structure
RESULTS_DIR = REPO_DIR / "results"
AUDIT_DIR = RESULTS_DIR / "audit"
RUNS_DIR = RESULTS_DIR / "runs"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
SUMMARY_PATH = RESULTS_DIR / "summary.md"

RUN_METADATA_FILENAME = "run_metadata.json"
RUN_METADATA_PATH = RUNS_DIR / RUN_METADATA_FILENAME

for _dir in [RESULTS_DIR, AUDIT_DIR, RUNS_DIR, TABLES_DIR, FIGURES_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)


def rel_path(path: str | Path) -> str:
    """Format a path relative to the repository root using POSIX separators."""
    resolved = Path(path).resolve()
    try:
        rel = resolved.relative_to(REPO_DIR).as_posix()
        return rel if rel else "."
    except ValueError:
        return Path(os.path.relpath(resolved, REPO_DIR)).as_posix()


def get_runtime_versions() -> dict[str, str]:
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
