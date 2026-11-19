"""Data loading and validation module.

Loads the PhiUSIIL Phishing URL Dataset, performs schema and consistency validations,
derives the registered domain (RegDomain) using tldextract offline snapshots,
and maps the binary target such that phishing is the positive class (1).
"""

from pathlib import Path
from typing import Optional, Tuple
import pandas as pd
import tldextract

import config


def get_offline_extractor() -> tldextract.TLDExtract:
    """Initialize a tldextract instance using bundled offline suffix list (no network)."""
    return tldextract.TLDExtract(suffix_list_urls=None)


def extract_reg_domain(url: str, domain_fallback: str, extractor: tldextract.TLDExtract) -> str:
    """Extract registered domain (eTLD+1) from URL; fallback to host string if suffix is empty."""
    ext = extractor(url)
    if ext.suffix and ext.domain:
        return f"{ext.domain}.{ext.suffix}".lower()
    # Fallback to host string if suffix is empty (e.g., IP hosts or internal names)
    host = ext.domain if ext.domain else domain_fallback
    return str(host).strip().lower()


def load_data(csv_path: Optional[Path] = None) -> Tuple[pd.DataFrame, pd.Series]:
    """Load PhiUSIIL dataset, perform strict validation, extract RegDomain, and return (df, y).

    Returns:
        df: pd.DataFrame with original columns plus 'RegDomain'.
        y: pd.Series where phishing = 1, legitimate = 0.
    """
    path = Path(csv_path) if csv_path is not None else config.DATA_CSV_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset CSV not found at: {path}")

    df = pd.read_csv(path)

    # 1. Validate shape: Expected 235,795 rows x 56 columns
    assert df.shape == (config.EXPECTED_FULL_ROWS, 56), (
        f"Expected shape ({config.EXPECTED_FULL_ROWS}, 56), got {df.shape}"
    )

    # 2. Validate no nulls in raw dataset
    null_count = df.isnull().sum().sum()
    assert null_count == 0, f"Expected 0 nulls, found {null_count}"

    # 3. Validate label in {0, 1}
    unique_labels = set(df["label"].unique())
    assert unique_labels.issubset({0, 1}), f"Expected labels in {{0, 1}}, got {unique_labels}"

    # 4. Validate feature group sizes
    assert len(config.FEATURES_LEX) == 18, f"Expected 18 LEX features, got {len(config.FEATURES_LEX)}"
    assert len(config.FEATURES_DERIVED) == 4, f"Expected 4 DERIVED features, got {len(config.FEATURES_DERIVED)}"
    assert len(config.FEATURES_PAGE) == 28, f"Expected 28 PAGE features, got {len(config.FEATURES_PAGE)}"
    assert len(config.FEATURES_ALL) == 50, f"Expected 50 ALL features, got {len(config.FEATURES_ALL)}"

    # 5. Validate banned columns absent from features and raw CSV columns present
    assert not any(col in config.FEATURES_ALL for col in config.BANNED_COLUMNS), (
        "Banned columns must never appear in features"
    )
    raw_banned_cols = [col for col in config.BANNED_COLUMNS if col != "RegDomain"]
    for col in raw_banned_cols:
        assert col in df.columns, f"Banned/metadata column '{col}' missing from dataset"
    for col in config.FEATURES_ALL:
        assert col in df.columns, f"Feature column '{col}' missing from dataset"

    # 6. Extract RegDomain (eTLD+1) offline and verify all BANNED_COLUMNS exist in df
    extractor = get_offline_extractor()
    df["RegDomain"] = [
        extract_reg_domain(url, domain, extractor)
        for url, domain in zip(df["URL"], df["Domain"])
    ]
    assert df["RegDomain"].isnull().sum() == 0, "RegDomain contains null values"
    assert (df["RegDomain"] == "").sum() == 0, "RegDomain contains empty strings"
    for col in config.BANNED_COLUMNS:
        assert col in df.columns, f"Banned/metadata column '{col}' missing after RegDomain extraction"

    # 7. Define y such that phishing is the positive class (1):
    # In CSV: 1 = legitimate, 0 = phishing. So y = (label == 0).astype(int)
    y = (df["label"] == 0).astype(int)
    y.name = "is_phishing"

    return df, y
