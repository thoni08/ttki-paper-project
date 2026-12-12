"""Data loading and validation module.

Loads the PhiUSIIL Phishing URL Dataset, performs schema and consistency checks,
derives the registered domain (RegDomain) using tldextract's bundled offline
suffix list, and maps the binary target so phishing is the positive class (1).
"""

import pandas as pd
import tldextract

import config


def get_offline_extractor() -> tldextract.TLDExtract:
    """Initialize a tldextract instance using its bundled offline suffix list (no network)."""
    return tldextract.TLDExtract(suffix_list_urls=())


def extract_reg_domain(url: str, domain_fallback: str, extractor: tldextract.TLDExtract) -> str:
    """Extract registered domain (eTLD+1) from URL; fall back to host string if suffix is empty."""
    ext = extractor(url)
    if ext.suffix and ext.domain:
        return f"{ext.domain}.{ext.suffix}".lower()
    host = ext.domain if ext.domain else domain_fallback
    return str(host).strip().lower()


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load the PhiUSIIL dataset, validate schema, derive RegDomain, and return (df, y).

    Returns:
        df: pd.DataFrame with original columns plus 'RegDomain'.
        y: pd.Series where phishing = 1, legitimate = 0.
    """
    path = config.DATA_CSV_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset CSV not found at '{config.rel_path(path)}'. "
            "Place PhiUSIIL_Phishing_URL_Dataset.csv at the repository root."
        )

    df = pd.read_csv(path)

    # 1. Validate expected shape (235,795 rows x 56 columns) and zero missing values
    assert df.shape == (config.EXPECTED_FULL_ROWS, 56), (
        f"Expected shape ({config.EXPECTED_FULL_ROWS}, 56), got {df.shape}"
    )
    null_count = df.isnull().sum().sum()
    assert null_count == 0, f"Expected 0 nulls, found {null_count}"

    # 2. Validate binary label values in {0, 1}
    unique_labels = set(df["label"].unique())
    assert unique_labels.issubset({0, 1}), f"Expected labels in {{0, 1}}, got {unique_labels}"

    # 3. Verify required raw metadata and feature columns exist
    raw_banned_cols = [col for col in config.BANNED_COLUMNS if col != "RegDomain"]
    for col in raw_banned_cols:
        assert col in df.columns, f"Metadata column '{col}' missing from dataset"
    for col in config.FEATURES_ALL:
        assert col in df.columns, f"Feature column '{col}' missing from dataset"

    # 4. Extract RegDomain (eTLD+1) offline
    extractor = get_offline_extractor()
    df["RegDomain"] = [
        extract_reg_domain(url, domain, extractor)
        for url, domain in zip(df["URL"], df["Domain"])
    ]
    assert df["RegDomain"].isnull().sum() == 0, "RegDomain contains null values"
    assert (df["RegDomain"] == "").sum() == 0, "RegDomain contains empty strings"

    # 5. Map target so phishing is the positive class (1):
    # Raw CSV uses 1 = legitimate, 0 = phishing.
    y = pd.Series((df["label"] == 0).astype(int), name="is_phishing")

    return df, y
