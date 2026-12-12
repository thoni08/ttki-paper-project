"""Feature subset selection utilities.

Returns validated feature column lists for the study's feature groups and ablations,
enforcing strict exclusion of metadata and target columns.
"""

import config

_FEATURE_SUBSETS: dict[str, list[str]] = {
    "lex": config.FEATURES_LEX,
    "derived": config.FEATURES_DERIVED,
    "page": config.FEATURES_PAGE,
    "url": config.FEATURES_URL,
    "all": config.FEATURES_ALL,
    "lex_noHTTPS": [col for col in config.FEATURES_LEX if col != "IsHTTPS"],
    "only_USI": ["URLSimilarityIndex"],
}


def get_feature_names(subset: str = "all") -> list[str]:
    """Return the validated list of feature column names for a given subset."""
    if subset not in _FEATURE_SUBSETS:
        raise ValueError(
            f"Unknown feature subset: '{subset}'. Must be one of: {list(_FEATURE_SUBSETS)}"
        )

    features = list(_FEATURE_SUBSETS[subset])
    assert not any(col in features for col in config.BANNED_COLUMNS), (
        f"Banned columns detected in feature subset '{subset}'"
    )
    return features
