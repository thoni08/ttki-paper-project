# Table 1: PhiUSIIL Dataset Summary

| Property | Value | Notes |
| --- | --- | --- |
| Total rows | 235,795 | Full PhiUSIIL dataset (zero missing values) |
| Columns (raw / audited) | 56 / 57 | Raw CSV columns; audited includes offline RegDomain (eTLD+1) |
| Phishing rows (y = 1, raw label = 0) | 100,945 (42.81%) | Positive class in all metrics |
| Legitimate rows (y = 0, raw label = 1) | 134,850 (57.19%) | Negative class |
| Exact duplicate rows | 0 | Full-row duplicates |
| Duplicate URLs (raw / normalized) | 425 / 1,590 | Normalized: lowercased and stripped trailing slash |
| Unique exact Domain groups | 220,086 | Median 1.0, max 1,197, singletons 97.49% |
| Unique RegDomain (eTLD+1) groups | 175,509 | Median 1.0, max 5,754, singletons 96.57% |
| Mixed-label RegDomain groups | 120 (0.0684%) | Out of 175,509 unique RegDomains |
| Predictors: LEX / DERIVED / PAGE / ALL | 18 / 4 / 28 / 50 | FEATURES_URL (22): dataset-provided URL-derived (LEX + DERIVED), not used in core experiments |
| IsHTTPS == 1 share (Legit / Phishing) | 100.00% / 49.22% | From results/audit/is_https_crosstab.csv |
| URLSimilarityIndex mean ± std (Legit / Phishing) | 100.00 ± 0.00 / 49.62 ± 22.57 | From results/audit/url_similarity_by_label.csv |
| URLLength == len(URL) match share | 48,644 / 235,795 (20.63%) | Audited raw feature consistency check |
| Unique TLDs (TLDLegitimateProb r) | 695 (r = 0.0369) | Correlation vs empirical legitimate rate |

*Derived directly from `results/audit/audit_summary.json`, `is_https_crosstab.csv`, and `url_similarity_by_label.csv`.*
