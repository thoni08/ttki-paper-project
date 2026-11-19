# PhiUSIIL Phishing URL Dataset - Audit Summary

## 1. Class Balance and Duplicates
- **Total Rows**: 235,795
- **Phishing (y = 1)**: 100,945 (42.8105%)
- **Legitimate (y = 0)**: 134,850 (57.1895%)
- **Exact Duplicate Rows**: 0
- **Duplicate Raw URLs**: 425
- **Duplicate Normalized URLs (lowercase, rstrip '/')**: 1,590

## 2. Group Distributions
- **Domain**:
  - Unique Groups: 220,086
  - Median Rows per Group: 1.0
  - Max Rows per Group: 1,197
  - Singleton Groups: 214,560 (97.4892%)
- **RegDomain (eTLD+1)**:
  - Unique Groups: 175,509
  - Median Rows per Group: 1.0
  - Max Rows per Group: 5,754
  - Singleton Groups: 169,496 (96.5740%)

## 3. Label Contamination Across RegDomains
- **Total RegDomains**: 175,509
- **RegDomains with both labels**: 120 (0.0684%)

## 4. TLDLegitimateProb Audit
- **Exactly one value per TLD**: True
- **Unique TLDs**: 695
- **Pearson correlation with empirical legitimate rate**: 0.036886

## 5. URLSimilarityIndex by Label
- **Legitimate (y = 0)**: mean = 100.0000, std = 0.0000, min = 100.0000, max = 100.0000
- **Phishing (y = 1)**: mean = 49.6170, std = 22.5721, min = 0.1556, max = 100.0000

## 6. IsHTTPS Crosstab (Column-Normalized)
- **Legitimate (y = 0)**:
  - HTTP (0): 0.0000%
  - HTTPS (1): 100.0000%
- **Phishing (y = 1)**:
  - HTTP (0): 50.7762%
  - HTTPS (1): 49.2238%

## 7. URLLength Consistency
- **Rows where URLLength == len(URL)**: 48,644 (20.6298%)
- **Rows where URLLength != len(URL)**: 187,151 (79.3702%)

## 8. Feature Group Counts
- **LEX**: 18 features
- **DERIVED**: 4 features
- **PAGE**: 28 features
- **Total Predictors**: 50 features
