# Phishing URL Detection: Feature Selection & Domain-Grouped Validation Benchmark

## Research Overview
- **Research Question**: How do URL-only lexical feature selection and registered-domain (`eTLD+1`) grouped validation affect F1, ROC-AUC, PR-AUC, missed-phishing rate, and inference time of phishing URL detection models on the PhiUSIIL dataset?
- **Hypothesis 1 (H1)**: Domain-grouped test results are lower than random-split results (evaluated and reported honestly without claiming open-world attack robustness from internal splits).
- **Hypothesis 2 (H2)**: A URL-only lexical feature subset lowers inference cost with a modest performance cost compared to full page-content models.

## Dataset
- **Source**: PhiUSIIL Phishing URL Dataset (`235,795` rows × `56` raw columns, `0` missing values).
- **Placement**: Place the raw CSV at `PhiUSIIL_Phishing_URL_Dataset.csv` in the repository root (path fixed in `config.py`; excluded from version control via `.gitignore`).
- **Target Definition**: In the raw CSV, `label = 1` denotes legitimate and `label = 0` denotes phishing. All scripts and notebooks define `y = (label == 0).astype(int)` so **phishing (`y = 1`) is the positive class** in every metric.
- **Feature Partition** (`50` numeric predictors total; original dataset spellings such as `Degits` and `Spacial` are preserved):
  - **LEX (`18`)**: Lexical URL features (`URLLength`, `DomainLength`, `IsDomainIP`, `TLDLength`, `NoOfSubDomain`, `HasObfuscation`, `NoOfObfuscatedChar`, `ObfuscationRatio`, `NoOfLettersInURL`, `LetterRatioInURL`, `NoOfDegitsInURL`, `DegitRatioInURL`, `NoOfEqualsInURL`, `NoOfQMarkInURL`, `NoOfAmpersandInURL`, `NoOfOtherSpecialCharsInURL`, `SpacialCharRatioInURL`, `IsHTTPS`).
  - **DERIVED (`4`)**: Dataset-provided derived URL features (`URLSimilarityIndex`, `CharContinuationRate`, `TLDLegitimateProb`, `URLCharProb`).
  - **PAGE (`28`)**: Page-content features requiring an HTTP fetch and HTML parsing (e.g., `LineOfCode`, `NoOfImage`, `HasPasswordField`).
  - **`FEATURES_ALL` (`50`)**: `LEX + DERIVED + PAGE`.
  - **`FEATURES_URL` (`22`)**: Dataset-provided URL-derived (`LEX + DERIVED`), tracked in dataset summaries and not used in core experiments.
- **Excluded Columns**: `FILENAME`, `URL`, `Domain`, `TLD`, `Title`, `label`, and `RegDomain` are strictly banned from predictor matrices.
- **Grouping Column**: `RegDomain` (`eTLD+1`) is extracted offline from `URL` using `tldextract`'s bundled suffix snapshot (zero network calls), falling back to the host string when the suffix is empty.

## Experimental Design

### Core Experiments (`--experiments core`, models: `lr`, `rf`, seeds: `11, 22, 33, 44, 55`)
| Experiment ID | Report Name | Split Protocol | Features | Seeds |
| --- | --- | --- | --- | --- |
| `BASE_rand_all` | **Scenario A** | Random Stratified (75/25) | `ALL` (50) | `11, 22, 33, 44, 55` |
| `B_rand_lex` | Scenario B | Random Stratified (75/25) | `LEX` (18) | `11, 22, 33, 44, 55` |
| `C2_grp_lex_reg` | Scenario C2 | RegDomain-Grouped (`eTLD+1`, 4-fold SGKF) | `LEX` (18) | `11, 22, 33, 44, 55` |
| `A_grp_all_reg` | Scenario A-grp | RegDomain-Grouped (`eTLD+1`, 4-fold SGKF) | `ALL` (50) | `11, 22, 33, 44, 55` |

### Ablation Experiments (`--experiments ablations`, models: `lr`, `rf`, seeds: `11, 22, 33`)
| Experiment ID | Split Protocol | Features | Seeds |
| --- | --- | --- | --- |
| `ABL_lex_noHTTPS` | RegDomain-Grouped (`eTLD+1`, 4-fold SGKF) | `LEX` minus `IsHTTPS` (17) | `11, 22, 33` |
| `ABL_only_USI` | RegDomain-Grouped (`eTLD+1`, 4-fold SGKF) | `URLSimilarityIndex` only (1) | `11, 22, 33` |

## Modeling, Tuning & Timing Protocol
- **Pipelines & Class Imbalance**: All preprocessing lives inside an `sklearn.pipeline.Pipeline` fit strictly on training data (no SMOTE). Logistic Regression (`lr`) uses `StandardScaler` + `class_weight="balanced"`; Random Forest (`rf`) uses `n_estimators=200` and `class_weight="balanced_subsample"`.
- **Hyperparameter Selection**: Inner 5-fold CV on train only (`StratifiedKFold` for random splits; `StratifiedGroupKFold` for grouped splits), optimizing phishing PR-AUC (`average_precision`), followed by refit on the full training split and a single evaluation on the held-out test split (threshold `0.5`).
  - **LR grid**: `C in [0.1, 1.0, 10.0]`
  - **RF grid**: `max_depth in [None, 20]`, `min_samples_leaf = 1`
  - Active tuning grids and software versions are logged to `results/runs/run_metadata.json`.
- **Inference Timing** (seeds `11, 22, 33`): Batch (`1,000` rows × `30` repeats after `3` warm-up calls) and single-row (`200` rows × `5` repeats after `3` warm-up calls) samples are drawn via fixed-seed random sampling without replacement from the test set on pre-extracted contiguous NumPy arrays with Random Forest forced to `n_jobs=1`. URL parsing and live HTTP/HTML fetching are excluded.

## Repository Structure
```text
├── config.py                 # Fixed paths, seeds, feature partitions, and version helpers
├── environment-freeze.txt    # Exact pinned package versions from the execution environment
├── notebooks
│   ├── 01_audit.ipynb        # Dataset audit: distributions, duplicates, and integrity checks
│   └── 02_report.ipynb       # Generates all paper tables, figures, and results/summary.md
├── README.md                 # Research documentation and reproduction instructions
├── requirements.txt          # Direct Python dependencies
├── results
│   ├── audit                 # Dataset audit artifacts (CSV, JSON, and audit_summary.md)
│   ├── figures               # Publication-ready 300-dpi PNG figures (2 files)
│   ├── runs                  # Full-dataset run logs (metrics_long.csv, timing_long.csv, run_metadata.json)
│   ├── tables                # Paper summary tables in CSV and Markdown (Tables 1–6)
│   └── summary.md            # Auto-generated quantitative summary of all reported findings
├── run_experiments.py        # CLI runner for core and ablation experiments
└── src
    ├── __init__.py
    ├── data.py               # Dataset loading, schema checks, and offline RegDomain extraction
    ├── features.py           # Feature subset selection and banned-column assertions
    ├── metrics.py            # Test metric computation (phishing = 1) and atomic persistence
    ├── models.py             # Scikit-learn Pipeline factories and inner 5-fold CV tuning
    ├── splits.py             # Stratified random and RegDomain-grouped splitters
    └── timing.py             # Fixed-seed random-sampled NumPy latency and model size benchmarks
```

## Reproduction Guide

### 1. Install Dependencies
Ensure Python 3.10+ is available:
```bash
pip install -r requirements.txt
```
Exact package versions used to produce the committed results are recorded in `environment-freeze.txt` and `results/runs/run_metadata.json`.

### 2. Place Dataset
Download the PhiUSIIL Phishing URL Dataset CSV and save it as:
```text
PhiUSIIL_Phishing_URL_Dataset.csv
```
at the repository root.

### 3. Run Dataset Audit
Generates all audit statistics and summaries in `results/audit/`:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_audit.ipynb
```

### 4. Run Experiments
Run all core and ablation experiments using their default seed schedules (`core`: `11,22,33,44,55`; `ablations`: `11,22,33`) and write outputs to `results/runs/`:
```bash
python run_experiments.py --experiments all --models lr,rf
```
To run core and ablation groups separately:
```bash
python run_experiments.py --experiments core --models lr,rf --seeds 11,22,33,44,55
python run_experiments.py --experiments ablations --models lr,rf --seeds 11,22,33
```
Existing completed `(experiment_id, model, seed)` keys in `results/runs/metrics_long.csv` are skipped automatically; pass `--force` to delete and recompute requested targets cleanly.

### 5. Generate Report Tables, Figures & Summary
Verifies full-dataset run integrity and generates Tables 1–6 (`results/tables/`), Figures 1–2 (`results/figures/`), and `results/summary.md`:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_report.ipynb
```

## Reported Outputs
- **Audit Summary**: `results/audit/audit_summary.md`
- **Quantitative Summary**: `results/summary.md`
- **Tables**: `results/tables/table1_dataset.{csv,md}` through `results/tables/table6_ablation.{csv,md}`
- **Figures**: `results/figures/fig1_f1_and_missed_phishing.png`, `results/figures/fig2_pr_curves_seed11.png`
