# Phishing URL Detection: Feature Selection & Domain-Grouped Validation Benchmark

## Research Context
- **Research Question**: How do URL-only feature selection and domain-group validation affect F1, ROC-AUC, and inference time of phishing URL detection models on the PhiUSIIL dataset?
- **Hypothesis 1 (H1)**: Domain-grouped test results are lower than random-split results (evaluated honestly; reported with cautious interpretation without claiming open-world attack robustness from internal splits).
- **Hypothesis 2 (H2)**: A URL-only lexical feature subset lowers inference cost with a modest performance cost compared to full page-content models.

## Dataset
- **Source**: PhiUSIIL Phishing URL Dataset (235,795 rows x 56 raw columns, 0 nulls).
- **CSV Path (`config.py`)**: Configured via `PHIUSIIL_CSV_PATH` (or `DATA_CSV_PATH`) environment variable, defaulting to `data/PhiUSIIL_Phishing_URL_Dataset.csv` (with automatic fallbacks for local repo root, parent directory, Colab, and Kaggle).
- **Target Definition**: In the raw CSV, `label = 1` is legitimate and `label = 0` is phishing. This codebase sets `y = (label == 0).astype(int)` so **phishing (`y = 1`) is the positive class** in all metrics.
- **Feature Partition** (50 total numeric predictors):
  - **LEX (18)**: Lexical URL features (e.g., `URLLength`, `DomainLength`, `NoOfLettersInURL`, `IsHTTPS`).
  - **DERIVED (4)**: Dataset-provided derived URL features (`URLSimilarityIndex`, `CharContinuationRate`, `TLDLegitimateProb`, `URLCharProb`).
  - **PAGE (28)**: Page-content features requiring an HTTP fetch (e.g., `LineOfCode`, `NoOfImage`, `HasPasswordField`).
  - **`FEATURES_URL` (22)**: Dataset-provided URL-derived (`LEX + DERIVED`), not used in core experiments.
  - **`FEATURES_ALL` (50)**: `LEX + DERIVED + PAGE`.
- **Banned Columns**: `FILENAME`, `URL`, `Domain`, `TLD`, `Title`, `label`, and `RegDomain` are strictly excluded from predictors.
- **Grouping Column**: `RegDomain` (`eTLD+1`) extracted offline using `tldextract`'s bundled suffix list (no network calls).

## Minimal Paper Experiment List

### Core Experiments (`--experiments core`, models: `lr`, `rf`, seeds: `11, 22, 33, 44, 55`)
| Experiment ID | Report Name | Split Protocol | Features | Default Seeds |
| --- | --- | --- | --- | --- |
| `BASE_rand_all` | **Scenario A** | Random Stratified (75/25) | `ALL` (50) | `11, 22, 33, 44, 55` |
| `B_rand_lex` | Scenario B | Random Stratified (75/25) | `LEX` (18) | `11, 22, 33, 44, 55` |
| `C2_grp_lex_reg` | Scenario C2 | RegDomain-Grouped (`eTLD+1`, 4-fold SGKF) | `LEX` (18) | `11, 22, 33, 44, 55` |
| `A_grp_all_reg` | Scenario A-grp | RegDomain-Grouped (`eTLD+1`, 4-fold SGKF) | `ALL` (50) | `11, 22, 33, 44, 55` |

### Minimal Ablations (`--experiments ablations`, seeds: `11, 22, 33`)
| Experiment ID | Split Protocol | Features | Default Seeds |
| --- | --- | --- | --- |
| `ABL_lex_noHTTPS` | RegDomain-Grouped (`eTLD+1`) | `LEX` minus `IsHTTPS` (17) | `11, 22, 33` |
| `ABL_only_USI` | RegDomain-Grouped (`eTLD+1`) | `URLSimilarityIndex` only (1) | `11, 22, 33` |

### Optional `--extra` Experiments (added to ablations when `--extra` is passed, seeds: `11, 22, 33`)
- `ABL_only_HTTPS`: `IsHTTPS` only (1), RegDomain-grouped
- `C_grp_lex_dom`: Exact `Domain`-grouped split, `LEX` (18)

### Extended Experiments (gated behind `--extended`, default off; seeds: `11, 22, 33`)
- `ABL_ladder_lex_derived` (`LEX + DERIVED`, 22)
- `ABL_ladder_lex_page` (`LEX + PAGE`, 46)
- `ABL_all_noUSI` (`ALL` minus `URLSimilarityIndex`, 49)
- `ABL_all_noTLDprob` (`ALL` minus `TLDLegitimateProb`, 49)
- `ABL_only_TLDprob` (`TLDLegitimateProb` only, 1)

## Modeling, Tuning, and Timing Protocol
- **Pipelines & Imbalance**: All preprocessing lives inside an `sklearn.pipeline.Pipeline` fit on train only. No SMOTE; uses `class_weight="balanced"` (LR) and `class_weight="balanced_subsample"` (RF). `HistGradientBoosting` (`hgb`) is disabled unless `ENABLE_HGB = True` in `config.py`.
- **Inner CV Tuning**: Inner 5-fold CV on train only (`StratifiedKFold` for random splits, `StratifiedGroupKFold` for grouped splits), optimizing phishing PR-AUC (`average_precision`).
  - **LR grid**: `C in [0.1, 1.0, 10.0]`
  - **RF grid**: `max_depth in [None, 20]`, `min_samples_leaf` fixed at `1` (`n_estimators=200`)
  - Active tuning grids are logged in `run_metadata.json`.
- **Inference Timing** (seeds `11, 22, 33`): Batch (1,000 rows × 30 repeats) and single-row (200 rows × 5 repeats) rows are chosen via fixed-seed random sampling without replacement from the test set (not the first rows) on pre-extracted NumPy arrays with RF `n_jobs=1`. Feature extraction and HTTP/HTML fetching are excluded.

## Repository Layout
```text
├── config.py                 # Centralized paths, seeds, feature groups, and constants
├── environment-freeze.txt    # Exact pip freeze environment dump
├── notebooks
│   ├── 01_audit.ipynb        # Dataset auditing, distributions, duplicate analysis, and integrity checks
│   └── 04_report.ipynb       # Minimal paper tables, figures, and auto-generated summary.md
├── README.md                 # Project documentation and reproduction guide
├── requirements.txt          # Python dependencies
├── results
│   ├── audit                 # Outputs from dataset audit (CSV / JSON / summary)
│   ├── figures               # Minimal 300-dpi PNG figures (2 files)
│   ├── runs                  # Full experiment runs, seed-11 probabilities, metadata, and logs
│   ├── runs_fast             # Isolated --fast smoke-test outputs (refused by 04_report.ipynb)
│   ├── tables                # Minimal CSV and Markdown summary tables (6 tables)
│   └── summary.md            # Auto-generated quantitative summary (minimal outputs only)
├── run_experiments.py        # CLI experiment runner (core, ablations, --extra, --extended)
└── src
    ├── __init__.py
    ├── data.py               # Data loading, shape validation, and offline RegDomain extraction
    ├── features.py           # Feature group subsetting and banned-column assertions
    ├── metrics.py            # Evaluation metrics (phishing = 1) and atomic CSV/.npz persistence
    ├── models.py             # Scikit-learn Pipeline factories and inner CV tuning grids
    ├── splits.py             # Stratified random and domain-grouped splitters
    └── timing.py             # Fixed-seed random-sampled NumPy latency and model size benchmarking
```

## Setup & Execution
Ensure Python 3.10+ is available:
```bash
pip install -r requirements.txt
```
Optionally point to the dataset CSV via environment variable (otherwise place it at `data/PhiUSIIL_Phishing_URL_Dataset.csv` or the repo root):
```bash
export PHIUSIIL_CSV_PATH=/path/to/PhiUSIIL_Phishing_URL_Dataset.csv
```

### 1. Dataset Audit
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_audit.ipynb
```

### 2. Smoke Test (`--fast` mode, isolated output)
Runs the minimal paper experiment set (4 core × 5 seeds, 2 ablations × 3 seeds, `lr` + `rf`) on a 10% stratified-by-group subsample and writes **only** to `results/runs_fast/` (refused by `04_report.ipynb`):
```bash
python run_experiments.py --fast --force
```

### 3. Single-Run Runtime Benchmark
Runs one `(experiment, model, seed)` on the full dataset and prints wall-clock tuning and refit times without writing to `results/runs/`:
```bash
python run_experiments.py --benchmark
```

### 4. Minimal Paper Experiments (Full Dataset)
Run all minimal core + ablation experiments using their default seed schedules (`core`: `11,22,33,44,55`; `ablations`: `11,22,33`):
```bash
python run_experiments.py --experiments all --models lr,rf
```
Or run core and ablations separately:
```bash
python run_experiments.py --experiments core --models lr,rf --seeds 11,22,33,44,55
python run_experiments.py --experiments ablations --models lr,rf --seeds 11,22,33
```
Use `--force` whenever rerunning experiments after configuration changes (e.g., RF grid or timing sampling changes) to delete and replace existing rows cleanly:
```bash
python run_experiments.py --experiments core --models lr,rf --force
python run_experiments.py --experiments ablations --models lr,rf --force
```

### 5. Optional `--extra` and `--extended` Experiments
Include `ABL_only_HTTPS` and `C_grp_lex_dom` (seeds `11, 22, 33`):
```bash
python run_experiments.py --experiments ablations --extra --models lr,rf
```
Enable extended ablations (disabled by default):
```bash
python run_experiments.py --experiments extended --extended --models lr,rf
```

### 6. Report Generation (`04_report.ipynb`)
Refuses `runs_fast` and any non-full-data runs, omits `pm_` metrics, treats `BASE_rand_all` as **Scenario A**, and generates **only** the minimal paper outputs (`table1_dataset`, `table2_splits`, `table3_main_results`, `table4_paired_differences`, `table5_timing`, `table6_ablation`, `fig1_f1_and_missed_phishing.png`, `fig2_pr_curves_seed11.png`, and `results/summary.md`):
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/04_report.ipynb
```
