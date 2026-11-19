# Phishing URL Detection: Feature Selection & Domain-Grouped Validation Benchmark

## Research Context
- **Research Question**: How do URL-only feature selection and domain-group validation affect F1, ROC-AUC, and inference time of phishing URL detection models on the PhiUSIIL dataset?
- **Hypothesis 1 (H1)**: Domain-grouped test results are lower than random-split results due to the reduction of domain-level memorization leakage.
- **Hypothesis 2 (H2)**: A URL-only feature subset (lexical + derived) lowers inference latency and runtime fetching costs with only a modest degradation in predictive performance compared to full page-content models.

## Dataset
- **Source**: PhiUSIIL Phishing URL Dataset (235,795 rows x 56 columns).
- **Target Definition**: In original CSV, `label = 1` denotes legitimate, and `label = 0` denotes phishing. In this codebase, the positive class is strictly defined as phishing: `y = (label == 0).astype(int)`.
- **Feature Partition** (50 total numeric predictors):
  - **LEX (18)**: Lexical URL features (e.g. `URLLength`, `DomainLength`, `NoOfLettersInURL`, `IsHTTPS`).
  - **DERIVED (4)**: Extracted statistical / probabilistic URL features (`URLSimilarityIndex`, `CharContinuationRate`, `TLDLegitimateProb`, `URLCharProb`).
  - **PAGE (28)**: Page-content features requiring an HTTP fetch (e.g. `LineOfCode`, `NoOfImage`, `HasPasswordField`).
  - **URL-only subset**: `LEX + DERIVED` (22 features).
  - **ALL features**: `LEX + DERIVED + PAGE` (50 features).
- **Banned Columns**: `FILENAME`, `URL`, `Domain`, `TLD`, `Title`, `label`, and `RegDomain` are strictly excluded from predictive features.
- **Grouping Column**: `RegDomain` (eTLD+1) extracted using `tldextract` offline bundled snapshot without network calls (used only as a group identifier, never as a feature).

## Repository Layout
```text
├── config.py                 # Centralized paths, seeds, feature groups, and constants
├── environment-freeze.txt    # Exact pip freeze environment dump
├── notebooks
│   ├── 01_audit.ipynb        # Dataset auditing, distributions, duplicate analysis, and integrity checks
│   └── 04_report.ipynb       # Final empirical evaluation report, tables, and figures
├── README.md                 # Project documentation and reproduction guide
├── requirements.txt          # Python dependencies
├── results
│   ├── audit                 # Outputs from dataset audit (CSV / JSON / summary)
│   ├── figures               # Generated PNG plots (300 dpi)
│   ├── runs                  # Full experiment runs, predictions, metadata, and metrics logs
│   ├── runs_fast             # Isolated --fast smoke-test outputs (never used by 04_report.ipynb)
│   ├── tables                # CSV and Markdown summary tables
│   └── summary.md            # Auto-generated quantitative summary report
├── run_experiments.py        # CLI benchmark execution runner
└── src
    ├── __init__.py
    ├── data.py               # Data loading, shape validation, and RegDomain extraction
    ├── features.py           # Feature group subsetting and safety checks
    ├── metrics.py            # Evaluation metrics (raw + 30% prevalence-matched, phishing = 1)
    ├── models.py             # Scikit-learn Pipeline factories with class_weight="balanced"
    ├── splits.py             # Stratified random and domain-grouped (StratifiedGroupKFold) splitters
    └── timing.py             # Single-sample NumPy latency and batch throughput benchmarking
```

## Model Configuration Note
- `HistGradientBoosting` (`hgb`) is gated behind `ENABLE_HGB = False` in `config.py` and is **excluded unless explicitly enabled** by setting `ENABLE_HGB = True`.

## Setup & Execution
Ensure Python 3.10+ is available:
```bash
pip install -r requirements.txt
```

### 1. Dataset Audit
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_audit.ipynb
```
(or `jupyter execute notebooks/01_audit.ipynb`).

### 2. Smoke Test (`--fast` mode, isolated output)
Writes only to `results/runs_fast/` (refused by `04_report.ipynb`):
```bash
python run_experiments.py --fast
```

### 3. Single-Run Runtime Benchmark
Runs one `(experiment, model, seed)` on the full dataset and prints wall-clock tuning and refit times without writing to `results/runs/`:
```bash
python run_experiments.py --benchmark
```

### 4. Full Core Experiments
Runs core experiments across all models and all 5 seeds (`--seeds` also accepts a comma-separated subset):
```bash
python run_experiments.py --experiments core --models all --seeds all
```

### 5. Full Ablation Experiments
Runs `ABL_*` experiments across all models and all 5 seeds:
```bash
python run_experiments.py --experiments ablations --models all --seeds all
```

### 6. Report Generation
Validates full-dataset row counts, refuses `runs_fast`, and generates CSV/Markdown tables, 300 dpi figures, and `results/summary.md`:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/04_report.ipynb
```
(or `jupyter execute notebooks/04_report.ipynb`).
