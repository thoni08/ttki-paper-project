PROJECT CONTEXT (read fully before doing anything)
Research question: How do URL-only feature selection and domain-group validation affect F1, ROC-AUC and inference time of phishing URL detection models on the PhiUSIIL dataset?
H1: domain-grouped test results are lower than random-split results (may fail; report honestly). H2: a URL-only feature subset lowers inference cost with a modest performance cost.

DATASET: CSV at `../PhiUSIIL_Phishing_URL_Dataset.csv`. Expected: 235,795 rows x 56 columns, no nulls. Columns: FILENAME, URL, URLLength, Domain, DomainLength, IsDomainIP, TLD, URLSimilarityIndex, CharContinuationRate, TLDLegitimateProb, URLCharProb, TLDLength, NoOfSubDomain, HasObfuscation, NoOfObfuscatedChar, ObfuscationRatio, NoOfLettersInURL, LetterRatioInURL, NoOfDegitsInURL, DegitRatioInURL, NoOfEqualsInURL, NoOfQMarkInURL, NoOfAmpersandInURL, NoOfOtherSpecialCharsInURL, SpacialCharRatioInURL, IsHTTPS, LineOfCode, LargestLineLength, HasTitle, Title, DomainTitleMatchScore, URLTitleMatchScore, HasFavicon, Robots, IsResponsive, NoOfURLRedirect, NoOfSelfRedirect, HasDescription, NoOfPopup, NoOfiFrame, HasExternalFormSubmit, HasSocialNet, HasSubmitButton, HasHiddenFields, HasPasswordField, Bank, Pay, Crypto, HasCopyrightInfo, NoOfImage, NoOfCSS, NoOfJS, NoOfSelfRef, NoOfEmptyRef, NoOfExternalRef, label. (Keep the dataset's own spellings, e.g. "Degits", "Spacial".)
LABEL: in the CSV, label 1 = legitimate, 0 = phishing. Define y = (label == 0).astype(int) so PHISHING IS THE POSITIVE CLASS in all metrics.
NEVER use as features: FILENAME, URL, Domain, TLD, Title, label.
Extra grouping columns (not features): RegDomain = registered domain (eTLD+1) from URL via tldextract using its bundled offline suffix snapshot (no network); fall back to the host string if the suffix is empty (IP hosts).

FEATURE GROUPS (assert counts: 18 + 4 + 28 = 50)
LEX (18): URLLength, DomainLength, IsDomainIP, TLDLength, NoOfSubDomain, HasObfuscation, NoOfObfuscatedChar, ObfuscationRatio, NoOfLettersInURL, LetterRatioInURL, NoOfDegitsInURL, DegitRatioInURL, NoOfEqualsInURL, NoOfQMarkInURL, NoOfAmpersandInURL, NoOfOtherSpecialCharsInURL, SpacialCharRatioInURL, IsHTTPS
DERIVED (4): URLSimilarityIndex, CharContinuationRate, TLDLegitimateProb, URLCharProb
PAGE (28): all remaining numeric predictors (need the page to be fetched, so they are NOT URL-only)

RULES (strict)
1. Three levels: train (fit models AND all learned transforms), validation (inner CV on train only, for tuning), test (evaluated exactly once per experiment/model/seed after configuration is frozen).
2. All preprocessing lives inside an sklearn Pipeline fit on train only. No SMOTE; use class_weight="balanced".
3. Fixed seeds from config; log package versions, git commit hash, timestamp for every run.
4. Never edit, round or hand-adjust results. If an assertion fails, stop and report; do not work around it silently.
5. No network calls at runtime. Works on local, Colab and Kaggle. Paths come from config.py only.
6. Do not claim robustness to new attacks from internal splits; comments and report text must use cautious language.

REPO LAYOUT
config.py, src/{data.py, features.py, splits.py, metrics.py, models.py, timing.py}, run_experiments.py, notebooks/{01_audit.ipynb, 04_report.ipynb}, results/{audit,runs,tables,figures}, requirements.txt, environment-freeze.txt, README.md
