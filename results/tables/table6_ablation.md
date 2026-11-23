# Table 6: Ablation Results (Mean ± Std over Seeds [11, 22, 33])

| Experiment | Configuration | Split | Features | Model | Seeds | F1 | Δ F1 vs LEX (C2) | PR-AUC | ROC-AUC | Missed Phishing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_grp_all_reg | Reference: ALL Features (50) | RegDomain-Grouped | 50 | LR | 3 | 0.9998 ± 0.0000 | +0.0036 ± 0.0003 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0003 ± 0.0000 |
| A_grp_all_reg | Reference: ALL Features (50) | RegDomain-Grouped | 50 | RF | 3 | 1.0000 ± 0.0000 | +0.0037 ± 0.0001 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| C2_grp_lex_reg | Reference: LEX Features (18) | RegDomain-Grouped | 18 | LR | 3 | 0.9962 ± 0.0003 | +0.0000 ± 0.0000 | 0.9989 ± 0.0001 | 0.9986 ± 0.0001 | 0.0073 ± 0.0004 |
| C2_grp_lex_reg | Reference: LEX Features (18) | RegDomain-Grouped | 18 | RF | 3 | 0.9962 ± 0.0001 | +0.0000 ± 0.0000 | 0.9988 ± 0.0001 | 0.9984 ± 0.0002 | 0.0050 ± 0.0005 |
| ABL_lex_noHTTPS | Ablation: LEX minus IsHTTPS (17) | RegDomain-Grouped | 17 | LR | 3 | 0.9955 ± 0.0006 | -0.0007 ± 0.0006 | 0.9988 ± 0.0003 | 0.9984 ± 0.0003 | 0.0088 ± 0.0013 |
| ABL_lex_noHTTPS | Ablation: LEX minus IsHTTPS (17) | RegDomain-Grouped | 17 | RF | 3 | 0.9952 ± 0.0003 | -0.0010 ± 0.0002 | 0.9986 ± 0.0000 | 0.9984 ± 0.0002 | 0.0053 ± 0.0006 |
| ABL_only_USI | Probe: URLSimilarityIndex only (1) | RegDomain-Grouped | 1 | LR | 3 | 0.9940 ± 0.0001 | -0.0022 ± 0.0003 | 0.9957 ± 0.0002 | 0.9962 ± 0.0002 | 0.0119 ± 0.0002 |
| ABL_only_USI | Probe: URLSimilarityIndex only (1) | RegDomain-Grouped | 1 | RF | 3 | 0.9962 ± 0.0002 | -0.0000 ± 0.0003 | 0.9957 ± 0.0002 | 0.9962 ± 0.0002 | 0.0075 ± 0.0004 |

*All rows evaluated on full-235,795 splits across seeds [11, 22, 33]; `Δ F1 vs LEX (C2)` is paired per seed against `C2_grp_lex_reg`.*
