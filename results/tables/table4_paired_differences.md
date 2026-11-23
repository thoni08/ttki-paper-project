# Table 4: Per-Seed Paired Differences (Target − Baseline, 5 Seeds)

| Comparison | Model | Seeds | Δ F1 | Δ PR-AUC | Δ ROC-AUC | Δ Missed Phishing | Δ False Alarm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Feature Reduction (Random): Scenario A -> B | LR | 5 | -0.0038 ± 0.0003 | -0.0012 ± 0.0002 | -0.0015 ± 0.0002 | +0.0073 ± 0.0006 | +0.0001 ± 0.0000 |
| Feature Reduction (Random): Scenario A -> B | RF | 5 | -0.0032 ± 0.0003 | -0.0013 ± 0.0002 | -0.0018 ± 0.0003 | +0.0055 ± 0.0004 | +0.0006 ± 0.0001 |
| Feature Reduction (RegDomain): A-grp -> C2 | LR | 5 | -0.0035 ± 0.0003 | -0.0010 ± 0.0001 | -0.0013 ± 0.0001 | +0.0068 ± 0.0005 | +0.0001 ± 0.0001 |
| Feature Reduction (RegDomain): A-grp -> C2 | RF | 5 | -0.0037 ± 0.0002 | -0.0012 ± 0.0001 | -0.0015 ± 0.0001 | +0.0049 ± 0.0005 | +0.0018 ± 0.0002 |
| Split Effect (LEX): B -> C2 | LR | 5 | +0.0002 ± 0.0005 | +0.0001 ± 0.0002 | +0.0002 ± 0.0003 | -0.0004 ± 0.0010 | +0.0000 ± 0.0001 |
| Split Effect (LEX): B -> C2 | RF | 5 | -0.0005 ± 0.0005 | +0.0002 ± 0.0003 | +0.0002 ± 0.0004 | -0.0005 ± 0.0008 | +0.0012 ± 0.0003 |
| Split Effect (ALL): Scenario A -> A-grp | LR | 5 | -0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0001 | +0.0000 ± 0.0000 |
| Split Effect (ALL): Scenario A -> A-grp | RF | 5 | -0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 | +0.0000 ± 0.0000 |

*Negative Δ F1 / PR-AUC / ROC-AUC indicates lower score in target relative to baseline; positive Δ Missed Phishing indicates more missed phishing URLs.*
