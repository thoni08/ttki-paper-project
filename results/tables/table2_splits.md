# Table 2: Train/Test Split Protocols and Group Overlap Shares (5 Seeds)

| Split Protocol | Core Scenarios | Seeds | Train Size (Mean) | Test Size (Mean) | Train Phish Share | Test Phish Share | Exact Domain Overlap | RegDomain Overlap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random Stratified | Scenario A (BASE_rand_all), Scenario B (B_rand_lex) | 5 | 176,846.0 | 58,949.0 | 42.81% | 42.81% | 8.12% ± 0.04% | 27.30% ± 0.07% |
| RegDomain-Grouped (eTLD+1) | Scenario C2 (C2_grp_lex_reg), Scenario A-grp (A_grp_all_reg) | 5 | 176,846.0 | 58,949.0 | 42.81% | 42.81% | 0.00% ± 0.00% | 0.00% ± 0.00% |

*Overlap share is the proportion of test rows whose exact `Domain` or `RegDomain` (`eTLD+1`) appears in the training split.*
