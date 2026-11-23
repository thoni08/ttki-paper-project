# Table 5: Inference Latency, Throughput, and Model Size Benchmarks

| Scenario | Split | Features | Model | Seeds | Batch Latency (ms/1k) | Single Latency (ms/URL) | Batch Throughput (URLs/s) | Model Size (KB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Scenario A (BASE_rand_all) | Random Stratified | ALL (50) | LR | 11,22,33 | 0.55 (IQR 0.12) | 0.3848 (IQR 0.0592) | 1,804,567 | 2.88 |
| Scenario A (BASE_rand_all) | Random Stratified | ALL (50) | RF | 11,22,33 | 27.49 (IQR 1.07) | 20.2809 (IQR 2.0127) | 36,375 | 4948.75 |
| Scenario B (B_rand_lex) | Random Stratified | LEX (18) | LR | 11,22,33 | 0.40 (IQR 0.01) | 0.3444 (IQR 0.0158) | 2,486,313 | 1.88 |
| Scenario B (B_rand_lex) | Random Stratified | LEX (18) | RF | 11,22,33 | 34.03 (IQR 0.73) | 15.0312 (IQR 0.5199) | 29,384 | 21247.02 |
| Scenario C2 (C2_grp_lex_reg) | RegDomain-Grouped | LEX (18) | LR | 11,22,33 | 0.39 (IQR 0.01) | 0.3352 (IQR 0.0107) | 2,532,466 | 1.88 |
| Scenario C2 (C2_grp_lex_reg) | RegDomain-Grouped | LEX (18) | RF | 11,22,33 | 32.83 (IQR 0.41) | 14.9072 (IQR 0.1594) | 30,463 | 20959.36 |
| Scenario A-grp (A_grp_all_reg) | RegDomain-Grouped | ALL (50) | LR | 11,22,33 | 0.46 (IQR 0.01) | 0.3468 (IQR 0.0252) | 2,163,453 | 2.88 |
| Scenario A-grp (A_grp_all_reg) | RegDomain-Grouped | ALL (50) | RF | 11,22,33 | 24.87 (IQR 0.37) | 16.4619 (IQR 0.4826) | 40,211 | 4936.41 |

*Measured on fixed-seed random samples of pre-extracted NumPy test arrays (excludes URL parsing and HTTP/HTML fetch); Random Forest timed with `n_jobs=1`; timing seeds: `[11, 22, 33]`; platform: `Intel(R) Core(TM) i7-8650U CPU @ 1.90GHz | x86_64 | Linux-7.1.5-arch1-2-x86_64-with-glibc2.44`.*
