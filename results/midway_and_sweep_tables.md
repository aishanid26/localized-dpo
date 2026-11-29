# Experiment Result Tables — Localized vs Standard DPO

All scores are greedy **pass@1 (%) [95% bootstrap CI]**.
MBPP and MBPP+ exclude any problem in HF MBPP `train` (374) or `validation` (90) splits.

## Table 1: Untuned Model Baseline & Replication
| Model | Source | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---:|---:|---:|---:|
| Qwen2.5-Coder-0.5B-Instruct | Qwen2.5-Coder Paper | 61.6 | 57.3 | 52.4 | 43.7 |
| Qwen2.5-Coder-0.5B-Instruct | EvalPlus Leaderboard | - | — | — | — | not listed on eval leaderboard
| Qwen2.5-Coder-0.5B-Instruct | **Our Harness (Untuned)** | 59.15 [51.83, 66.46] | 54.27 [46.95, 62.20] | 51.95 [45.45, 58.44] | 46.32 [40.26, 52.81] |
| Qwen2.5-Coder-1.5B-Instruct | Qwen2.5-Coder Paper | 70.7 | 66.5 | 69.2 | 59.4 |
| Qwen2.5-Coder-1.5B-Instruct | EvalPlus Leaderboard | — | — | — | — | not listed on eval leaderboard
| Qwen2.5-Coder-1.5B-Instruct | **Our Harness (Untuned)** | 64.02 [56.71, 71.34] | 59.15 [51.83, 66.46] | 66.23 [60.17, 72.29] | 57.58 [51.08, 63.64] |

## Table 2: Midway Results (0.5B Model)
| Method | Pairing | $\lambda$ | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---:|---:|---:|---:|---:|
| Untuned Baseline | — | — | 59.15 [51.83, 66.46] | 54.27 [46.95, 62.20] | 51.95 [45.45, 58.44] | 46.32 [40.26, 52.81] |
| Rejection-Sampling SFT | `chosen` (dedup) | — | 58.54 [50.61, 65.85] | 53.66 [45.73, 60.98] | 52.38 [45.89, 58.87] | 45.45 [38.96, 51.95] |
| Standard DPO | `nearest` | 1.0 | 50.61 [42.68, 57.93] | 48.17 [40.24, 56.10] | 48.05 [41.56, 54.55] | 41.13 [34.63, 47.19] |

## Table 3: Post-Midway Sweep — Suffix Weight ($\lambda$)
| Model | Pairing | $\lambda$ | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---:|---:|---:|---:|---:|
| 0.5B | nearest | 0.00 | — | — | — | — |
| 0.5B | nearest | 0.25 | — | — | — | — |
| 0.5B | nearest | 0.50 | — | — | — | — |
| 0.5B | nearest | 0.75 | — | — | — | — |
| 0.5B | nearest | 1.00 | — | — | — | — |
 
## Table 4: Post-Midway Sweep — Pairs Per Problem & Pairing Ablation
| Model | Pairing | Pairs / Problem | $\lambda$ | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.5B | nearest | 1 | 0.0 | 52.44 | 49.39 | 52.81 | 45.45 |
| 0.5B | nearest | 1 | 1.0 | 51.83 | 48.78 | 52.81 | 45.45 |
| 0.5B | nearest | 2 | 0.0 | 54.27 | 51.22 | 50.22 | 43.72 |
| 0.5B | nearest | 2 | 1.0 | 54.27 | 51.22 | 50.22 | 42.86 |
| 0.5B | nearest | 4 | 0.0 | 53.05 | 49.39 | 51.08 | 44.59 |
| 0.5B | nearest | 4 | 1.0 | 58.05 | 55.49 | 53.25 | 45.45 |
| 0.5B | nearest | all | 0.0 | 47.56 | 45.73 | 47.19 | 38.96 |
| 0.5B | nearest | all | 1.0 | 51.83 | 48.78 | 49.78 | 41.99 |
| 0.5B | random | all | 0.0 | 53.05 | 50.61 | 53.25 | 44.59 |
| 0.5B | random | all | 1.0 | 53.05 | 50.00 | 56.71 | 47.62 |