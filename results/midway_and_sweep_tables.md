# Experiment Result Tables — Localized vs Standard DPO

All scores are greedy **pass@1 (%) [95% bootstrap CI]**.
MBPP and MBPP+ exclude any problem in HF MBPP `train` (374) or `validation` (90) splits.

## Table 1: Untuned Model Baseline & Replication
| Model | Source | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---:|---:|---:|---:|
| Qwen2.5-Coder-0.5B-Instruct | Qwen2.5-Coder Paper | 61.6 | 57.3 | 52.4 | 43.7 |
| Qwen2.5-Coder-0.5B-Instruct | EvalPlus Leaderboard | — | — | — | — |
| Qwen2.5-Coder-0.5B-Instruct | **Our Harness (Untuned)** | 59.15 [51.83, 66.46] | 54.27 [46.95, 62.20] | 51.95 [45.45, 58.44] | 46.32 [40.26, 52.81] |
| Qwen2.5-Coder-1.5B-Instruct | Qwen2.5-Coder Paper | 70.7 | 66.5 | 69.2 | 59.4 |
| Qwen2.5-Coder-1.5B-Instruct | EvalPlus Leaderboard | — | — | — | — |
| Qwen2.5-Coder-1.5B-Instruct | **Our Harness (Untuned)** | 64.02 [56.71, 71.34] | 59.15 [51.83, 66.46] | 66.23 [60.17, 72.29] | 57.58 [51.08, 63.64] |

*Note: Qwen2.5-Coder-0.5B-Instruct and Qwen2.5-Coder-1.5B-Instruct are not listed on the EvalPlus leaderboard.*

## Table 2: Midway Results (0.5B Model)
| Method | Pairing | $\lambda$ | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---:|---:|---:|---:|---:|
| Untuned Baseline | — | — | 59.15 [51.83, 66.46] | 54.27 [46.95, 62.20] | 51.95 [45.45, 58.44] | 46.32 [40.26, 52.81] |
| Rejection-Sampling SFT | `chosen` (dedup) | — | 58.54 [50.61, 65.85] | 53.66 [45.73, 60.98] | 52.38 [45.89, 58.87] | 45.45 [38.96, 51.95] |
| Standard DPO | `nearest` | 1.0 | 50.61 [42.68, 57.93] | 48.17 [40.24, 56.10] | 48.05 [41.56, 54.55] | 41.13 [34.63, 47.19] |

## Table 3: Post-Midway Main Comparison — Untuned vs RFT vs Standard vs Localized DPO (0.5B + 1.5B)
| Model | Method | Pairing | $\lambda$ | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---|---:|---:|---:|---:|---:|
| 0.5B | Untuned Baseline | — | — | 59.15 [51.83, 66.46] | 54.27 [46.95, 62.20] | 51.95 [45.45, 58.44] | 46.32 [40.26, 52.81] |
| 0.5B | Rejection-Sampling SFT | `chosen` (dedup) | — | 58.54 [50.61, 65.85] | 53.66 [45.73, 60.98] | 52.38 [45.89, 58.87] | 45.45 [38.96, 51.95] |
| 0.5B | Standard DPO | `nearest` | 1.0 | 50.61 [42.68, 57.93] | 48.17 [40.24, 56.10] | 48.05 [41.56, 54.55] | 41.13 [34.63, 47.19] |
| 0.5B | Localized DPO | `nearest` | 0.0 | 48.78 [40.85, 56.10] | 46.95 [39.63, 54.27] | 47.62 [41.13, 54.11] | 40.26 [34.20, 46.75] |
| 1.5B | Untuned Baseline | — | — | 64.02 [56.71, 71.34] | 59.15 [51.83, 66.46] | 66.23 [60.17, 72.29] | 57.58 [51.08, 63.64] |
| 1.5B | Rejection-Sampling SFT | `chosen` (dedup) | — | 67.68 [60.98, 75.00] | 62.80 [55.49, 70.12] | 68.40 [62.34, 74.46] | 61.90 [55.84, 67.97] |
| 1.5B | Standard DPO | `nearest` | 1.0 | 45.12 [37.80, 53.05] | 42.07 [34.76, 50.00] | 20.35 [15.15, 25.54] | 15.58 [11.26, 20.35] |
| 1.5B | Localized DPO | `nearest` | 0.0 | 51.83 [44.51, 59.15] | 47.56 [39.63, 54.88] | 35.50 [29.44, 41.56] | 30.30 [24.68, 36.36] |
| 1.5B | Standard DPO (β=0.5, lr=5e-6) | `nearest` | 1.0 | 64.02 [56.71, 71.34] | 59.76 [52.44, 67.07] | 65.37 [59.31, 71.43] | 58.44 [51.95, 64.50] |
| 1.5B | Localized DPO (β=0.5, lr=5e-6) | `nearest` | 0.0 | 67.07 [59.76, 74.39] | 62.20 [54.88, 69.51] | 68.83 [62.77, 74.46] | 60.17 [53.68, 66.23] |

*Note: DPO rows without a β/lr label use β=0.1, lr=5e-5. The β=0.5, lr=5e-6 rerun at 1.5B was chosen from the 0.5B tuning grid after the first 1.5B runs collapsed; it was not tuned at 1.5B.*

## Table 4: Post-Midway Sweep — Suffix Weight ($\lambda$)
| Model | Pairing | $\lambda$ | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---:|---:|---:|---:|---:|
| 0.5B | nearest | 0.00 | 48.78 [40.85, 56.10] | 46.95 [39.63, 54.27] | 47.62 [41.13, 54.11] | 40.26 [34.20, 46.75] |
| 0.5B | nearest | 0.25 | 48.78 [40.85, 56.10] | 46.95 [39.63, 54.27] | 46.32 [39.83, 52.81] | 38.53 [32.47, 45.02] |
| 0.5B | nearest | 0.50 | 48.17 [40.24, 55.49] | 46.34 [38.41, 53.66] | 47.19 [40.69, 53.68] | 39.83 [33.77, 46.32] |
| 0.5B | nearest | 0.75 | 51.22 [43.29, 58.54] | 48.78 [40.85, 56.10] | 47.19 [40.69, 53.68] | 40.26 [34.20, 46.75] |
| 0.5B | nearest | 1.00 | 50.61 [42.68, 57.93] | 48.17 [40.24, 56.10] | 48.05 [41.56, 54.55] | 41.13 [34.63, 47.19] |
| 1.5B | nearest | 0.00 | 51.83 [44.51, 59.15] | 47.56 [39.63, 54.88] | 35.50 [29.44, 41.56] | 30.30 [24.68, 36.36] |
| 1.5B | nearest | 1.00 | 45.12 [37.80, 53.05] | 42.07 [34.76, 50.00] | 20.35 [15.15, 25.54] | 15.58 [11.26, 20.35] |
| 1.5B (β=0.5, lr=5e-6) | nearest | 0.00 | 67.07 [59.76, 74.39] | 62.20 [54.88, 69.51] | 68.83 [62.77, 74.46] | 60.17 [53.68, 66.23] |
| 1.5B (β=0.5, lr=5e-6) | nearest | 1.00 | 64.02 [56.71, 71.34] | 59.76 [52.44, 67.07] | 65.37 [59.31, 71.43] | 58.44 [51.95, 64.50] |

*Note: DPO rows without a β/lr label use β=0.1, lr=5e-5. The β=0.5, lr=5e-6 rerun at 1.5B was chosen from the 0.5B tuning grid after the first 1.5B runs collapsed; it was not tuned at 1.5B.*
 
## Table 5: Post-Midway Sweep — Pairs Per Problem & Pairing Ablation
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

## Table 6: β / Learning-Rate Tuning (0.5B, nearest pairing, standard DPO λ = 1)
| β | lr | MBPP val pass@1 | Train loss | Train acc. | Chosen log-ratio | Rejected log-ratio |
|---:|---:|---:|---:|---:|---:|---:|
| — | — (untuned) | 45.6 (41/90) | — | — | — | — |
| **0.1** | **5e-5** (midway, kept) | **43.3 (39/90)** | 0.284 | 0.88 | −3.00 | −23.96 |
| 0.3 | 1e-5 | 38.9 (35/90) | 0.514 | 0.83 | +0.85 | −0.68 |
| 0.3 | 5e-6 | 41.1 (37/90) | 0.593 | 0.81 | +0.53 | −0.23 |
| 0.5 | 1e-5 | 41.1 (37/90) | 0.447 | 0.84 | +0.93 | −0.50 |
| 0.5 | 5e-6 | 41.1 (37/90) | 0.543 | 0.84 | +0.53 | −0.21 |

*Note: Scores are on the 90-problem MBPP validation split (used only for tuning)

## Table 7: β / Learning-Rate Comparison (1.5B, nearest pairing, λ = 0 and 1)
| β | lr | λ | Train loss | Train acc. | Chosen log-ratio | Rejected log-ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 5e-5 | 0 | 0.118 | 0.96 | −20.66 | −74.22 |
| 0.1 | 5e-5 | 1 | 0.094 | 0.97 | −54.37 | −117.27 |
| 0.5 | 5e-6 | 0 | 0.284 | 0.91 | +0.80 | −2.56 |
| 0.5 | 5e-6 | 1 | 0.282 | 0.93 | +0.43 | −6.91 |

*Note: Values at the final training step (120). Every run started at loss 0.6931 (ln 2).*