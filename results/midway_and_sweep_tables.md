# Experiment Result Tables — Localized vs Standard DPO

All scores are greedy **pass@1 (%) [95% bootstrap CI]**.
MBPP and MBPP+ exclude any problem in HF MBPP `train` (374) or `validation` (90) splits.

## Table 1: Untuned Model Baseline & Replication
| Model | Source | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---:|---:|---:|---:|
| Qwen2.5-Coder-0.5B-Instruct | Qwen2.5-Coder Paper | — | — | — | — |
| Qwen2.5-Coder-0.5B-Instruct | EvalPlus Leaderboard | — | — | — | — |
| Qwen2.5-Coder-0.5B-Instruct | **Our Harness (Untuned)** | — | — | — | — |
| Qwen2.5-Coder-1.5B-Instruct | Qwen2.5-Coder Paper | — | — | — | — |
| Qwen2.5-Coder-1.5B-Instruct | EvalPlus Leaderboard | — | — | — | — |
| Qwen2.5-Coder-1.5B-Instruct | **Our Harness (Untuned)** | — | — | — | — |

## Table 2: Midway Results (0.5B Model)
| Method | Pairing | $\lambda$ | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---:|---:|---:|---:|---:|
| Untuned Baseline | — | — | — | — | — | — |
| Rejection-Sampling SFT | `chosen` (dedup) | — | — | — | — | — |
| Standard DPO | `nearest` | 1.0 | — | — | — | — |

## Table 3: Post-Midway Sweep — Suffix Weight ($\lambda$)
| Model | Pairing | $\lambda$ | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---:|---:|---:|---:|---:|
| 0.5B | nearest | 0.00 | — | — | — | — |
| 0.5B | nearest | 0.25 | — | — | — | — |
| 0.5B | nearest | 0.50 | — | — | — | — |
| 0.5B | nearest | 0.75 | — | — | — | — |
| 0.5B | nearest | 1.00 | — | — | — | — |
| 1.5B | nearest | 0.00 | — | — | — | — |
| 1.5B | nearest | 0.25 | — | — | — | — |
| 1.5B | nearest | 0.50 | — | — | — | — |
| 1.5B | nearest | 0.75 | — | — | — | — |
| 1.5B | nearest | 1.00 | — | — | — | — |

## Table 4: Post-Midway Sweep — Pairs Per Problem & Pairing Ablation
| Model | Pairing | Pairs / Problem | $\lambda$ | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.5B | nearest | 1 | — | — | — | — | — |
| 0.5B | nearest | 2 | — | — | — | — | — |
| 0.5B | nearest | 4 | — | — | — | — | — |
| 0.5B | nearest | 8 | — | — | — | — | — |
| 0.5B | nearest | all | — | — | — | — | — |
| 0.5B | random | all | 1.0 | — | — | — | — |
| 0.5B | random | all | best | — | — | — | — |
| 1.5B | random | all | 1.0 | — | — | — | — |
| 1.5B | random | all | best | — | — | — | — |
