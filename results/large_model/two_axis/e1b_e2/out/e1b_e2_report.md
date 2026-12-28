# Large-4 Axis 1 Report — E1b (Mixtral & Best-Prompt) + E2 (Scorer, Stopping, +Qwen3.5-9B)

- Telemetry measured: `False` (`proxy_defaults`)
- Limit: `0`, Seeds: `3`

## HOTPOTQA (n=700, groups=700, yes/no=6.29%)

### Data Audit

| LLM | Missing | Empty/Invalid | Cut-off | Tin | Tout |
| :-- | --: | --: | --: | --: | --: |
| qwen2p5_7b | 0 | 40 | 0 | 1391.6 | 4.5 |
| llama3_8b | 0 | 10 | 0 | 1351.7 | 4.0 |
| mixtral_8x7b | 0 | 12 | 2 | 1537.2 | 5.8 |
| gpt_oss_20b | 0 | 3 | 44 | 1391.5 | 54.8 |
| qwen3p5_9b:raw | 0 | 10 | - | 1285.6 | 4.4 |
| qwen3p5_9b:reason | 0 | 11 | - | 984.6 | 55.2 |

### E1b & E2a — Pools & Aggregators (5-fold Nested CV)

| Pool | Best Single | MV | MBR (0-train) | MSE Scorer | Listwise Scorer | Ceiling |
| :-- | --: | --: | --: | --: | --: | --: |
| 4x6 (24) | 80.34 | 76.53 | 76.78 | 80.92 | 81.05 | 88.24 |
| 3x6_no_mixtral (18) | 80.34 | 76.44 | 76.96 | 81.28 | 81.22 | 87.73 |
| 3x2_nested_per_bb (6) | 80.34 | 76.78 | 77.72 | 80.75 | 80.28 | - |
| 3x2_nested_global (6) | 80.34 | 76.89 | 77.18 | 80.63 | 81.16 | - |
| 3x1_nested_best_prompt (3) | 80.34 | 76.2 | 76.73 | 80.82 | 80.68 | - |
| 4raw (4) | 78.44 | 76.14 | 75.42 | 79.31 | 79.47 | 84.8 |
| 3raw_no_mixtral (3) | 78.44 | 76.05 | 76.15 | 79.72 | 78.99 | 84.01 |

- **Mixtral prune gate (`3x6 - 4x6`)**: MSE +0.36 [-0.36; +1.10], Listwise +0.16 [-0.33; +0.60] → pass=`True`
- `3x2_nested - 3x6` Listwise: -0.94 [-1.98; -0.00]; `3x1_nested - 3x6` Listwise: -0.54 [-1.80; +0.71]

### E2b — Early Stopping (Strong-First vs Fast-First, 3raw)

- k=1 diagnostics: `Fast k=1 - Strong k=1` = **-5.88**, `Fast k=1 - k=3` = **-3.59**, recommend logprobs backfill = `True`

| Order | Policy | F1 | Calls | est s/q | Δ vs k=3 (95% CI) |
| :-- | :-- | --: | --: | --: | :-- |
| strong_first_3raw | mbr_always_1 | 78.44 | 1.0 | 2.2 | - |
| strong_first_3raw | mbr_always_2 | 75.86 | 2.0 | 3.2 | - |
| strong_first_3raw | mbr_always_3 | 76.8 | 3.0 | 4.3 | - |
| strong_first_3raw | cascade_k2_tau_0.7 | 76.82 | 2.246 | 3.47 | +0.02 [-0.09; +0.14] |
| strong_first_3raw | cascade_k2_tau_0.85 | 76.76 | 2.26 | 3.486 | -0.04 [-0.10; +0.00] |
| strong_first_3raw | learned_stop_p_0.005 | 79.0 | 1.096 | 2.243 | -0.64 [-1.30; -0.09] |
| strong_first_3raw | learned_stop_p_0.01 | 78.98 | 1.074 | 2.243 | -0.66 [-1.32; -0.09] |
| strong_first_3raw | learned_stop_p_0.02 | 78.86 | 1.056 | 2.239 | -0.78 [-1.51; -0.15] |
| fast_first_3raw | mbr_always_1 | 72.56 | 1.0 | 1.0 | - |
| fast_first_3raw | mbr_always_2 | 70.93 | 2.0 | 2.1 | - |
| fast_first_3raw | mbr_always_3 | 76.15 | 3.0 | 4.3 | - |
| fast_first_3raw | cascade_k2_tau_0.7 | 76.13 | 2.264 | 2.681 | -0.02 [-0.13; +0.08] |
| fast_first_3raw | cascade_k2_tau_0.85 | 76.16 | 2.277 | 2.71 | +0.00 [-0.05; +0.06] |
| fast_first_3raw | learned_stop_p_0.005 | 77.78 | 2.502 | 3.132 | -1.70 [-2.88; -0.64] |
| fast_first_3raw | learned_stop_p_0.01 | 76.74 | 2.278 | 2.672 | -2.73 [-4.16; -1.43] |
| fast_first_3raw | learned_stop_p_0.02 | 75.55 | 1.823 | 1.899 | -3.92 [-5.70; -2.12] |

### E2c — Plug-and-Play + Qwen3.5-9B (ref: `gpt_oss_20b:raw`)

| Combo | MBR F1 | MSE Scorer | Listwise Scorer | Listwise vs Best Single (95% CI) | Ceiling |
| :-- | --: | --: | --: | :-- | --: |
| Qwen3.5-9B (raw) | 78.07 | - | - | - | - |
| gpt-oss-20b (raw) | 78.44 | - | - | - | - |
| 9b_plus_20b | 77.38 | 79.4 | 79.87 | +1.43 [+0.08; +2.81] | 82.91 |
| 9b_plus_20b_plus_7b | 79.12 | 80.01 | 80.02 | +1.58 [+0.17; +3.02] | 84.67 |
| 9b_plus_3x1 | 77.71 | 81.36 | 81.29 | +2.85 [+1.11; +4.63] | 86.41 |

## NEWSQA (n=510, groups=71, yes/no=2.55%)

### Data Audit

| LLM | Missing | Empty/Invalid | Cut-off | Tin | Tout |
| :-- | --: | --: | --: | --: | --: |
| qwen2p5_7b | 0 | 0 | 0 | 1229.5 | 5.9 |
| llama3_8b | 0 | 0 | 0 | 1219.5 | 5.0 |
| mixtral_8x7b | 0 | 4 | 1 | 1364.6 | 6.2 |
| gpt_oss_20b | 0 | 0 | 11 | 1264.3 | 49.4 |
| qwen3p5_9b:raw | 0 | 0 | - | 1121.6 | 5.1 |
| qwen3p5_9b:reason | 0 | 3 | - | 820.6 | 50.3 |

### E1b & E2a — Pools & Aggregators (5-fold Nested CV)

| Pool | Best Single | MV | MBR (0-train) | MSE Scorer | Listwise Scorer | Ceiling |
| :-- | --: | --: | --: | --: | --: | --: |
| 4x6 (24) | 64.72 | 64.01 | 63.94 | 66.97 | 67.64 | 81.25 |
| 3x6_no_mixtral (18) | 64.72 | 64.14 | 63.56 | 66.46 | 68.03 | 79.65 |
| 3x2_nested_per_bb (6) | 64.72 | 63.67 | 64.24 | 64.58 | 66.38 | - |
| 3x2_nested_global (6) | 63.56 | 64.33 | 64.3 | 64.3 | 66.26 | - |
| 3x1_nested_best_prompt (3) | 64.72 | 63.92 | 64.08 | 65.56 | 66.19 | - |
| 4raw (4) | 64.05 | 64.41 | 63.51 | 65.64 | 66.87 | 76.37 |
| 3raw_no_mixtral (3) | 64.05 | 63.9 | 62.98 | 65.62 | 66.57 | 75.0 |

- **Mixtral prune gate (`3x6 - 4x6`)**: MSE -0.51 [-1.85; +0.79], Listwise +0.39 [-0.95; +1.67] → pass=`True`
- `3x2_nested - 3x6` Listwise: -1.64 [-3.37; +0.07]; `3x1_nested - 3x6` Listwise: -1.84 [-3.59; +0.04]

### E2b — Early Stopping (Strong-First vs Fast-First, 3raw)

- k=1 diagnostics: `Fast k=1 - Strong k=1` = **+0.79**, `Fast k=1 - k=3` = **+1.07**, recommend logprobs backfill = `False`

| Order | Policy | F1 | Calls | est s/q | Δ vs k=3 (95% CI) |
| :-- | :-- | --: | --: | --: | :-- |
| strong_first_3raw | mbr_always_1 | 63.26 | 1.0 | 2.2 | - |
| strong_first_3raw | mbr_always_2 | 61.63 | 2.0 | 3.2 | - |
| strong_first_3raw | mbr_always_3 | 63.42 | 3.0 | 4.3 | - |
| strong_first_3raw | cascade_k2_tau_0.7 | 63.12 | 2.314 | 3.545 | -0.30 [-0.60; -0.05] |
| strong_first_3raw | cascade_k2_tau_0.85 | 63.4 | 2.367 | 3.603 | -0.02 [-0.07; +0.00] |
| strong_first_3raw | learned_stop_p_0.005 | 65.22 | 1.641 | 2.626 | -0.32 [-1.65; +0.97] |
| strong_first_3raw | learned_stop_p_0.01 | 64.89 | 1.559 | 2.557 | -0.66 [-2.05; +0.72] |
| strong_first_3raw | learned_stop_p_0.02 | 64.84 | 1.375 | 2.421 | -0.70 [-2.21; +0.78] |
| fast_first_3raw | mbr_always_1 | 64.05 | 1.0 | 1.0 | - |
| fast_first_3raw | mbr_always_2 | 59.37 | 2.0 | 2.1 | - |
| fast_first_3raw | mbr_always_3 | 62.98 | 3.0 | 4.3 | - |
| fast_first_3raw | cascade_k2_tau_0.7 | 62.79 | 2.327 | 2.82 | -0.19 [-0.39; -0.02] |
| fast_first_3raw | cascade_k2_tau_0.85 | 62.88 | 2.355 | 2.881 | -0.09 [-0.22; +0.03] |
| fast_first_3raw | learned_stop_p_0.005 | 64.97 | 1.634 | 1.52 | -0.15 [-1.44; +1.27] |
| fast_first_3raw | learned_stop_p_0.01 | 64.75 | 1.358 | 1.263 | -0.37 [-1.82; +1.18] |
| fast_first_3raw | learned_stop_p_0.02 | 64.26 | 1.211 | 1.17 | -0.85 [-2.53; +0.95] |

### E2c — Plug-and-Play + Qwen3.5-9B (ref: `qwen3p5_9b:raw`)

| Combo | MBR F1 | MSE Scorer | Listwise Scorer | Listwise vs Best Single (95% CI) | Ceiling |
| :-- | --: | --: | --: | :-- | --: |
| Qwen3.5-9B (raw) | 65.78 | - | - | - | - |
| gpt-oss-20b (raw) | 63.26 | - | - | - | - |
| 9b_plus_20b | 63.49 | 66.64 | 67.83 | +2.06 [+0.22; +3.99] | 72.71 |
| 9b_plus_20b_plus_7b | 66.38 | 67.96 | 68.09 | +2.31 [+0.12; +4.47] | 75.36 |
| 9b_plus_3x1 | 65.98 | 68.29 | 68.74 | +2.97 [+1.07; +5.08] | 78.22 |

## VIMQA (n=698, groups=698, yes/no=46.28%)

### Data Audit

| LLM | Missing | Empty/Invalid | Cut-off | Tin | Tout |
| :-- | --: | --: | --: | --: | --: |
| qwen2p5_7b | 0 | 0 | 0 | 1489.2 | 4.9 |
| llama3_8b | 0 | 0 | 1 | 1409.9 | 5.0 |
| mixtral_8x7b | 0 | 0 | 47 | 2850.6 | 14.0 |
| gpt_oss_20b | 0 | 0 | 11 | 1544.9 | 59.2 |
| qwen3p5_9b:raw | 0 | 0 | - | 1377.0 | 5.0 |
| qwen3p5_9b:reason | 0 | 1 | - | 1330.0 | 45.9 |

### E1b & E2a — Pools & Aggregators (5-fold Nested CV)

| Pool | Best Single | MV | MBR (0-train) | MSE Scorer | Listwise Scorer | Ceiling |
| :-- | --: | --: | --: | --: | --: | --: |
| 4x6 (24) | 79.87 | 71.17 | 72.56 | 83.11 | 84.18 | 93.5 |
| 3x6_no_mixtral (18) | 79.87 | 72.92 | 73.57 | 82.79 | 83.95 | 91.87 |
| 3x2_nested_per_bb (6) | 79.87 | 72.43 | 72.38 | 84.43 | 84.54 | - |
| 3x2_nested_global (6) | 81.14 | 73.87 | 74.16 | 84.27 | 84.79 | - |
| 3x1_nested_best_prompt (3) | 79.87 | 72.83 | 73.15 | 81.69 | 81.95 | - |
| 4raw (4) | 79.95 | 71.54 | 71.45 | 82.54 | 83.15 | 90.74 |
| 3raw_no_mixtral (3) | 79.95 | 73.43 | 73.38 | 82.39 | 82.71 | 89.33 |

- **Mixtral prune gate (`3x6 - 4x6`)**: MSE -0.33 [-1.17; +0.54], Listwise -0.23 [-1.17; +0.63] → pass=`True`
- `3x2_nested - 3x6` Listwise: +0.59 [-0.57; +1.77]; `3x1_nested - 3x6` Listwise: -2.00 [-3.48; -0.62]

#### ViMQA Non-Yes/No Slice

| Pool | Best Single | MBR | MSE Scorer | Listwise Scorer |
| :-- | --: | --: | --: | --: |
| 4x6 | 69.99 | 71.85 | 73.37 | 75.62 |
| 3x6_no_mixtral | 69.99 | 71.87 | 73.03 | 75.1 |
| 3x2_nested_per_bb | 69.99 | 71.79 | 75.03 | 75.49 |
| 3x2_nested_global | 71.02 | 72.44 | 74.45 | 75.7 |
| 3x1_nested_best_prompt | 69.99 | 71.35 | 73.38 | 74.31 |
| 4raw | 68.8 | 69.52 | 73.29 | 74.24 |
| 3raw_no_mixtral | 68.8 | 70.99 | 73.45 | 74.14 |

### E2b — Early Stopping (Strong-First vs Fast-First, 3raw)

- k=1 diagnostics: `Fast k=1 - Strong k=1` = **-11.06**, `Fast k=1 - k=3` = **-4.49**, recommend logprobs backfill = `True`

| Order | Policy | F1 | Calls | est s/q | Δ vs k=3 (95% CI) |
| :-- | :-- | --: | --: | --: | :-- |
| strong_first_3raw | mbr_always_1 | 79.95 | 1.0 | 2.2 | - |
| strong_first_3raw | mbr_always_2 | 78.93 | 2.0 | 3.2 | - |
| strong_first_3raw | mbr_always_3 | 75.35 | 3.0 | 4.3 | - |
| strong_first_3raw | cascade_k2_tau_0.7 | 75.21 | 2.35 | 3.585 | -0.14 [-0.30; -0.00] |
| strong_first_3raw | cascade_k2_tau_0.85 | 75.33 | 2.372 | 3.61 | -0.02 [-0.06; +0.00] |
| strong_first_3raw | learned_stop_p_0.005 | 81.57 | 1.335 | 2.43 | -1.12 [-2.21; -0.09] |
| strong_first_3raw | learned_stop_p_0.01 | 81.2 | 1.256 | 2.364 | -1.49 [-2.66; -0.38] |
| strong_first_3raw | learned_stop_p_0.02 | 80.93 | 1.163 | 2.304 | -1.75 [-2.97; -0.60] |
| fast_first_3raw | mbr_always_1 | 68.89 | 1.0 | 1.0 | - |
| fast_first_3raw | mbr_always_2 | 66.48 | 2.0 | 2.1 | - |
| fast_first_3raw | mbr_always_3 | 73.38 | 3.0 | 4.3 | - |
| fast_first_3raw | cascade_k2_tau_0.7 | 73.43 | 2.395 | 2.97 | +0.04 [-0.06; +0.15] |
| fast_first_3raw | cascade_k2_tau_0.85 | 73.4 | 2.421 | 3.027 | +0.02 [+0.00; +0.06] |
| fast_first_3raw | learned_stop_p_0.005 | 81.98 | 2.182 | 2.6 | -0.40 [-1.31; +0.40] |
| fast_first_3raw | learned_stop_p_0.01 | 81.92 | 1.901 | 2.198 | -0.46 [-1.45; +0.51] |
| fast_first_3raw | learned_stop_p_0.02 | 81.52 | 1.645 | 1.889 | -0.86 [-2.00; +0.25] |

### E2c — Plug-and-Play + Qwen3.5-9B (ref: `qwen3p5_9b:raw`)

| Combo | MBR F1 | MSE Scorer | Listwise Scorer | Listwise vs Best Single (95% CI) | Ceiling |
| :-- | --: | --: | --: | :-- | --: |
| Qwen3.5-9B (raw) | 84.42 | - | - | - | - |
| gpt-oss-20b (raw) | 79.95 | - | - | - | - |
| 9b_plus_20b | 80.69 | 87.16 | 86.57 | +2.14 [+0.79; +3.56] | 90.58 |
| 9b_plus_20b_plus_7b | 82.72 | 86.7 | 86.91 | +2.49 [+1.09; +4.02] | 92.18 |
| 9b_plus_3x1 | 82.01 | 85.47 | 85.87 | +1.45 [+0.12; +2.87] | 92.6 |

## VIQUAD (n=700, groups=642, yes/no=0.57%)

### Data Audit

| LLM | Missing | Empty/Invalid | Cut-off | Tin | Tout |
| :-- | --: | --: | --: | --: | --: |
| qwen2p5_7b | 0 | 0 | 3 | 603.2 | 10.1 |
| llama3_8b | 0 | 0 | 6 | 582.3 | 11.8 |
| mixtral_8x7b | 0 | 0 | 148 | 1214.4 | 30.7 |
| gpt_oss_20b | 0 | 1 | 5 | 674.2 | 55.0 |
| qwen3p5_9b:raw | 0 | 0 | - | 543.0 | 11.1 |
| qwen3p5_9b:reason | 0 | 0 | - | 496.0 | 51.4 |

### E1b & E2a — Pools & Aggregators (5-fold Nested CV)

| Pool | Best Single | MV | MBR (0-train) | MSE Scorer | Listwise Scorer | Ceiling |
| :-- | --: | --: | --: | --: | --: | --: |
| 4x6 (24) | 69.88 | 73.27 | 73.66 | 76.64 | 77.16 | 89.33 |
| 3x6_no_mixtral (18) | 69.88 | 72.77 | 73.66 | 76.79 | 76.26 | 86.25 |
| 3x2_nested_per_bb (6) | 69.88 | 72.24 | 73.0 | 75.86 | 75.49 | - |
| 3x2_nested_global (6) | 69.87 | 71.72 | 72.7 | 75.79 | 75.65 | - |
| 3x1_nested_best_prompt (3) | 69.88 | 71.65 | 72.55 | 74.81 | 75.37 | - |
| 4raw (4) | 70.19 | 71.88 | 72.76 | 75.24 | 75.62 | 83.92 |
| 3raw_no_mixtral (3) | 70.19 | 71.57 | 72.72 | 75.71 | 75.83 | 81.7 |

- **Mixtral prune gate (`3x6 - 4x6`)**: MSE +0.16 [-0.61; +0.95], Listwise -0.90 [-1.83; -0.02] → pass=`True`
- `3x2_nested - 3x6` Listwise: -0.77 [-1.73; +0.14]; `3x1_nested - 3x6` Listwise: -0.90 [-2.01; +0.17]

### E2b — Early Stopping (Strong-First vs Fast-First, 3raw)

- k=1 diagnostics: `Fast k=1 - Strong k=1` = **+4.51**, `Fast k=1 - k=3` = **-1.87**, recommend logprobs backfill = `False`

| Order | Policy | F1 | Calls | est s/q | Δ vs k=3 (95% CI) |
| :-- | :-- | --: | --: | --: | :-- |
| strong_first_3raw | mbr_always_1 | 66.34 | 1.0 | 2.2 | - |
| strong_first_3raw | mbr_always_2 | 66.83 | 2.0 | 3.2 | - |
| strong_first_3raw | mbr_always_3 | 72.64 | 3.0 | 4.3 | - |
| strong_first_3raw | cascade_k2_tau_0.7 | 71.88 | 2.419 | 3.66 | -0.76 [-1.10; -0.45] |
| strong_first_3raw | cascade_k2_tau_0.85 | 72.49 | 2.537 | 3.791 | -0.15 [-0.27; -0.05] |
| strong_first_3raw | learned_stop_p_0.005 | 75.04 | 2.371 | 3.477 | -0.64 [-1.39; +0.15] |
| strong_first_3raw | learned_stop_p_0.01 | 74.59 | 2.198 | 3.293 | -1.08 [-1.92; -0.22] |
| strong_first_3raw | learned_stop_p_0.02 | 74.24 | 1.979 | 3.064 | -1.43 [-2.38; -0.46] |
| fast_first_3raw | mbr_always_1 | 70.85 | 1.0 | 1.0 | - |
| fast_first_3raw | mbr_always_2 | 67.44 | 2.0 | 2.1 | - |
| fast_first_3raw | mbr_always_3 | 72.72 | 3.0 | 4.3 | - |
| fast_first_3raw | cascade_k2_tau_0.7 | 72.37 | 2.339 | 2.845 | -0.35 [-0.67; -0.04] |
| fast_first_3raw | cascade_k2_tau_0.85 | 72.69 | 2.43 | 3.046 | -0.03 [-0.13; +0.06] |
| fast_first_3raw | learned_stop_p_0.005 | 74.56 | 2.065 | 2.08 | -1.05 [-1.75; -0.38] |
| fast_first_3raw | learned_stop_p_0.01 | 74.14 | 1.93 | 1.916 | -1.48 [-2.31; -0.68] |
| fast_first_3raw | learned_stop_p_0.02 | 73.77 | 1.68 | 1.544 | -1.85 [-2.78; -0.89] |

### E2c — Plug-and-Play + Qwen3.5-9B (ref: `qwen3p5_9b:raw`)

| Combo | MBR F1 | MSE Scorer | Listwise Scorer | Listwise vs Best Single (95% CI) | Ceiling |
| :-- | --: | --: | --: | :-- | --: |
| Qwen3.5-9B (raw) | 79.21 | - | - | - | - |
| gpt-oss-20b (raw) | 66.34 | - | - | - | - |
| 9b_plus_20b | 71.7 | 79.16 | 79.27 | +0.06 [-0.49; +0.64] | 83.31 |
| 9b_plus_20b_plus_7b | 76.02 | 78.91 | 79.45 | +0.24 [-0.57; +1.08] | 85.36 |
| 9b_plus_3x1 | 74.94 | 78.82 | 79.34 | +0.13 [-0.88; +1.14] | 87.23 |

