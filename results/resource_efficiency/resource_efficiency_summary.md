# Resource-Efficient AgentRouter Report (Task 1)

- **Runs root:** `runs/res_eff`
- **Tasks:** hotpotqa, newsqa

## HOTPOTQA

| Tier / Method | F1 (%) | EM (%) | Calls/q | Latency (s/q) | Est. Tokens | VRAM (GB) | Savings vs Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline S1 (48-call, 4 BB) | 51.58±0.65 | 39.00 | 48.00 | 13.96 | 37680 | 27.3 | 0% calls / 0% lat |
| T2-Ref: KG-LLM-24 (K=24) | 51.54±1.23 | 40.00 | 48.00 | 15.80 | 38833 | 27.3 | 0% calls / -13% lat |
| T2: KG-ZeroLLM (K=24) | 51.15±0.71 | 39.67 | 24.00 | 10.04 | 18433 | 27.3 | 50% calls / 28% lat |
| T4a: 24-Pool + Adaptive Top-p (p=0.80) | 51.11±0.14 | 39.00 | 12.00 | 3.73 | 9161 | 27.3 | 75% calls / 73% lat |
| T4b: 24-Pool + Entropy-Gated | 51.26±1.10 | 38.67 | 5.99 | 1.74 | 4564 | 27.3 | 88% calls / 88% lat |
| T4c: 24-Pool + Early-Exit Cascade | 50.82±0.42 | 38.00 | 3.45 | 1.11 | 2620 | 27.3 | 93% calls / 92% lat |
| T3a: Pool-18 (No Gemma2) + Best Cascade | 51.68±3.11 | 38.67 | 5.92 | 1.47 | 4508 | 21.3 | 88% calls / 89% lat |
| T3b: Pool-12 (3×4 Fast) + Best Cascade | 50.54±1.58 | 38.00 | 5.60 | 1.48 | 4231 | 21.3 | 88% calls / 89% lat |
| T3c: Pool-12 (Val-Guided) + Best Cascade | 48.68±0.73 | 36.67 | 5.46 | 1.54 | 4156 | 27.3 | 89% calls / 89% lat |
| T3d: Pool-8 (Val-Guided) + Best Cascade | 52.04±1.15 | 39.00 | 5.15 | 1.47 | 3963 | 27.3 | 89% calls / 89% lat |
| T3e: Pool-6 (3×2 Minimal) + Best Cascade | 50.68±1.23 | 38.67 | 2.90 | 0.92 | 2098 | 21.3 | 94% calls / 93% lat |

### HOTPOTQA Cost-Aware Sweep (`lambda_cost × cost_beta`)

| Experiment | Best Adaptive F1 (%) | Avg #Ag | Lat (s/q) | Best Cascade F1 (%) | Cascade Avg #Ag | Cascade Lat (s/q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `R3_cost_lam0p04_beta0p0` | 51.22 | 12.00 | 3.87 | 50.59 | 3.53 | 1.18 |
| `R3_cost_lam0p04_beta0p5` | 51.29 | 7.09 | 1.88 | 50.59 | 3.53 | 1.18 |
| `R3_cost_lam0p04_beta1p0` | 50.54 | 7.14 | 1.77 | 50.59 | 3.53 | 1.18 |
| `R3_cost_lam0p04_beta1p5` | 50.42 | 5.19 | 1.31 | 50.59 | 3.53 | 1.18 |
| `R3_cost_lam0p08_beta0p0` | 51.04 | 12.00 | 3.74 | 50.87 | 3.45 | 1.12 |
| `R3_cost_lam0p08_beta0p5` | 50.71 | 12.00 | 3.24 | 50.87 | 3.45 | 1.12 |
| `R3_cost_lam0p08_beta1p0` | 50.72 | 12.00 | 2.92 | 50.87 | 3.45 | 1.12 |
| `R3_cost_lam0p08_beta1p5` | 51.42 | 12.00 | 2.69 | 50.87 | 3.45 | 1.12 |
| `R3_cost_lam0p0_beta0p0` | 51.05 | 11.12 | 3.72 | 50.42 | 5.79 | 1.93 |
| `R3_cost_lam0p0_beta0p5` | 50.40 | 3.26 | 1.04 | 50.42 | 5.79 | 1.93 |
| `R3_cost_lam0p0_beta1p0` | 50.54 | 3.30 | 0.99 | 50.42 | 5.79 | 1.93 |
| `R3_cost_lam0p0_beta1p5` | 50.54 | 3.33 | 0.96 | 50.42 | 5.79 | 1.93 |
| `R3_cost_lam0p15_beta0p0` | 50.80 | 12.00 | 3.62 | 50.00 | 4.13 | 1.30 |
| `R3_cost_lam0p15_beta0p5` | 50.75 | 12.00 | 3.17 | 50.00 | 4.13 | 1.30 |
| `R3_cost_lam0p15_beta1p0` | 50.77 | 6.73 | 1.66 | 50.00 | 4.13 | 1.30 |
| `R3_cost_lam0p15_beta1p5` | 50.49 | 11.89 | 2.66 | 50.00 | 4.13 | 1.30 |
| `R3_cost_lam0p3_beta0p0` | 51.33 | 12.00 | 3.21 | 50.73 | 3.42 | 1.06 |
| `R3_cost_lam0p3_beta0p5` | 51.00 | 12.00 | 2.91 | 50.73 | 3.42 | 1.06 |
| `R3_cost_lam0p3_beta1p0` | 51.37 | 11.96 | 2.69 | 50.73 | 3.42 | 1.06 |
| `R3_cost_lam0p3_beta1p5` | 50.76 | 11.96 | 2.59 | 50.73 | 3.42 | 1.06 |

## NEWSQA

| Tier / Method | F1 (%) | EM (%) | Calls/q | Latency (s/q) | Est. Tokens | VRAM (GB) | Savings vs Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline S1 (48-call, 4 BB) | 65.28±0.24 | 51.47 | 48.00 | 12.00 | 37680 | 27.3 | 0% calls / 0% lat |
| T2-Ref: KG-LLM-24 (K=24) | 63.97±0.28 | 50.49 | 48.00 | 13.32 | 38840 | 27.3 | 0% calls / -11% lat |
| T2: KG-ZeroLLM (K=24) | 64.04±0.56 | 49.51 | 24.00 | 9.77 | 18440 | 27.3 | 50% calls / 19% lat |
| T4a: 24-Pool + Adaptive Top-p (p=0.70) | 63.40±0.85 | 49.51 | 11.23 | 3.44 | 8491 | 27.3 | 77% calls / 71% lat |
| T4b: 24-Pool + Entropy-Gated | 63.40±0.85 | 49.51 | 11.34 | 3.52 | 8573 | 27.3 | 76% calls / 71% lat |
| T4c: 24-Pool + Early-Exit Cascade | 62.95±1.10 | 47.55 | 3.67 | 0.90 | 2764 | 27.3 | 92% calls / 92% lat |
| T3a: Pool-18 (No Gemma2) + Best Cascade | 63.64±1.44 | 49.02 | 3.04 | 0.55 | 2296 | 21.3 | 94% calls / 95% lat |
| T3b: Pool-12 (3×4 Fast) + Best Cascade | 65.34±0.74 | 49.51 | 4.37 | 0.83 | 3300 | 21.3 | 91% calls / 93% lat |
| T3c: Pool-12 (Val-Guided) + Best Cascade | 63.38±0.25 | 48.04 | 2.56 | 0.58 | 1836 | 27.3 | 95% calls / 95% lat |
| T3d: Pool-8 (Val-Guided) + Best Cascade | 62.81±0.47 | 48.04 | 4.43 | 1.03 | 3166 | 27.3 | 91% calls / 91% lat |
| T3e: Pool-6 (3×2 Minimal) + Best Cascade | 65.89±0.69 | 51.47 | 2.82 | 0.54 | 2062 | 21.3 | 94% calls / 96% lat |

### NEWSQA Cost-Aware Sweep (`lambda_cost × cost_beta`)

| Experiment | Best Adaptive F1 (%) | Avg #Ag | Lat (s/q) | Best Cascade F1 (%) | Cascade Avg #Ag | Cascade Lat (s/q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `R3_cost_lam0p04_beta0p0` | 63.57 | 7.84 | 2.32 | 63.41 | 3.85 | 1.05 |
| `R3_cost_lam0p04_beta0p5` | 63.51 | 9.80 | 2.64 | 63.41 | 3.85 | 1.05 |
| `R3_cost_lam0p04_beta1p0` | 63.02 | 9.68 | 2.24 | 63.41 | 3.85 | 1.05 |
| `R3_cost_lam0p04_beta1p5` | 63.52 | 7.66 | 1.48 | 63.41 | 3.85 | 1.05 |
| `R3_cost_lam0p08_beta0p0` | 63.40 | 11.23 | 3.44 | 62.99 | 3.29 | 0.60 |
| `R3_cost_lam0p08_beta0p5` | 62.91 | 11.15 | 2.97 | 62.99 | 3.29 | 0.60 |
| `R3_cost_lam0p08_beta1p0` | 62.85 | 11.14 | 2.58 | 62.99 | 3.29 | 0.60 |
| `R3_cost_lam0p08_beta1p5` | 62.09 | 5.74 | 0.97 | 62.99 | 3.29 | 0.60 |
| `R3_cost_lam0p0_beta0p0` | 64.07 | 11.42 | 3.96 | 63.53 | 3.35 | 0.61 |
| `R3_cost_lam0p0_beta0p5` | 63.53 | 11.37 | 3.38 | 63.53 | 3.35 | 0.61 |
| `R3_cost_lam0p0_beta1p0` | 63.04 | 11.32 | 2.93 | 63.53 | 3.35 | 0.61 |
| `R3_cost_lam0p0_beta1p5` | 62.71 | 6.03 | 1.17 | 63.53 | 3.35 | 0.61 |
| `R3_cost_lam0p15_beta0p0` | 63.16 | 7.36 | 1.86 | 63.32 | 3.24 | 0.69 |
| `R3_cost_lam0p15_beta0p5` | 62.99 | 10.98 | 2.69 | 63.32 | 3.24 | 0.69 |
| `R3_cost_lam0p15_beta1p0` | 62.50 | 9.11 | 1.83 | 63.32 | 3.24 | 0.69 |
| `R3_cost_lam0p15_beta1p5` | 62.08 | 7.18 | 1.22 | 63.32 | 3.24 | 0.69 |
| `R3_cost_lam0p3_beta0p0` | 63.28 | 6.80 | 1.39 | 63.90 | 3.22 | 0.60 |
| `R3_cost_lam0p3_beta0p5` | 62.76 | 5.14 | 0.88 | 63.90 | 3.22 | 0.60 |
| `R3_cost_lam0p3_beta1p0` | 62.98 | 5.13 | 0.86 | 63.90 | 3.22 | 0.60 |
| `R3_cost_lam0p3_beta1p5` | 62.53 | 5.11 | 0.82 | 63.90 | 3.22 | 0.60 |
