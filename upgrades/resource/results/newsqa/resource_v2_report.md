# Resource-Efficient AgentRouter v2 — Non-Inferiority & Real GPU Report

> Strictly zero-leakage protocol: single compressed configuration selected and frozen on **validation**, evaluated once on **untouched passage-disjoint test**, with **paired cluster bootstrap 95% CI** and **real same-GPU wall-clock/VRAM measurements**.

## NEWSQA (`n_test=1000`, `clusters=401`, `seeds=[42, 43, 44]`)

- **Pre-registered verdict (margin Δ = 2.0 F1):** **`PASS_NON_INFERIOR`**
- **Honest summary claim:** On NEWSQA (n=1000), the frozen compressed system achieves 94.7% fewer LLM calls and 11.69x measured wall-clock speedup and is non-inferior to the baseline at margin Δ=2.0 F1 points (ΔF1 = +0.20, 95% CI [-1.22, +1.61], p_NI = 0.0009).
- **Frozen validation-selected config:** pool=`P6_fast3x2` (6 agents), params=`{'k_init': 2, 'k_max': 6, 'agree_thresh': 0.8, 'cost_beta': 0.0, 'diversity_alpha': 0.45, 'agg': 'mbr_f1'}`, rule=`min_val_sec_subject_to_val_f1>=baseline-1.0`, `val_F1=59.68%`

| Method | Test F1 (%) | EM (%) | ΔF1 vs Base-48 [95% CI] | Calls/q | Lat. s/q | Lat. Source | Tokens/q | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Fixed (KG-LLM-24, K=24) | 57.65±0.32 | 37.43 | --- | 48.00 | 22.60 | real-GPU | 36977 | Baseline |
| Baseline Original (buggy edge order) | 57.52±0.20 | 37.33 | --- | 48.00 | 11.31 | batch-meas. | 80447 | Baseline |
| KG-ZeroLLM (K=24) | 56.63±0.35 | 36.87 | -1.01 [-2.32, +0.27] | 24.00 | 6.39 | batch-meas. | 31833 | FAIL |
| Frozen Adaptive Top-p (24 pool) | 55.51±1.04 | 34.87 | -2.14 [-3.57, -0.73] | 3.01 | 0.89 | batch-meas. | 3792 | FAIL |
| Frozen Entropy-Gated (24 pool) | 55.87±0.92 | 35.57 | -1.77 [-3.21, -0.35] | 3.98 | 1.13 | batch-meas. | 5029 | FAIL |
| Frozen Cascade (P6_fast3x2) | 57.84±0.07 | 37.07 | +0.20 [-1.22, +1.61] | 2.56 | 1.93 | real-GPU | 3326 | PASS |

*Reference heuristics (test):* Majority Vote (24) = **56.00%** | Val-selected best single agent (`BACKBONE::qwen2p5_3b::AGENT::raw`) = **56.72%** | Oracle (24) = **74.93%**.

### NEWSQA Real Same-GPU Benchmark (`n=100` full-prompt online queries on `cuda:0`)

- **Baseline-48:** mean `22.60s/q` | median `21.12s` | p95 `39.23s` | read_tok `36977` | new_tok `639`
- **Frozen Compressed:** mean `1.93s/q` | median `1.59s` | p95 `4.68s` | read_tok `3326` | new_tok `14`
- **Measured speedup:** **`11.69x`** | **Read-token reduction:** **`91.0%`**
- **Real co-resident FP16 VRAM:** baseline 4 BBs = `23.836 GiB` allocated (`24.223 GiB` reserved) | frozen pool (3 BBs) = `16.718 GiB` allocated (`17.105 GiB` reserved)

### NEWSQA Appendix: All Pools Under Same Fixed Rule (`k_init=2, k_max=6, agree=0.85, β=0, exact`)

| Pool | F1 (%) | EM (%) | Calls/q | Batch-meas. Lat. (s/q) | Exit Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `P24_full` | 56.12±0.53 | 35.70 | 3.03 | 0.90 | 75.9% |
| `P18_drop_slowest` | 56.13±0.85 | 35.70 | 2.90 | 0.75 | 79.1% |
| `P16_4x4` | 56.84±0.72 | 36.40 | 2.87 | 0.91 | 79.6% |
| `P12_fast3x4` | 55.85±1.07 | 35.23 | 2.85 | 0.74 | 80.3% |
| `P8_4x2` | 57.78±0.58 | 37.43 | 2.80 | 0.85 | 81.0% |
| `P6_fast3x2` | 57.62±0.14 | 36.80 | 2.66 | 0.71 | 84.3% |

### NEWSQA Case Studies (Untouched Test, Seed 0)

- **Easy Early-Exit (`k=2`, `agree=1.0`, `F1=1.00`):** What age is Sharron Diane Crawford Smith? → **`60`** (gold: `60,`)
- **Hard Escalation (`k=6`, `agree=0.5145`, `F1=1.00`):** What did the judge do when the 19-year-old spoke to the media? → **`more than doubled the sentence`** (gold: `more than doubled the sentence`)

