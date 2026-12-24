# Resource-Efficient AgentRouter v2 — Non-Inferiority & Real GPU Report

> Strictly zero-leakage protocol: single compressed configuration selected and frozen on **validation**, evaluated once on **untouched passage-disjoint test**, with **paired cluster bootstrap 95% CI** and **real same-GPU wall-clock/VRAM measurements**.

## HOTPOTQA (`n_test=1000`, `clusters=1000`, `seeds=[42, 43, 44]`)

- **Pre-registered verdict (margin Δ = 2.0 F1):** **`FAIL_REPORT_TRADEOFF`**
- **Honest summary claim:** On HOTPOTQA (n=1000), the frozen compressed system uses 94.3% fewer LLM calls and 9.47x measured wall-clock speedup, but does NOT establish non-inferiority at margin Δ=2.0 F1 points (ΔF1 = -1.90, 95% CI [-3.59, -0.16], p_NI = 0.4457); we report this as a cost–accuracy trade-off.
- **Frozen validation-selected config:** pool=`P8_4x2` (8 agents), params=`{'k_init': 2, 'k_max': 6, 'agree_thresh': 0.8, 'cost_beta': 0.5, 'diversity_alpha': 0.45, 'agg': 'mbr_f1'}`, rule=`min_val_sec_subject_to_val_f1>=baseline-1.0`, `val_F1=66.31%`

| Method | Test F1 (%) | EM (%) | ΔF1 vs Base-48 [95% CI] | Calls/q | Lat. s/q | Lat. Source | Tokens/q | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Fixed (KG-LLM-24, K=24) | 62.16±0.30 | 46.83 | --- | 48.00 | 27.19 | real-GPU | 39031 | Baseline |
| Baseline Original (buggy edge order) | 62.23±0.10 | 46.87 | --- | 48.00 | 18.81 | batch-meas. | 111530 | Baseline |
| KG-ZeroLLM (K=24) | 61.04±0.57 | 45.70 | -1.12 [-2.48, +0.26] | 24.00 | 12.51 | batch-meas. | 34401 | FAIL |
| Frozen Adaptive Top-p (24 pool) | 60.61±0.18 | 44.83 | -1.55 [-3.07, -0.01] | 11.17 | 6.16 | batch-meas. | 15971 | FAIL |
| Frozen Entropy-Gated (24 pool) | 60.25±0.36 | 44.33 | -1.91 [-3.47, -0.35] | 7.54 | 4.34 | batch-meas. | 10780 | FAIL |
| Frozen Cascade (P8_4x2) | 60.26±0.28 | 44.50 | -1.90 [-3.59, -0.16] | 2.75 | 2.87 | real-GPU | 3888 | FAIL |

*Reference heuristics (test):* Majority Vote (24) = **61.37%** | Val-selected best single agent (`BACKBONE::llama3p2_3b::AGENT::raw`) = **59.21%** | Oracle (24) = **79.50%**.

### HOTPOTQA Real Same-GPU Benchmark (`n=100` full-prompt online queries on `cuda:0`)

- **Baseline-48:** mean `27.19s/q` | median `26.43s` | p95 `33.68s` | read_tok `39031` | new_tok `478`
- **Frozen Compressed:** mean `2.87s/q` | median `2.39s` | p95 `5.55s` | read_tok `3888` | new_tok `13`
- **Measured speedup:** **`9.47x`** | **Read-token reduction:** **`90.0%`**
- **Real co-resident FP16 VRAM:** baseline 4 BBs = `23.836 GiB` allocated (`24.223 GiB` reserved) | frozen pool (4 BBs) = `23.836 GiB` allocated (`24.223 GiB` reserved)

### HOTPOTQA Appendix: All Pools Under Same Fixed Rule (`k_init=2, k_max=6, agree=0.85, β=0, exact`)

| Pool | F1 (%) | EM (%) | Calls/q | Batch-meas. Lat. (s/q) | Exit Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `P24_full` | 60.35±0.07 | 44.47 | 2.86 | 2.00 | 79.6% |
| `P18_drop_slowest` | 59.44±0.64 | 43.97 | 2.77 | 1.76 | 81.8% |
| `P16_4x4` | 59.85±1.00 | 44.27 | 2.76 | 1.89 | 82.0% |
| `P12_fast3x4` | 60.40±0.66 | 44.83 | 2.80 | 1.77 | 81.1% |
| `P8_4x2` | 60.42±0.11 | 44.90 | 2.84 | 1.98 | 79.7% |
| `P6_fast3x2` | 59.86±0.49 | 44.40 | 2.75 | 1.75 | 81.8% |

### HOTPOTQA Case Studies (Untouched Test, Seed 0)

- **Easy Early-Exit (`k=2`, `agree=1.0`, `F1=1.00`):** Daddy was an American Pit Bull who was integral to the work of what Mexican-American dog behaviorist with over 25 years of canine experience? → **`Cesar Millan`** (gold: `Cesar Millan`)
- **Hard Escalation (`k=6`, `agree=0.3993`, `F1=1.00`):** The Indian actor and philanthropist, who starred in "Mera Damad," entered the film industry in what year? → **`1977`** (gold: `1977`)

