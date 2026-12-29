# LM01 Large-4 B-Lite — Final Single-Shot Test Report (6,699 Questions)

## Headline Comparison Table (Axis 1 — 6,699 Test Questions, 0 KG-LLM)

| Dataset | n | Best Single (1c) | Majority Vote (9c) | AgentRouter 0-LLM `formula_fixed` (9c) | MBR 0-train (9c) | **Listwise Scorer (9c)** | Listwise vs `formula_fixed` (95% CI) | **Frozen Online Stop** (`p=0.005`) | Qwen3.5-9B (1c) | **Listwise `+ 9B`** |
| :-- | --: | --: | --: | --: | --: | --: | :-- | :-- | --: | --: |
| hotpotqa | 2400 | 74.46 | 70.45 | 75.25 | 71.19 | **75.41** | +0.17 [-0.42; +0.78] | **74.92** (1.074c, 1.5981s) | 73.67 | **76.86** |
| newsqa | 1500 | 59.48 | 61.84 | 61.41 | 62.4 | **63.28** | +1.87 [+0.54; +3.23] | **61.43** (1.611c, 0.8295s) | 63.31 | **65.31** |
| vimqa | 1650 | 75.03 | 69.53 | 75.9 | 70.4 | **78.65** | +2.75 [+1.76; +3.71] | **76.67** (2.293c, 2.4381s) | 78.58 | **81.2** |
| └─ *vimqa (Non-Y/N)* | 1141 | 68.19 | 67.33 | 69.71 | 68.6 | **72.28** | +2.57 [+1.42; +3.77] | **70.62** (2.293c, 2.4381s) | 74.72 | **76.32** |
| viquad | 1149 | 71.79 | 72.11 | 72.79 | 73.96 | **77.78** | +4.99 [+3.79; +6.23] | **75.66** (2.108c, 1.5568s) | 80.47 | **81.13** |

---

# Large-4 Step 4B — Single-Shot Test Evaluation Report (Kaggle CPU)

- Config: `large4-freeze-v1` | Split evaluated: `test` | Total test questions: `6699`

## 1. Axis 1 — Full B-Lite Pool (`3x3` = 9 calls, 0 KG-LLM) & Aggregators

| Dataset | n | Best Single (val-sel) | Majority Vote | MBR F1 (0-train) | Listwise Scorer | EM | Listwise vs Best (95% CI) | Listwise vs MBR (95% CI) | Oracle |
| :-- | --: | --: | --: | --: | --: | --: | :-- | :-- | --: |
| hotpotqa | 2400 | 74.46 | 70.45 | 71.19 | **75.41** | 59.75 | +0.95 [+0.27; +1.60] | +4.23 [+3.21; +5.28] | 82.6 |
| newsqa | 1500 | 59.48 | 61.84 | 62.4 | **63.28** | 42.76 | +3.80 [+2.47; +5.14] | +0.88 [-0.41; +2.19] | 74.97 |
| vimqa | 1650 | 75.03 | 69.53 | 70.4 | **78.65** | 60.48 | +3.62 [+2.59; +4.67] | +8.24 [+6.76; +9.74] | 87.22 |
| └─ *vimqa (Non-Y/N)* | 1141 | 68.19 | 67.33 | 68.6 | **72.28** | 46.01 | +4.09 [+2.80; +5.44] | +3.68 [+2.31; +5.07] | 83.09 |
| viquad | 1149 | 71.79 | 72.11 | 73.96 | **77.78** | 45.2 | +5.99 [+4.66; +7.38] | +3.82 [+2.79; +4.87] | 86.08 |

## 2. Axis 1 — Frozen Online Early Stopping (`Learned Stop p=0.005`, Real L4 `s/q`)

| Dataset | Frozen Order | F1 | EM | Calls/q | Real s/q | Δ vs k=3 (95% CI) | 0-train Cascade (τ=0.85) |
| :-- | :-- | --: | --: | --: | --: | :-- | :-- |
| hotpotqa | `strong_first_3x1` | **74.92** | 58.89 | 1.074 | 1.5981s | -0.19 [-0.53; +0.16] | 71.38 (2.313c, 2.0481s) |
| newsqa | `fast_first_3raw` | **61.43** | 41.51 | 1.611 | 0.8295s | -1.92 [-2.91; -0.94] | 61.08 (2.38c, 1.4199s) |
| vimqa | `fast_first_3x1` | **76.67** | 58.75 | 2.293 | 2.4381s | -0.71 [-1.39; -0.01] | 69.41 (2.441c, 2.2446s) |
| └─ *vimqa (Non-Y/N)* | `fast_first_3x1` | **70.62** | 44.7 | 2.293 | 2.4381s | -0.96 [-1.90; -0.07] | 66.9 |
| viquad | `fast_first_3raw` | **75.66** | 43.02 | 2.108 | 1.5568s | -0.53 [-1.05; -0.00] | 73.5 (2.446c, 2.2593s) |

## 3. Axis 1 Extension — Plug-and-Play `+ Qwen3.5-9B` (0 Extra GPU)

| Dataset | Qwen3.5-9B (1c) | `9B+20B+7B` Listwise | `9B+3x1` Listwise | Best Combo vs 9B (95% CI) | ViMQA Non-Y/N |
| :-- | --: | --: | --: | :-- | :-- |
| hotpotqa (reason) | 73.67 | 76.86 | 76.6 | +3.19 [+2.25; +4.16] | - |
| newsqa (reason) | 63.31 | 64.96 | 65.31 | +2.00 [+0.67; +3.30] | - |
| vimqa (raw) | 78.58 | 81.2 | 81.17 | +2.62 [+1.65; +3.63] | 9B=74.72 -> 76.32 (+1.60 [+0.80; +2.42]) |
| viquad (raw) | 80.47 | 80.15 | 81.13 | +0.66 [-0.21; +1.54] | - |

## 4. Axis 2 — Passed Branches on Test (`H1a`, `H2a Mixed-VI`, `H3 Continual`)

### H1a — Paragraph-Entity PPR Context Isolation

- **hotpotqa @4k** (multi-para=2400): `tfidf` 84.0% | `tfidf+inq` 84.0% | `ppr_no_inq` 89.58% | **`full_ppr` 90.33%** (`full - inq`: +6.33 [+5.12; +7.58])
- **vimqa @4k** (multi-para=1650): `tfidf` 93.64% | `tfidf+inq` 94.06% | `ppr_no_inq` 95.7% | **`full_ppr` 96.61%** (`full - inq`: +2.55 [+1.70; +3.45])

### H2a — Mixed-VI First-Agent Routing (n=2799, AUC fmt=1.0, topo=0.872)

| Method | F1 | EM | vs Best Static (95% CI) | ViMQA (Non-Y/N) | ViQuAD | 20B% | 7B% |
| :-- | --: | --: | :-- | :-- | --: | --: | --: |
| static_20b | 72.03 | 46.59 | +0.00 [+0.00; +0.00] | 75.32 (68.51) | 67.31 | 100.0% | 0.0% |
| static_7b | 67.69 | 45.12 | -4.34 [-5.91; -2.86] | 64.83 (64.48) | 71.79 | 0.0% | 100.0% |
| diagnostic_format_only | 73.87 | 50.45 | +1.84 [+1.08; +2.58] | 75.32 (68.51) | 71.79 | 59.1% | 40.9% |
| text_only | 73.21 | 49.23 | +1.17 [+0.24; +2.08] | 74.54 (67.4) | 71.28 | 47.2% | 41.1% |
| graph_topology_norm | 71.97 | 46.91 | -0.06 [-0.48; +0.38] | 74.6 (68.0) | 68.19 | 91.0% | 6.6% |
| text_plus_graph | 73.3 | 49.09 | +1.27 [+0.46; +2.08] | 74.55 (67.4) | 71.51 | 55.7% | 37.8% |
- `Graph - Text`: -1.24 [-2.13; -0.32] | `Combo - Text`: +0.09 [-0.50; +0.69]

### H3 — Continual Learning (`Label-Free`, 5 seeds, incl. Graph-vs-Cue Ablation)

#### C1_VI_DomainFlip_ViMQA_to_ViQuAD

| ε | Static (FB) | Global (0-KG) | LinUCB | Graph-Only | Cue-Only | Full KG-Abs | Full - Global | Full - Static | Full - Cue |
| --: | --: | --: | --: | --: | --: | --: | :-- | :-- | :-- |
| 0.1 | 71.96 | 72.19 | 67.97 | 71.73 | 72.31 | **72.41** | +0.22 [-0.09; +0.53] | +0.45 [+0.06; +0.84] | +0.10 [-0.20; +0.42] |
| 0.15 | 71.96 | 71.61 | 67.74 | 72.06 | 72.34 | **71.74** | +0.13 [-0.18; +0.45] | -0.22 [-0.66; +0.21] | -0.60 [-0.94; -0.25] |

#### C2_ColdStart_Inject_20B_and_9B

| ε | Static (FB) | Global (0-KG) | LinUCB | Graph-Only | Cue-Only | Full KG-Abs | Full - Global | Full - Static | Full - Cue |
| --: | --: | --: | --: | --: | --: | --: | :-- | :-- | :-- |
| 0.1 | 65.64 | 70.53 | 67.84 | 70.13 | 70.41 | **69.82** | -0.71 [-1.09; -0.35] | +4.18 [+3.68; +4.68] | -0.60 [-0.98; -0.22] |
| 0.15 | 65.64 | 69.55 | 67.68 | 68.72 | 69.35 | **68.63** | -0.92 [-1.30; -0.54] | +2.99 [+2.55; +3.41] | -0.73 [-1.14; -0.31] |

#### C3b_SilentDegradation

| ε | Static (FB) | Global (0-KG) | LinUCB | Graph-Only | Cue-Only | Full KG-Abs | Full - Global | Full - Static | Full - Cue |
| --: | --: | --: | --: | --: | --: | --: | :-- | :-- | :-- |
| 0.1 | 38.13 | 66.63 | 55.31 | 67.48 | 68.18 | **68.01** | +1.38 [+1.00; +1.74] | +29.88 [+29.21; +30.51] | -0.17 [-0.54; +0.17] |
| 0.15 | 38.13 | 65.67 | 55.84 | 66.51 | 67.84 | **67.17** | +1.50 [+1.12; +1.88] | +29.04 [+28.36; +29.69] | -0.68 [-1.07; -0.28] |

#### C1_EN_DomainFlip_Hotpot_to_NewsQA

| ε | Static (FB) | Global (0-KG) | LinUCB | Graph-Only | Cue-Only | Full KG-Abs | Full - Global | Full - Static | Full - Cue |
| --: | --: | --: | --: | --: | --: | --: | :-- | :-- | :-- |
| 0.1 | 68.69 | 65.98 | 65.09 | 67.05 | 67.63 | **66.91** | +0.93 [+0.56; +1.28] | -1.78 [-2.08; -1.47] | -0.72 [-1.04; -0.40] |
| 0.15 | 68.69 | 66.29 | 65.4 | 66.63 | 67.12 | **67.05** | +0.76 [+0.41; +1.12] | -1.63 [-1.94; -1.33] | -0.07 [-0.39; +0.25] |

#### C3a_HardDropout_WithFallback

| ε | Static (FB) | Global (0-KG) | LinUCB | Graph-Only | Cue-Only | Full KG-Abs | Full - Global | Full - Static | Full - Cue |
| --: | --: | --: | --: | --: | --: | --: | :-- | :-- | :-- |
| 0.1 | 70.16 | 67.17 | 65.09 | 67.65 | 68.37 | **67.82** | +0.65 [+0.32; +0.98] | -2.34 [-2.69; -2.00] | -0.55 [-0.91; -0.19] |
| 0.15 | 70.16 | 65.84 | 65.36 | 67.31 | 67.68 | **67.65** | +1.82 [+1.45; +2.17] | -2.51 [-2.88; -2.17] | -0.02 [-0.38; +0.35] |

