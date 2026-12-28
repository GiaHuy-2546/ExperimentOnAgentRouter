# Large-4 Axis 2 Report — E3 (H1 PPR & Bridge-Path) + E4 (H2 Mixed-EN/VI Routing)

## E3 — H1a: Upstream Paragraph-Entity Graph Isolation

### HOTPOTQA

- **budget_2000** (multi-para=700): `tfidf` 77.86% | `tfidf+inq` 77.71% | `ppr_no_inq` 82.71% | `full_ppr` 83.43% | `full_ppr - inq`: +5.71 [+3.00; +8.43]
- **budget_4000** (multi-para=700): `tfidf` 86.14% | `tfidf+inq` 86.57% | `ppr_no_inq` 91.14% | `full_ppr` 91.29% | `full_ppr - inq`: +4.71 [+2.71; +6.86]

### VIMQA

- **budget_2000** (multi-para=698): `tfidf` 85.96% | `tfidf+inq` 87.97% | `ppr_no_inq` 87.39% | `full_ppr` 90.97% | `full_ppr - inq`: +3.01 [+0.86; +5.16]
- **budget_4000** (multi-para=698): `tfidf` 93.27% | `tfidf+inq` 93.7% | `ppr_no_inq` 95.27% | `full_ppr` 96.28% | `full_ppr - inq`: +2.58 [+1.15; +4.01]

### NEWSQA

- **budget_2000** (multi-para=0): `tfidf` 91.37% | `tfidf+inq` 91.37% | `ppr_no_inq` 91.37% | `full_ppr` 91.37% | `full_ppr - inq`: +0.00 [+0.00; +0.00]
- **budget_4000** (multi-para=0): `tfidf` 98.24% | `tfidf+inq` 98.24% | `ppr_no_inq` 98.24% | `full_ppr` 98.24% | `full_ppr - inq`: +0.00 [+0.00; +0.00]

### VIQUAD

- **budget_2000** (multi-para=0): `tfidf` 100.0% | `tfidf+inq` 100.0% | `ppr_no_inq` 100.0% | `full_ppr` 100.0% | `full_ppr - inq`: +0.00 [+0.00; +0.00]
- **budget_4000** (multi-para=0): `tfidf` 100.0% | `tfidf+inq` 100.0% | `ppr_no_inq` 100.0% | `full_ppr` 100.0% | `full_ppr - inq`: +0.00 [+0.00; +0.00]

## E3 — H1b: 2-hop Bridge-Path in Answer Scorer

| Dataset | Scorer | Base All | +Bridge All | Δ All (95% CI) | Disagree n | Base Dis. | +Bridge Dis. | Δ Dis. (95% CI) |
| :-- | :-- | --: | --: | :-- | --: | --: | --: | :-- |
| hotpotqa | mse | 81.28 | 81.33 | +0.05 [-0.74; +0.86] | 182 | 62.79 | 63.7 | +0.91 [-1.43; +3.41] |
| hotpotqa | listwise | 81.22 | 81.51 | +0.29 [-0.38; +0.99] | 182 | 62.28 | 63.29 | +1.01 [-1.12; +3.19] |
| newsqa | mse | 66.46 | 65.92 | -0.53 [-1.23; +0.16] | 182 | 52.42 | 52.18 | -0.24 [-1.88; +1.36] |
| newsqa | listwise | 68.03 | 67.28 | -0.74 [-1.32; -0.30] | 182 | 55.27 | 53.57 | -1.70 [-3.31; -0.57] |
| vimqa | mse | 82.79 | 83.08 | +0.29 [-0.10; +0.74] | 258 | 71.34 | 72.19 | +0.85 [-0.20; +2.02] |
| vimqa | listwise | 83.95 | 83.93 | -0.02 [-0.44; +0.39] | 258 | 74.61 | 74.74 | +0.13 [-0.93; +1.15] |
| viquad | mse | 76.79 | 76.56 | -0.23 [-0.65; +0.17] | 358 | 68.95 | 68.69 | -0.26 [-0.98; +0.33] |
| viquad | listwise | 76.26 | 76.51 | +0.25 [-0.15; +0.67] | 358 | 68.93 | 69.51 | +0.57 [-0.19; +1.34] |

## E4 — H2a: Mixed-EN / Mixed-VI First-Agent Routing (No `n_paras` Shortcut)

### Mixed-EN (n=1210, best static=`static_20b`, oracle=`80.21`)
- Shortcut audit (Domain-ID AUC): `format_only` = **1.0**, `graph_topology_norm` = **0.886**
- `20B - 7B`: hotpotqa `+5.88`, newsqa `-0.79`

| Method | F1 | EM | vs Best Static (95% CI) | hotpotqa | newsqa | 20B% | 7B% |
| :-- | --: | --: | :-- | --: | --: | --: | --: |
| static_20b | 72.04 | 56.69 | +0.00 [+0.00; +0.00] | 78.44 | 63.26 | 100.0% | 0.0% |
| static_7b | 68.97 | 54.79 | -3.07 [-4.99; -1.14] | 72.56 | 64.05 | 0.0% | 100.0% |
| diagnostic_format_only | 72.03 | 57.69 | -0.01 [-1.03; +1.06] | 78.44 | 63.23 | 72.7% | 27.3% |
| text_only | 72.06 | 57.36 | +0.01 [-0.98; +1.04] | 78.08 | 63.78 | 74.0% | 19.3% |
| graph_topology_norm | 71.2 | 56.12 | -0.85 [-1.39; -0.33] | 77.59 | 62.42 | 91.2% | 5.4% |
| text_plus_graph | 72.04 | 57.6 | -0.00 [-0.87; +0.90] | 78.25 | 63.52 | 77.0% | 16.3% |
- `graph_topo - text_only`: -0.86 [-1.97; +0.22]; `text+graph - best_static`: -0.00 [-0.87; +0.90]

### Mixed-VI (n=1398, best static=`static_20b`, oracle=`85.51`)
- Shortcut audit (Domain-ID AUC): `format_only` = **1.0**, `graph_topology_norm` = **0.873**
- `20B - 7B`: vimqa `+11.05`, viquad `-4.51`

| Method | F1 | EM | vs Best Static (95% CI) | vimqa | viquad | 20B% | 7B% |
| :-- | --: | --: | :-- | --: | --: | --: | --: |
| static_20b | 73.13 | 49.07 | +0.00 [+0.00; +0.00] | 79.95 | 66.34 | 100.0% | 0.0% |
| static_7b | 69.87 | 48.5 | -3.26 [-5.30; -1.11] | 68.89 | 70.85 | 0.0% | 100.0% |
| diagnostic_format_only | 74.77 | 52.93 | +1.64 [+0.47; +2.80] | 79.95 | 69.61 | 49.7% | 37.1% |
| text_only | 75.68 | 52.93 | +2.54 [+1.43; +3.78] | 81.07 | 70.3 | 51.9% | 36.6% |
| graph_topology_norm | 73.71 | 50.0 | +0.58 [-0.21; +1.36] | 79.54 | 67.9 | 82.5% | 11.6% |
| text_plus_graph | 75.46 | 52.15 | +2.33 [+1.29; +3.43] | 81.4 | 69.54 | 56.1% | 35.5% |
- `graph_topo - text_only`: -1.97 [-3.11; -0.81]; `text+graph - best_static`: +2.33 [+1.29; +3.43]

## E4 — H2b: Partner Routing (Step 2)

| Stream | Stop 20B | Fixed Qwen7B | Fixed Llama8B | Partner Router | Calls | Router-Qwen (95% CI) |
| :-- | --: | --: | --: | --: | --: | :-- |
| Mixed-EN | 72.04 | 73.16 | 72.24 | 72.23 | 1.012 | -0.93 [-1.63; -0.30] |
| Mixed-VI | 73.13 | 71.76 | 68.78 | 73.59 | 1.031 | +1.84 [+0.39; +3.28] |
| hotpotqa | 78.44 | 79.05 | 78.81 | 78.36 | 1.006 | -0.69 [-1.51; +0.07] |
| newsqa | 63.26 | 65.08 | 63.23 | 63.84 | 1.029 | -1.24 [-2.38; -0.24] |
| vimqa | 79.95 | 73.04 | 67.7 | 79.89 | 1.006 | +6.85 [+4.55; +9.20] |
| viquad | 66.34 | 70.48 | 69.86 | 67.43 | 1.059 | -3.05 [-4.59; -1.60] |
