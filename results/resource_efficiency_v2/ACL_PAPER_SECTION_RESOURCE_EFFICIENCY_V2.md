# Resource-Efficient AgentRouter (v2) — Paper Section Draft & Feedback Response

> **Branch:** `bach/resource-efficiency-v2` (branched from `origin/main` = `83c9544`, strictly additive — zero edits to existing `origin/main` files).
> **Engine & Baseline:** Exact `origin/main` `batch_engine.py`, fixed reading (`graph` 3,500 chars for HotpotQA; `full` for NewsQA), and `original_fixed` (24 LLM KG-link calls + 24 QA calls = **48 LLM calls/question**).
> **Protocol:** Strictly passage-disjoint `500 train / 200 val / 1,000 test` splits (`test_topup = 0`, `disjoint_verified = true`), single compressed configuration selected and **frozen on validation only**, evaluated once on **untouched test** with **10,000-draw paired cluster bootstrap 95% CI** (pre-registered non-inferiority margin $\Delta = 2.0$ F1 points), plus **real single-GPU (`cuda:0`) online timing, token accounting, and co-resident 2×T4 FP16 VRAM measurements** on `n = 100` full-length test prompts.

---

## 1. Executive Summary (Strictly Honest Headline Claims)

- **NewsQA (`n_test = 1,000`, `401` passage clusters, 3 seeds):** The validation-frozen compressed pipeline (`P6_fast3x2`, 6 agents: `qwen2p5_3b`, `llama3p2_3b`, `gemma2_2b` × `{raw, cot}`, dropping the slowest model `phi3p5_mini`) **passes pre-registered non-inferiority** against Baseline-48 at margin $\Delta = 2.0$ F1 points:
  - **F1:** `57.84 ± 0.07%` vs `57.65 ± 0.32%` ($\Delta\text{F1} = +0.20$, 95% cluster CI $[-1.22, +1.61]$, $p_{\text{NI}} = 0.0009$, **`PASS_NON_INFERIOR`**).
  - **Calls/q:** `2.56` vs `48.00` (**−94.7%** LLM calls; early-exit rate `86.9%`).
  - **Real same-GPU online latency (`n = 100`):** `1.93 s/q` vs `22.60 s/q` (**11.69× speedup**; median `1.59` vs `21.12 s`; p95 `4.68` vs `39.23 s`).
  - **Real tokens/q (vs prefix-cached Baseline-48):** `3,326` vs `36,977` read tokens (**−91.0%**); `13.8` vs `638.8` generated tokens (**−97.8%**).
  - **Real co-resident 2×T4 FP16 VRAM:** `16.718 GiB` allocated (`17.105 GiB` reserved) vs `23.836 GiB` (`24.223 GiB` reserved) — **−29.9% allocated VRAM** (`nvidia-smi`: `17,756 MiB` vs `25,044 MiB`, **−29.1%**).

- **HotpotQA (`n_test = 1,000`, `1,000` passage clusters, 3 seeds):** The validation-frozen compressed pipeline (`P8_4x2`, 8 agents: all 4 backbones × `{raw, cot}`) **does NOT establish non-inferiority** against Baseline-48 at margin $\Delta = 2.0$ F1 points and is **reported honestly as a cost–accuracy trade-off**:
  - **F1:** `60.26 ± 0.28%` vs `62.16 ± 0.30%` ($\Delta\text{F1} = -1.90$, 95% cluster CI $[-3.59, -0.16]$, $p_{\text{NI}} = 0.4457$, **`FAIL_REPORT_TRADEOFF`**).
  - **Two-stage error decomposition:** Removing the 24 LLM KG-link calls (`KG-ZeroLLM-24` vs Baseline-48) accounts for **`-1.12 F1`** (95% CI $[-2.48, +0.26]$, $p_{\text{NI}} = 0.1066$, `FAIL`). Compressing further from `KG-ZeroLLM-24` to `Frozen Cascade (P8_4x2, 2.75 calls/q)` loses only **`-0.78 F1`** (95% CI $[-1.91, +0.37]$, $p_{\text{NI}} = 0.0163$, **`PASS_NON_INFERIOR`** vs `KG-ZeroLLM-24`).
  - **Calls/q:** `2.75` vs `48.00` (**−94.3%** LLM calls; early-exit rate `81.8%`).
  - **Real same-GPU online latency (`n = 100`):** `2.87 s/q` vs `27.19 s/q` (**9.47× speedup**; median `2.39` vs `26.43 s`; p95 `5.55` vs `33.68 s`).
  - **Real tokens/q (vs prefix-cached Baseline-48):** `3,889` vs `39,031` read tokens (**−90.0%**); `12.9` vs `478.2` generated tokens (**−97.3%**).
  - **Real co-resident 2×T4 FP16 VRAM:** `23.836 GiB` vs `23.836 GiB` (**0.0% saving**, because validation-selected `P8_4x2` retains all 4 backbones; dropping `phi3p5_mini` reduces VRAM to `16.718 GiB` as shown on NewsQA).

*(We explicitly do NOT claim "surpasses baseline", "monotonically decreases", or "same quality on both datasets".)*

---

## 2. Point-by-Point Response to `FEEDBACK_resource_efficiency.md`

| Feedback Item | How v2 Addresses It | Status |
| :--- | :--- | :---: |
| **Req 1:** Pre-agree on NI margin | Pre-registered margin $\Delta = 2.0$ F1 points passed via `--margin 2.0` before running test. | ✅ Fixed |
| **Req 2:** Select & freeze ONE config on val | `select_and_freeze_on_val()` enforces strict `split == "validation"` + raises error if any `test_*` key is present; single rule `min_val_sec subject to val_F1 >= baseline_val_F1 - 1.0`. | ✅ Fixed |
| **Req 3:** Much larger test set (900–1,800) | Passage-disjoint `500 train / 200 val / 1,000 test` on both HotpotQA (`1,000` clusters) and NewsQA (`401` clusters), `test_topup = 0`. | ✅ Fixed |
| **Req 4:** Paired bootstrap 95% CI | `10,000`-draw passage-clustered paired bootstrap; claim passes iff entire 95% CI lies above `-2.0`. NewsQA PASS; HotpotQA reported honestly as FAIL/trade-off. | ✅ Fixed |
| **Req 5:** Real same-GPU latency & VRAM | Stage 6 measures `n = 100` full-length online test queries on `cuda:0` (`mean/median/p95`), real `prompt/read/new` tokens, sequential peak VRAM, and actual co-resident 2×T4 FP16 VRAM (`PyTorch` + `nvidia-smi`). | ✅ Fixed |
| **Must fix #1:** Test-set leakage in `_best_point` | Removed completely. All 352 cascade configs evaluated strictly on val (`200` q); test evaluated once on frozen winner. | ✅ Fixed |
| **Must fix #2:** Unsupported "surpasses" claim | Removed. Wording strictly follows CI verdicts (`is non-inferior` on NewsQA; `does NOT establish non-inferiority` trade-off on HotpotQA). | ✅ Fixed |
| **Must fix #3:** Estimated latency/tokens/VRAM | Replaced with measured `batch_engine.py` timings (`llm_timing.jsonl`, `extract.done`, `build.done`) and Stage 6 `real-GPU` measurements (`27.19→2.87 s/q`, `22.60→1.93 s/q`, `23.836→16.718 GiB`). Latency source is explicitly labeled per row (`real-GPU` vs `batch-meas.`). | ✅ Fixed |
| **Must fix #4:** Wrong "monotonically" $\beta$ claim | Dropped completely. | ✅ Fixed |
| **Must fix #5:** Wrong Oracle-pool claim | Removed VG-pool Oracle flatness claim; Table 3 reports real F1/EM/calls/latency across all 6 pools under the exact same fixed rule. | ✅ Fixed |
| **Smaller points:** Dominates / λ / 8B–70B / pairs | No "consistently dominates" wording; no unproven $\lambda$ or 8B–70B savings claims; NewsQA & HotpotQA tables report both F1 and EM for every strategy (`Top-p`, `Entropy-Gated`, `Cascade`, `KG-ZeroLLM`, `Base-48`). | ✅ Fixed |

---

## 3. Ready-to-Include Paper Section

### Inference-Time Resource Efficiency Under a Zero-Leakage Protocol

Our efficiency interventions operate purely at **graph construction and inference time**, leaving LLM weights untouched: (1) **Zero-LLM graph construction** replaces the 24 LLM entity-linking calls (`KG-LLM-24`) with cached spaCy NER/dependency parsing and `multilingual-e5-base` embeddings (`0.59 s/q` on HotpotQA; `0.17 s/q` on NewsQA); (2) **cost-aware pool pruning** ranks backbones by *measured* `batch_engine.py` latency (where `phi3p5_mini` is the slowest and heaviest model: `0.73 s/call` HotpotQA / `0.44 s/call` NewsQA, `12.69 GiB` sequential peak VRAM); and (3) **early-exit cascade routing** queries $k_{\text{init}}$ diverse fast agents first, stopping early when weighted answer agreement reaches $\tau$ and escalating up to $k_{\max}$ agents otherwise.

#### Experimental Setup
We evaluate on strictly passage-disjoint splits of **HotpotQA** (`500 / 200 / 1,000`, `1,000` test passages, fixed `graph` view at 3,500 chars) and **NewsQA** (`500 / 200 / 1,000`, `401` test passage clusters, fixed `full` view). All 4 backbones (`Qwen2.5-3B-Instruct`, `Llama-3.2-3B-Instruct`, `Phi-3.5-mini-instruct`, `Gemma-2-2B-it`) run inside the same `origin/main` PyTorch `batch_engine.py` engine with identical prompts and 6 settings (`raw`, `cot`, `sc`, `mad`, `react_reflect`, `summary`), yielding a 48-call `original_fixed` baseline (`24` KG-link calls + `24` QA calls). For each dataset, we evaluate 352 candidate `(pool, k_init, k_max, τ, β_cost, agg)` configurations strictly on the 200-question validation split (3 router seeds: `42, 43, 44`), freeze the fastest configuration whose validation F1 is within 1.0 point of Baseline-48 (`P8_4x2` with `k_init=2, k_max=6, τ=0.80, β=0.5, mbr_f1` on HotpotQA, `val_F1 = 66.31%` vs `66.52%`; `P6_fast3x2` with `k_init=2, k_max=6, τ=0.80, β=0.0, mbr_f1` on NewsQA, `val_F1 = 59.68%` vs `59.07%`), and test once using a 10,000-draw passage-clustered paired bootstrap against margin $\Delta = 2.0$ F1.

#### Table 1: Main Untouched Test Results (`n = 1,000`, 3 Seeds, Margin $\Delta = 2.0$ F1)

| Dataset | Method | Test F1 (%) | EM (%) | $\Delta$F1 vs Base-48 [95% CI] | $p_{\text{NI}}$ | Calls/q | Lat. (s/q) | Source | Read Tok/q | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HotpotQA** | Baseline Fixed (`KG-LLM-24`, $K=24$) | `62.16 ± 0.30` | `46.83` | — | — | `48.00` | `27.19` | `real-GPU` | `39,031` | Baseline |
| *(1,000 clusters)* | Baseline Original (buggy edge order) | `62.23 ± 0.10` | `46.87` | — | — | `48.00` | `18.81` | `batch-meas.` | `111,530`* | Baseline |
| | `KG-ZeroLLM` ($K=24$) | `61.04 ± 0.57` | `45.70` | `-1.12 [-2.48, +0.26]` | `0.1066` | `24.00` | `12.51` | `batch-meas.` | `34,401`* | `FAIL` |
| | Frozen Adaptive Top-$p$ ($p=0.7$) | `60.61 ± 0.18` | `44.83` | `-1.55 [-3.07, -0.01]` | `0.2809` | `11.17` | `6.16` | `batch-meas.` | `15,971`* | `FAIL` |
| | Frozen Entropy-Gated ($k_{\max}=8$) | `60.25 ± 0.36` | `44.33` | `-1.91 [-3.47, -0.35]` | `0.4539` | `7.54` | `4.34` | `batch-meas.` | `10,780`* | `FAIL` |
| | **Frozen Cascade (`P8_4x2`)** | **`60.26 ± 0.28`** | `44.50` | **`-1.90 [-3.59, -0.16]`** | `0.4457` | **`2.75`** | **`2.87`** | **`real-GPU`** | **`3,889`** | **`FAIL` (trade-off)** |
| **NewsQA** | Baseline Fixed (`KG-LLM-24`, $K=24$) | `57.65 ± 0.32` | `37.43` | — | — | `48.00` | `22.60` | `real-GPU` | `36,977` | Baseline |
| *(401 clusters)* | Baseline Original (buggy edge order) | `57.52 ± 0.20` | `37.33` | — | — | `48.00` | `11.31` | `batch-meas.` | `80,447`* | Baseline |
| | `KG-ZeroLLM` ($K=24$) | `56.63 ± 0.35` | `36.87` | `-1.01 [-2.32, +0.27]` | `0.0664` | `24.00` | `6.39` | `batch-meas.` | `31,833`* | `FAIL` |
| | Frozen Adaptive Top-$p$ ($p=0.2$) | `55.51 ± 1.04` | `34.87` | `-2.14 [-3.57, -0.73]` | `0.5782` | `3.01` | `0.89` | `batch-meas.` | `3,792`* | `FAIL` |
| | Frozen Entropy-Gated ($k_{\max}=4$) | `55.87 ± 0.92` | `35.57` | `-1.77 [-3.21, -0.35]` | `0.3754` | `3.98` | `1.13` | `batch-meas.` | `5,029`* | `FAIL` |
| | **Frozen Cascade (`P6_fast3x2`)** | **`57.84 ± 0.07`** | `37.07` | **`+0.20 [-1.22, +1.61]`** | **`0.0009`** | **`2.56`** | **`1.93`** | **`real-GPU`** | **`3,326`** | **`PASS`** |

*\*Rows marked `batch-meas.` report uncached prompt+completion tokens from offline batch logs; `real-GPU` rows report true online `read_tokens` (after `BatchEngine` prefix sharing across calls of the same question).*

*Test-set reference heuristics:*
- **HotpotQA:** Majority Vote (24) = `61.37%` F1 (`46.00%` EM) | Val-best single agent (`llama3p2_3b::raw`) = `59.21%` F1 (`42.90%` EM) | Oracle (24) = `79.50%` F1 (`64.60%` EM).
- **NewsQA:** Majority Vote (24) = `56.00%` F1 (`36.70%` EM) | Val-best single agent (`qwen2p5_3b::raw`) = `56.72%` F1 (`36.60%` EM) | Oracle (24) = `74.93%` F1 (`54.30%` EM).

*Secondary decomposition (`Frozen Cascade` vs `KG-ZeroLLM-24`):*
- **HotpotQA:** $\Delta\text{F1} = -0.78$ (`95% CI [-1.91, +0.37]`, $p_{\text{NI}} = 0.0163$, **`PASS_NON_INFERIOR`**) — showing that most of the `-1.90` drop relative to Baseline-48 stems from dropping the 24 LLM KG-link calls (`-1.12`), not from cascade early-exit (`-0.78`).
- **NewsQA:** $\Delta\text{F1} = +1.21$ (`95% CI [+0.03, +2.36]`, $p_{\text{two-sided}} = 0.0466$, **`PASS_NON_INFERIOR`**) — the pruned 6-agent cascade statistically outperforms the full 24-agent `KG-ZeroLLM` router.

#### Table 2: Real Same-GPU Online Timing, Tokens & VRAM (`n = 100` Full-Prompt Queries, 2× Tesla T4)

| Metric | HotpotQA Baseline-48 | HotpotQA Frozen (`P8_4x2`) | HotpotQA Change | NewsQA Baseline-48 | NewsQA Frozen (`P6_fast3x2`) | NewsQA Change |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Total Latency — Mean (s/q)** | `27.19` | `2.87` | **`9.47×` faster** | `22.60` | `1.93` | **`11.69×` faster** |
| Total Latency — Median (s/q) | `26.43` | `2.39` | `11.07×` faster | `21.12` | `1.59` | `13.26×` faster |
| Total Latency — p95 (s/q) | `33.68` | `5.55` | `6.07×` faster | `39.23` | `4.68` | `8.38×` faster |
| QA-only Mean (s/q) | `19.62` | `2.29` | `8.58×` faster | `16.79` | `1.76` | `9.53×` faster |
| Graph Overhead Mean (s/q) | `6.99 + 0.59` | `0.59` | `-92.3%` | `5.65 + 0.17` | `0.17` | `-97.1%` |
| **Avg Prompt Tokens / q** | `112,586` | `3,889` | `-96.5%` | `84,650` | `3,326` | `-96.1%` |
| **Avg Read Tokens / q (prefix-shared)** | `39,031` | `3,889` | **`-90.0%`** | `36,977` | `3,326` | **`-91.0%`** |
| **Avg Generated Tokens / q** | `478.2` | `12.9` | **`-97.3%`** | `638.8` | `13.8` | **`-97.8%`** |
| **Co-resident FP16 VRAM Alloc. (GiB)** | `23.836` (4 BBs) | `23.836` (4 BBs) | `0.0%` | `23.836` (4 BBs) | **`16.718` (3 BBs)** | **`-29.9%`** |
| Co-resident FP16 VRAM Reserved (GiB) | `24.223` | `24.223` | `0.0%` | `24.223` | `17.105` | `-29.4%` |
| `nvidia-smi` Total Used (MiB, 2×T4) | `25,044` (`13583+11461`) | `25,044` (`13583+11461`) | `0.0%` | `25,044` (`13583+11461`) | **`17,756` (`11477+6279`)** | **`-29.1%`** |

*Per-backbone sequential peak VRAM & latency under `batch_engine.py` (single T4, 15 GiB):*

| Backbone | HotpotQA Batch s/call | NewsQA Batch s/call | HotpotQA Peak Alloc / Resv (GiB) | NewsQA Peak Alloc / Resv (GiB) | Boot Time (s, HP / NQ) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `gemma2_2b` | `0.396` | `0.190` | `7.41 / 13.52` | `8.53 / 13.97` | `40.7 / 38.4` |
| `qwen2p5_3b` | `0.423` | `0.202` | `9.62 / 14.35` | `9.32 / 14.35` | `49.2 / 46.4` |
| `llama3p2_3b` | `0.435` | `0.206` | `8.21 / 10.52` | `9.03 / 12.71` | `47.4 / 43.1` |
| **`phi3p5_mini`** *(slowest & heaviest)* | **`0.734`** | **`0.439`** | **`12.69 / 14.39`** | **`12.69 / 14.40`** | **`60.4 / 56.9`** |

*(Note: `phi3p5_mini` is 1.7–2.3× slower per call and uses 3.1–5.3 GiB more peak allocated VRAM than the other 3 models under `batch_engine.py`, making it the primary pruning target.)*

#### Table 3: Appendix — All 6 Pools Under Same Fixed Rule (`k_init=2, k_max=6, agree=0.85, β=0, exact`)

| Pool | Size | HotpotQA F1 (%) | HP EM (%) | HP Calls | HP Exit | HP Batch s/q | NewsQA F1 (%) | NQ EM (%) | NQ Calls | NQ Exit | NQ Batch s/q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P24_full` | 24 | `60.35 ± 0.07` | `44.47` | `2.86` | `79.6%` | `2.00` | `56.12 ± 0.53` | `35.70` | `3.03` | `75.9%` | `0.90` |
| `P18_drop_slowest` | 18 | `59.44 ± 0.64` | `43.97` | `2.78` | `81.8%` | `1.76` | `56.13 ± 0.85` | `35.70` | `2.90` | `79.1%` | `0.75` |
| `P16_4x4` | 16 | `59.85 ± 1.00` | `44.27` | `2.76` | `82.0%` | `1.89` | `56.84 ± 0.72` | `36.40` | `2.87` | `79.6%` | `0.91` |
| `P12_fast3x4` | 12 | `60.40 ± 0.66` | `44.83` | `2.80` | `81.1%` | `1.77` | `55.85 ± 1.07` | `35.23` | `2.85` | `80.3%` | `0.74` |
| `P8_4x2` | 8 | `60.42 ± 0.11` | `44.90` | `2.84` | `79.7%` | `1.98` | `57.78 ± 0.58` | `37.43` | `2.80` | `81.0%` | `0.85` |
| `P6_fast3x2` | 6 | `59.86 ± 0.49` | `44.40` | `2.75` | `81.8%` | `1.75` | `57.62 ± 0.14` | `36.80` | `2.66` | `84.3%` | `0.71` |

#### Case Studies (Untouched Test, Seed 0)
- **HotpotQA Easy Early-Exit (`k=2`, `agree=1.0`, `F1=1.00`, `EM=1`):** *"Daddy was an American Pit Bull who was integral to the work of what Mexican-American dog behaviorist with over 25 years of canine experience?"* → `phi3p5_mini::raw` (`Cesar Millan`) & `llama3p2_3b::raw` (`Cesar Millan`) agreed immediately → **`Cesar Millan`** (gold: `Cesar Millan`).
- **HotpotQA Hard Escalation (`k=6`, `agree=0.3993`, `F1=1.00`, `EM=1`):** *"The Indian actor and philanthropist, who starred in 'Mera Damad,' entered the film industry in what year?"* → initial disagreement (`1985` / `1977` / `1973` / `1995`) triggered escalation to `cot` → **`1977`** (gold: `1977`).
- **NewsQA Easy Early-Exit (`k=2`, `agree=1.0`, `F1=1.00`, `EM=1`):** *"What age is Sharron Diane Crawford Smith?"* → `llama3p2_3b::raw` (`60`) & `gemma2_2b::raw` (`60`) → **`60`** (gold: `60,`).
- **NewsQA Hard Escalation (`k=6`, `agree=0.5145`, `F1=1.00`, `EM=1`):** *"What did the judge do when the 19-year-old spoke to the media?"* → initial disagreement (`more than doubled the sentence` / `revoked` / `increased sentence`) escalated to all 6 agents → **`more than doubled the sentence`** (gold: `more than doubled the sentence`).
