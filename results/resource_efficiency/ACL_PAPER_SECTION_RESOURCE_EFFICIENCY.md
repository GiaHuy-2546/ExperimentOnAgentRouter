# ACL Short Paper Draft — Task (1): Resource-Efficient AgentRouter

> Ready-to-integrate English draft grounded strictly in the FULL 3-seed Kaggle T4×2 run (`results_2.zip`, commit `586069e`).  
> Accompanying artifacts: `table_resource_acl_polished.tex`, `fig_pareto_resource.pdf`, `fig_pool_pruning.pdf`, `timings.json`, `r4_e2e_gpu_bench.json`, `resource_case_studies.md`.

---

## Section 4.X — Resource-Efficient Multi-Agent Routing

While *AgentRouter* (ACL 2026) improves multi-agent QA via heterogeneous graph routing, its deployment incurs two compounding overheads (Limitation #1 of the original paper): **(i) graph-construction cost**, requiring 24 LLM calls per incoming query to initialize `agent→entity` edges, and **(ii) inference cost**, querying a fixed large pool of agents regardless of question difficulty or backbone latency. Combined, answering a single query requires **48 LLM calls**. We address this through a four-tier resource compression framework that preserves the original 24-node heterogeneous graph interface:

1. **Tier 1 — Model-Level Adaptation (SLMs on Free GPUs):** We replace costly API/large-LLM backbones (8B–70B) with four open 2B–3.8B instruction-tuned models (`Qwen2.5-3B-Instruct`, `Llama-3.2-3B-Instruct`, `Phi-3.5-mini-instruct`, `Gemma-2-2B-it`) crossed with six reasoning strategies (`raw`, `cot`, `sc`, `mad`, `react_reflect`, `summary`), executable on Kaggle T4×2 (2×16 GB VRAM).
2. **Tier 2 — Graph-Level Compression (`KG-ZeroLLM`):** We eliminate all 24 LLM calls during graph initialization by replacing LLM-driven edge selection with semantic-structural scoring over precomputed `intfloat/multilingual-e5-base` embeddings and graph topology (question-hit indicators, 1-/2-hop distance, node degree, mention frequency, and MMR diversity for `mad`). This reduces graph-build calls from **24 → 0** per query while maintaining identical downstream `HeteroData` semantics.
3. **Tier 3 — Pool-Level Pruning (Hardware-Aware & Val-Guided):** Using real Session 1 latency profiles (where `Gemma-2-2B` alone accounts for **60.7%** of inference wall-clock time on NewsQA due to Triton fallback on T4), we mask inactive agents during training and inference (`logits` masked to $-\infty$ before softmax, targets renormalized) without rebuilding graphs. We evaluate both **Hardware-Aware Backbone Pruning** (`Pool-18` dropping `Gemma-2-2B`, `Pool-12` = 3 fast backbones × 4 roles, `Pool-6` = 3 fast backbones × `{raw, cot}`) and **Validation-Guided Cost-Utility Pruning** (`VG-Pool-12`, `VG-Pool-8`), which greedily selects agents maximizing:
   $$\text{utility}(a) = \frac{\Delta\,\text{OracleF1}_{\text{val}}(a) + 10^{-6}\overline{\text{F1}}_{\text{val}}(a)}{c_a^{\,\gamma}}, \quad \gamma = 0.5$$
   where $c_a$ is the 2D `(backbone × strategy)` latency cost per call.
4. **Tier 4 — Cost-Aware Training & Adaptive Early-Exit Inference:** During training, we add a 2D latency penalty $\mathcal{L}_{\text{cost}} = \lambda_{\text{cost}} \sum_{a \in \mathcal{A}} p_\theta(a \mid q)\, \tilde{c}_a$ where $\tilde{c}_a$ scales measured per-backbone latency by strategy token multipliers (`raw`: 1.00, `summary`: 1.05, `sc`: 1.15, `cot`: 1.20, `react_reflect`: 1.25, `mad`: 1.30). At inference, we compare `Fixed Top-K`, `Adaptive Top-p` (smallest prefix reaching cumulative probability $p$), `Entropy-Gated K` ($K = \text{clamp}(\text{round}(k_{\min} + (k_{\max}-k_{\min}) H_{\text{norm}}^\alpha))$), and our **Early-Exit Agreement Cascade**. The cascade ranks active agents using diversity- and cost-aware scores $p_\theta(a\mid q)\exp(-\beta_{\text{cost}}\tilde{c}_a)/(1+\alpha_{\text{div}})^{\text{count}(b(a))}$, queries $k_{\text{init}}=2$ fast agents first, and stops immediately when weighted token-F1 agreement against the leading canonical answer reaches $\tau_{\text{agree}}$ (default 0.85); otherwise, it escalates one agent at a time up to $k_{\max}$.

---

## Section 6.X — Resource-Efficiency Results, Hardware Profiling & Case Studies

Table~\ref{tab:resource_efficiency} (see `table_resource_acl_polished.tex`) summarizes the full 3-seed (42, 43, 44) compression ladder on **HotpotQA** (500/100/100) and **NewsQA** (377/65/68), while `fig_pareto_resource.pdf` and `fig_pool_pruning.pdf` visualize accuracy–cost frontiers and pool pruning trade-offs.

### 1. Eliminating 24× Graph-Build LLM Calls (`KG-ZeroLLM` vs. `KG-LLM-24`)
Direct counterfactual measurement on Kaggle T4×2 (Phase 1b wall-clock) confirms that `KG-ZeroLLM` removes the largest preprocessing bottleneck at negligible accuracy cost:
- **HotpotQA (700 graphs):** `KG-LLM-24` took **4,288.5s (71.5 min, 6.13 s/q)** vs. **289.9s (4.8 min, 0.41 s/q)** for `KG-ZeroLLM` — a **14.8× speedup** (`-50%` total calls, F1 `51.15 ± 0.71` vs. `51.54 ± 1.23`, EM `39.67` vs. `40.00`).
- **NewsQA (700 sliced graphs):** `KG-LLM-24` took **1,857.0s (30.9 min, 2.65 s/q)** vs. **86.0s (1.4 min, 0.12 s/q)** for `KG-ZeroLLM` — a **21.6× speedup** while *slightly exceeding* `KG-LLM-24` F1 (`64.04 ± 0.56` vs. `63.97 ± 0.28`).

### 2. Pool Pruning: Hardware Backbone Removal vs. Per-Agent Greedy Selection
Validation-set pruning diagnostics (`hotpotqa_pruning_val_report.json`, `newsqa_pruning_val_report.json`) reveal high redundancy among the 24 agents: **validation Oracle F1 remains completely flat (`71.24%` on HotpotQA, `78.33%` on NewsQA; drop = 0.00)** when halving the pool from 24 → 18 → 12 agents (reducing full-pool latency by 57–59%). However, we uncover a critical **hardware vs. agent-level insight**: per-agent greedy pruning (`VG-Pool-12`, `VG-Pool-8`) can retain a single `Gemma-2-2B` agent that preserves validation Oracle F1 (`70.99%` / `77.78%`), yet **still forces loading the full 6.0 GB `Gemma-2-2B` model** (keeping VRAM at **27.3 GB**). In contrast, **Hardware-Aware Backbone Pruning** removes `Gemma-2-2B` entirely, immediately cutting VRAM by **22% (`27.3 → 21.3 GB`)** and eliminating the T4 Triton bottleneck:
- **HotpotQA:** `VG-Pool-8 + Cascade` achieves the highest F1 (**`52.04 ± 1.15%`**, **`+0.46`** over Baseline S1) at **5.15 calls/q** and **1.47 s/q** (`-89%` calls and latency). `Pool-18 (no Gemma2) + Cascade` achieves **`51.68 ± 3.11%`** at **21.3 GB VRAM** (`-88%` calls, `-89%` latency), and ultra-compact `Pool-6 + Cascade` reaches **2.90 calls/q** and **0.92 s/q** (**15.2× faster**, `-94%` calls, `-93%` latency) at `50.68%` F1.
- **NewsQA:** Removing both `Gemma-2-2B` and noisier multi-turn roles (`mad`, `summary`, `sc`, `react_reflect`) *improves* generalization: **`Pool-6 (3×2 fast) + Cascade` achieves the best overall F1 (`65.89 ± 0.69%`, `+0.61` over Baseline S1)** and matches Baseline EM (`51.47%`) using only **2.82 calls/q**, **0.54 s/q** (**22.2× faster**, `-94%` calls, `-96%` latency), **2,062 tokens/q** (`-95%`), and **21.3 GB VRAM** (`-22%`).

### 3. Adaptive Strategy Comparison & Cost-Aware Sweep (`R3`)
On the full 24-agent pool, **Early-Exit Agreement Cascade** consistently dominates non-interactive selection rules on the extreme low-cost frontier:
- On HotpotQA, Cascade matches `Adaptive Top-p` (`50.82%` vs. `51.11%`) and `Entropy-Gated` (`51.26%`) while using **3.45 calls/q (1.11 s/q)** vs. **12.00 calls/q (3.73 s/q)** for `Top-p` (**3.4× fewer calls**) and **5.99 calls/q (1.74 s/q)** for `Entropy-Gated`.
- On NewsQA, Cascade cuts cost from **11.23–11.34 calls/q (3.44–3.52 s/q)** down to **3.67 calls/q (0.90 s/q)** (`-92%` vs. Baseline).
- In the 20-point `λ_cost × β_cost` sweep (`R3`), increasing inference-time cost preference `β_cost` from `0.0 → 1.5` monotonically reduces latency at fixed `λ_cost` (e.g., on HotpotQA at `λ=0.08`: `3.74 → 3.24 → 2.92 → 2.69 s/q` while F1 stays `50.71–51.42%`; on NewsQA at `λ=0.04`: `2.32 → 1.48 s/q` with F1 `63.57 → 63.52%`), demonstrating smooth **budget-controllable routing**.

### 4. End-to-End GPU Micro-Benchmark (`R4`, Kaggle T4×2 vLLM)
Measuring 30 real queries directly via vLLM OpenAI servers (FP16, `enforce-eager`, prefix caching enabled; `r4_e2e_gpu_bench.json`) confirms the strong latency asymmetry among the three surviving fast backbones: `Llama-3.2-3B-Instruct` (**`0.319 s/call`**, 143.6s startup) ≈ `Qwen2.5-3B-Instruct` (**`0.377 s/call`**, 72.0s startup) ≪ `Phi-3.5-mini-instruct` (**`0.889 s/call`**, 158.7s startup, **2.8× slower**). Each model occupies ~13.1 GB KV+weights under `gpu_memory_utilization=0.88` on a 15.36 GB T4 GPU.

### 5. Qualitative Case Studies: Dynamic Early Exit vs. Escalation
From `R2a_pool18_no_gemma` (`resource_case_studies.md`), the cascade adaptively allocates compute according to answer consensus:
- **HotpotQA Easy (`k=2`, `0.63s`, `1,720 tok`, `agree=1.00`, `F1=1.00`):** *"Based on a True Story... is an album by which country music star, with the single My Eyes?"* → `Llama-3.2-3B::mad` and `Qwen2.5-3B::mad` both return **`Blake Shelton`**, exiting immediately without invoking `Phi-3.5-mini`.
- **HotpotQA Hard (`k=8`, `1.94s`, `6,214 tok`, `agree=0.74`, `F1=1.00`):** *"When was the former Indian cricketer who made his ODI debuts during the 2000 ICC KnockOut Trophy born?"* → Initial agents disagree (`Qwen` hallucinates `22 October 1940`; `Phi` predicts `7 October 1978`). Low agreement triggers escalation to `k=8`, where `Llama` and `Phi` reach consensus on the exact gold answer **`7 October 1978`**.
- **NewsQA Easy (`k=2`, `0.29s`, `1,360 tok`, `agree=1.00`, `F1=1.00`):** *"Which country is most active in sponsoring terrorism?"* → Two fast `Qwen` agents (`raw`, `summary`) immediately agree on **`Iran`**.
- **NewsQA Hard (`k=8`, `1.41s`, `5,834 tok`, `agree=0.71`, `F1=1.00`):** *"What is the company working to do?"* → Early agents split between truncated **`repair`** (`Llama`) and complete **`repair the line and restore production`** (`Qwen`). Escalation resolves the partial-span disagreement and selects the full gold span (`F1=1.00`).

---

## Section 8 — Summary of Resource-Efficiency Contributions (Bullets)

- **Zero-LLM Graph Construction (`KG-ZeroLLM`):** Replaces 24 LLM calls/query during KG initialization with semantic-structural scoring, achieving **14.8× (HotpotQA)** and **21.6× (NewsQA)** faster graph construction (`-50%` total LLM calls) with comparable or higher F1.
- **Pool Pruning with Hardware Insight:** Shows that validation Oracle F1 stays flat (`0.00` drop) down to 12 agents, and that **backbone-level pruning** (removing `Gemma-2-2B`) saves **22% VRAM** (`27.3 → 21.3 GB`) while `Pool-6 + Cascade` beats Baseline S1 on NewsQA (`65.89%` vs. `65.28%` F1).
- **Early-Exit Agreement Cascade & 2D Cost-Aware Routing:** Combines 2D `(backbone × strategy)` latency regularization with agreement-triggered early exit, reducing total queries from **48 → 2.82–5.15 calls/q (`-89%` to `-94%`)**, latency from **12.0–14.0s → 0.54–1.47 s/q (`-89%` to `-96%`)**, and tokens by **`-89%` to `-95%`** while *surpassing* Baseline S1 F1 on both benchmarks (`+0.46` HotpotQA, `+0.61` NewsQA).
