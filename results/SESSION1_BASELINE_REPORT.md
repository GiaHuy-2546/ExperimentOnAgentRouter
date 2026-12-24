# Session 1 Baseline Report — AgentRouter (HotpotQA & NewsQA)

- **Kernel:** `lmcu000/agentrouter-baseline-s1` (v14, Kaggle GPU **T4 × 2**, commit `d01a8f4`)
- **Trạng thái:** Hoàn thành **100% không lỗi**, `Gemma 2 OOM = 0`, `zero_agent_edges = 0`, `question_type = 100%`.
- **Tổng thời gian chạy:** **203.93 phút (~3.40 giờ)**
  - Setup: `4.62 phút`
  - **HotpotQA** (dùng cache sạch + top-up 335 dòng): `85.04 phút` (Phase 1a spaCy `3.9m`, Phase 1b KG `53.0m`, Phase 1c BERT `2.7m`, Phase 2 top-up `12.8m`, Phase 3 3-seed `11.3m`)
  - **NewsQA** (chạy mới 100%): `113.70 phút` (Phase 1a spaCy `2.2m`, Phase 1b KG `22.1m`, Phase 1c BERT `1.6m`, Phase 2 4 backbone `78.7m` [Qwen `6.6m`, Llama `7.9m`, Phi `16.4m`, Gemma `47.8m`], Phase 3 3-seed `8.0m`)
- **Cấu hình Baseline:** 4 backbone (`qwen2p5_3b`, `llama3p2_3b`, `phi3p5_mini`, `gemma2_2b`) × 6 roles (`raw`, `cot`, `sc`, `react_reflect`, `mad`, `summary`) = **24 agents**; Router `HeteroRouterGNN` (`hid_dim=256`, `layers=2`, `epochs=10`, `lr=1e-4`, `topk_eval=24`); chạy **3 seeds (`42, 43, 44`)**.

---

## 1. Bảng kết quả chính (3 seeds: 42, 43, 44)

### 1.1. HotpotQA (`500` train / `100` val / `100` test)

| Method | F1 (%) | EM (%) | Notes |
| :--- | :---: | :---: | :--- |
| Average (24 agents) | 49.65 | 36.38 | Mean of 24 agents |
| Majority Vote | 51.70 | 40.00 | Unweighted vote (invalid filtered) |
| Best LLM (val-selected) | 49.96 | 37.00 | `phi3p5_mini::raw` |
| Best Agent (val-selected) | 49.96 | 37.00 | `phi3p5_mini::raw` |
| Best LLM (test-best raw) | 54.19 | 41.00 | `llama3p2_3b::raw` |
| Best Agent (test-best) | 55.47 | 42.00 | `llama3p2_3b::cot` |
| **AgentRouter (K=24)** | **51.58 ± 0.65** | **39.00 ± 0.00** | 3 runs |
| **AgentRouter (K=3)** | **50.42 ± 0.50** | **38.00 ± 1.00** | 3 runs |
| **AgentRouter (K=5)** | **50.59 ± 0.55** | **37.67 ± 0.58** | 3 runs |
| **AgentRouter (K=10)** | **51.73 ± 2.27** | **38.67 ± 2.08** | 3 runs |
| **AgentRouter (Best K=15)** | **51.75 ± 1.06** | **39.00 ± 1.00** | Best K in 1..24 |
| Oracle | 73.59 | 59.00 | Upper bound (**+21.84 F1 headroom**) |

- **Cache test valid:** `llama3p2_3b` `100%`, `phi3p5_mini` `100%`, `gemma2_2b` `99.83%` (`599/600`), `qwen2p5_3b` `95.00%` (`570/600`).
- **Top backbone (F1):** `llama3p2_3b` (`50.03–55.47`) > `phi3p5_mini` (`45.88–51.46`) ≈ `qwen2p5_3b` (`45.62–50.43`) > `gemma2_2b` (`46.47–49.30`).

### 1.2. NewsQA (`377` train / `65` val / `68` test — sau `apply_filter` trên slice 500/100/100)

| Method | F1 (%) | EM (%) | Notes |
| :--- | :---: | :---: | :--- |
| Average (24 agents) | 57.00 | 40.13 | Mean of 24 agents |
| Majority Vote | 66.36 | 52.94 | Unweighted vote (invalid filtered) |
| Best LLM (val-selected) | 62.02 | 44.12 | `qwen2p5_3b::raw` |
| Best Agent (val-selected) | 60.60 | 44.12 | `qwen2p5_3b::sc` |
| Best LLM (test-best raw) | 62.60 | 47.06 | `phi3p5_mini::raw` |
| Best Agent (test-best) | 63.45 | 44.12 | `phi3p5_mini::cot` |
| **AgentRouter (K=24)** | **65.28 ± 0.24** | **51.47 ± 0.00** | **Vượt test-best Agent +1.83 F1 / +7.35 EM** |
| **AgentRouter (K=3)** | **63.47 ± 0.78** | **46.57 ± 1.70** | 3 runs |
| **AgentRouter (K=5)** | **63.35 ± 0.79** | **46.08 ± 0.85** | 3 runs |
| **AgentRouter (K=10)** | **64.02 ± 0.92** | **48.53 ± 1.47** | 3 runs |
| **AgentRouter (Best K=18)** | **65.28 ± 0.24** | **51.47 ± 0.00** | Best K in 1..24 |
| Oracle | 74.89 | 60.29 | Upper bound (**+9.61 F1 headroom**) |

- **Cache test valid:** `gemma2_2b`, `llama3p2_3b`, `phi3p5_mini` đều `100%` (`408/408`); `qwen2p5_3b` `98.53%` (`402/408`).
- **Top backbone (F1):** `phi3p5_mini` (`62.16–63.45`) > `qwen2p5_3b` (`55.94–62.50`) > `gemma2_2b` (`53.15–55.09`) > `llama3p2_3b` (`49.00–53.62`).

---

## 2. Chẩn đoán thực nghiệm (định hướng trực tiếp cho Phase 2 Upgrade)

1. **Chuyên môn hóa chéo giữa các backbone rất rõ rệt (động lực cho routing):**
   - `llama3p2_3b` là backbone **mạnh nhất trên HotpotQA** (`55.47` F1) nhưng lại là backbone **yếu nhất trên NewsQA** (`53.62` F1), kém `phi3p5_mini` (`63.45`) gần 10 điểm F1.
   - Khoảng cách tới **Oracle** rất lớn (`+21.84` F1 HotpotQA, `+9.61` F1 NewsQA), chứng minh bài toán routing có dư địa cải thiện thực sự.
2. **Router Baseline bị under-fitting nặng và hành xử gần giống Majority Vote:**
   - Quan sát `epoch_train_log.jsonl` (10 epochs): `train_loss` hầu như đứng yên (`0.0338 → 0.0320` trên HotpotQA; `0.0330 → 0.0301` trên NewsQA), `train_F1` hầu như không tăng (`0.582 → 0.584` trên HotpotQA) và `val_F1` đạt đỉnh ngay epoch 1–2 rồi dao động nhẹ.
   - Hệ quả: `AgentRouter (K=24)` vượt `val-selected Best Agent` trên cả 2 bộ và vượt `test-best Agent` trên NewsQA (`65.28` vs `63.45`), nhưng lại **ngang/thấp nhẹ so với Majority Vote** (`51.58` vs `51.70` HotpotQA; `65.28` vs `66.36` NewsQA) và **chưa vượt `llama3p2_3b::cot`** trên HotpotQA (`55.47`).
3. **5 điểm nghẽn kiến trúc cố hữu của code gốc đã giữ nguyên ở Baseline (chi tiết trong `Docs/old_notes/BASELINE_NOTES.md`):**
   - `embed_nodes()` (`graph_build/pyg_utils.py`): chỉ embed hằng số `"QUESTION::q"` thay vì text câu hỏi thật, và embed ID agent thay vì mô tả role/năng lực; chưa đưa NER type/frequency.
   - `F.kl_div(..., reduction="batchmean")` trên tensor 1D `[24]` (`scripts/AgentTrainer.py`): chia gradient đi **24 lần**, trực tiếp gây ra loss ~`0.03` và router hầu như không học nổi trong 10 epochs.
   - `entity_block` & `relation_block` bị bỏ qua trong `agentrouter_train/llm.py`.
   - `graph_build/builders.py` chưa truyền `rel_triples_for_prompt` & `is_qhit`, cạnh `inc:src`/`inc:tgt` một chiều.
   - `prompts/roles.json` ép JSON 1-turn ngay, không có trường `reasoning` nên các role `cot`/`sc`/`mad`/`react_reflect` chưa bứt phá rõ so với `raw` (ví dụ `mad` hiện thường thấp hơn `raw`).

---

## 3. Tài nguyên Baseline đã chốt & sẵn sàng tái sử dụng cho Phase 2

- **Trong Git repo (`D:\University\Proj\NLP\nlp-agent-router`):**
  - `Docs/old_notes/BASELINE_NOTES.md` — ranh giới Phase 1 vs Phase 2 & checklist apply Tiếng Việt.
  - `results/baseline_s1/hotpotqa_baseline_summary.{md,json}`, `results/baseline_s1/hotpotqa_timings.json`
  - `results/baseline_s1/newsqa_baseline_summary.{md,json}`, `results/baseline_s1/newsqa_timings.json`
- **Kaggle Dataset (private, sẵn sàng mount vào notebook Phase 2):**
  - `lmcu000/agentrouter-baseline-s1-outputs` (bản cục bộ gitignored tại `kaggle_datasets/baseline_s1_outputs/`):
    - `hotpotqa_agent_answers_cache.jsonl` (`16,800` dòng đầy đủ — tái sử dụng ngay cho các thí nghiệm chỉ sửa Router/GNN mà không đổi prompt Phase 2)
    - `newsqa_agent_answers_cache.jsonl` (`12,240` dòng đầy đủ)
    - `baseline_outputs_hotpotqa.zip` & `baseline_outputs_newsqa.zip` (gồm đầy đủ checkpoint 3 seed, `epoch_train_log.jsonl`, `eval_only_topk1_24_results.jsonl`, `correct/incorrect_*.jsonl` phục vụ Error Analysis Mục 6)
  - *Lưu ý:* File zip Phase 1 hiện chứa thư mục `runs/<task>_baseline/` (không gồm `data/<task>_*_pyg.pt` do đồ thị chỉ tốn ~25–55 phút dựng lại trên T4×2, và nhiều nâng cấp Phase 2 như sửa `embed_nodes()` / `builders.py` vốn cũng cần dựng/re-embed đồ thị mới).
- **Dự toán nếu chạy thêm Session 2 (`2wiki` + `triviaqa`):** khoảng **5–6 giờ** trên Kaggle T4×2 (dư lớn so với giới hạn 12h).
