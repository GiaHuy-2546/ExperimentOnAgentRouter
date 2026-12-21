# Baseline Notes & Phase 2 Roadmap

Tài liệu tóm tắt ranh giới giữa **Pha 1 (Baseline tái hiện sạch)** và **Pha 2 (Upgrade / Apply Tiếng Việt)** cho đề tài LM01.

## 1. Những gì đã sửa & tối ưu cho mốc Baseline (Kaggle T4 x2)
- **Tối ưu tài nguyên & tốc độ cho T4 x2 (limit 12h):**
  - Chuyển spaCy `en_core_web_trf` sang bước pre-extract trên **GPU** trước khi bật vLLM (`--extract_only` / `--spacy_cache` ở `scripts/build_graph_all.py`).
  - Hỗ trợ **Data Parallelism 2 GPU (DP=2)** qua `OPENAI_BASE_URLS` (`cuda:0:8000` & `cuda:1:8001`), bật vLLM `--enable-prefix-caching`, đưa phần ngữ cảnh chung lên đầu prompt và gắn cố định từng mẫu vào 1 replica (`graph_build/agents.py`, `graph_build/builders.py`, `graph_build/process.py`).
  - Bổ sung **dynamic micro-batching 2 GPU** (`max_batch=4`, cap `max_new_tokens=64` cho `AnswerSchema`, dừng sớm sau `}`, tự hạ `batch=1` khi OOM) trong `scripts/hf_openai_server.py` cho `gemma2_2b`.
  - Xóa nút cổ chai 6-job/mẫu bằng chunked batching (`--chunk_samples 32`) + length bucketing trong `scripts/precompute_cache.py`, và client pool đa endpoint trong `agentrouter_train/llm.py`.
  - Bỏ qua bước đọc JSON từ đĩa khi đã hit cache (`scripts/AgentTrainer.py`) và gom toàn bộ `--eval_only` `K=1..24` vào 1 lượt forward duy nhất (`scripts/train_router.py`).
- **Độ chính xác, không leakage & kiểm định trước khi chạy full:**
  - Chặn tái sử dụng nhầm đồ thị `--use_llm 0`, sửa loader HotpotQA (`scripts/enrich_question_type.py`), xóa gold `Answer` khỏi `scripts/enrich_question_type_llm.py`, lọc `"No answer"`/`"unanswerable"` khỏi voting, cố định `--seed` + `--shuffle` + `--topk_eval 24`, nạp lại best-val checkpoint cho `[FINAL TEST]`, và thêm `scripts/eval_baselines.py`.
  - Tích hợp sẵn `RUN_MODE = "TEST" | "FULL"` và bộ **dự phóng ETA tự động** (tách riêng thời gian khởi động server và thời gian suy luận tỷ lệ theo mẫu) ngay trong `kaggle_baseline.ipynb`.

## 2. Những hạn chế cố hữu từ code gốc **cố ý giữ nguyên** để làm Upgrade (Pha 2)
Giữ nguyên các điểm sau ở Baseline để khi sửa ở Pha 2 sẽ có kết quả ablation rõ ràng cho Mục 6 & Mục 8 báo cáo:
1. `embed_nodes()` (`graph_build/pyg_utils.py`) hiện chỉ embed hằng số `"QUESTION::q"` và chuỗi `id` (chưa embed nội dung câu hỏi thật, prompt tác tử hay type/frequency của thực thể).
2. `entity_block` và `relation_block` được tạo từ subgraph nhưng chưa đưa vào prompt trong `agentrouter_train/llm.py`.
3. `graph_build/builders.py` chưa truyền `rel_triples_for_prompt` & `is_qhit` vào LLM chọn thực thể; cạnh `inc:src` / `inc:tgt` hiện một chiều.
4. `F.kl_div(..., reduction="batchmean")` trên tensor 1D `[24]` trong `scripts/AgentTrainer.py` (chia tổng KL cho 24); `task_logits` chưa kết hợp ở inference.
5. Prompt trong `prompts/roles.json` bị ép 1-turn JSON không có trường `reasoning` trung gian cho CoT / SC / MAD / ReAct-Reflect.

## 3. Các điểm cần thay đổi khi Apply sang Tiếng Việt / Bài toán thực tế (Pha 2)
1. **Chuẩn hóa chuỗi Unicode:** Thay regex `[^a-z0-9 ]` trong `agentrouter_train/text_utils.py` và `graph_build/pyg_utils.py` để không xóa dấu tiếng Việt.
2. **NLP & Embedder đa ngôn ngữ:** Thay `en_core_web_trf` và `bert-base-uncased` bằng bộ NER/dep tiếng Việt + embedder đa ngôn ngữ (`BGE-M3` / `multilingual-e5` / `PhoBERT`).
3. **Matching `q_ref` & độ dài ngữ cảnh:** Thay substring token đơn trong `question_hit_entities()` bằng tách từ/matching ngữ nghĩa; nới `truncate(3500)` và `max_answer_words`.
4. **Pool LLM & Prompt miền thực tế:** Cập nhật prompt theo miền dữ liệu tiếng Việt và cân nhắc bộ phân loại `question_type` online không cần nhãn sẵn.
