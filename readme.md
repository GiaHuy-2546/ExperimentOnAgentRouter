# AgentRouter (2B–3.8B Adaptation)

Kho mã nguồn cài đặt và thử nghiệm cho đề tài **LM01**: *Integrating Knowledge Graphs and Large Language Models in Agent Routing for Collaborative Question Answering Systems* (dựa trên bài báo **AgentRouter**, ACL 2026).

Phiên bản này được cấu hình lại để chạy gọn nhẹ và miễn phí trên **Kaggle GPU (T4 / T4 x2)** thông qua **vLLM OpenAI-compatible server**, thay thế 4 LLM backbone lớn bằng **4 mô hình 2B–3.8B** đa dạng họ mô hình:

| Backbone ID | HuggingFace Model | Tham số |
| :--- | :--- | :---: |
| `qwen2p5_3b` | `Qwen/Qwen2.5-3B-Instruct` | 3B |
| `llama3p2_3b` | `meta-llama/Llama-3.2-3B-Instruct` | 3B |
| `gemma2_2b` | `google/gemma-2-2b-it` | 2B |
| `phi3p5_mini` | `microsoft/Phi-3.5-mini-instruct` | 3.8B |

Kết hợp với **6 chiến lược tác tử** (`raw`, `cot`, `sc`, `mad`, `react_reflect`, `summary`) tạo thành **24 agent** trong [prompts/roles.json](prompts/roles.json).

---

## Cấu trúc thư mục

* `graph_build/` — Trích xuất thực thể & quan hệ phụ thuộc (spaCy), dựng đồ thị tri thức dị thể (`HeteroData`)
* `agentrouter_train/` — Kiến trúc `RouterGNN` (`HGTConv`), hàm loss KL, tiện ích LLM & đánh giá EM/F1
* `prompts/` — Cấu hình 24 agent (`roles.json`) và `type_vocab` theo từng bộ dữ liệu
* `scripts/` — Các script chạy chính:
  * `build_graph_all.py`: Xây dựng đồ thị JSON & `.pt` (hỗ trợ `--overwrite` và `--llm_model`)
  * `enrich_question_type.py` & `enrich_question_type_llm.py`: Gán nhãn `question type` (không rò rỉ đáp án)
  * `reembed_json_to_pt.py`: Embed BERT và đóng gói `.pt` kèm `question_type`
  * `precompute_cache.py`: Sinh cache câu trả lời theo từng backbone (hỗ trợ `--retry_bad` và báo cáo health-check)
  * `hf_openai_server.py`: Server OpenAI-compatible cho Gemma 2 trên T4 (hỗ trợ JSON schema prefill + multi-GPU)
  * `train_router.py` & `AgentTrainer.py`: Huấn luyện (`--seed`, `--shuffle`, `--cache_path`) và đánh giá `RouterGNN`
  * `eval_baselines.py`: Tính 5 mốc đối chứng (`Average`, `Majority Vote`, `Best LLM`, `Best Agent`, `Oracle`) và tổng hợp `mean ± std` nhiều seed
* `kaggle_baseline.ipynb` — Notebook chạy mốc **Baseline hoàn chỉnh** end-to-end trên Kaggle (khuyến nghị)
* `BASELINE_NOTES.md` — Tóm tắt thay đổi Baseline và ranh giới cho pha Upgrade / Apply Tiếng Việt

---

## Cài đặt môi trường Local (`.venv`)

Môi trường ảo đã được tạo tại `.venv/`. Kích hoạt và cài đặt thư viện:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install torch_geometric
python -m spacy download en_core_web_trf
```

---

## Chạy nhanh trên Kaggle (T4 x2, limit 12h)

1. Đẩy repo lên GitHub (file `.gitignore` đã loại trừ `.venv/`, `data/`, `runs/`, `*.pt`, `*.jsonl`).
2. Mở hoặc push notebook [kaggle_baseline.ipynb](kaggle_baseline.ipynb) lên Kaggle (bật GPU **T4 x2** và **Internet**):
   * **Bước xác thực (`RUN_MODE = "TEST"`, ~12–18 phút):** Chạy thử 20 mẫu (12 train / 4 val / 4 test), 2 seeds, đủ cả 4 backbone để kiểm tra 0 lỗi và xem bảng dự phóng ETA thực tế cho `FULL`.
   * **Bước chạy chính thức (`RUN_MODE = "FULL"`):** Khuyến nghị chạy **2 datasets/session 12h** (~5–6 giờ/session): Session 1 `["hotpotqa", "newsqa"]`, Session 2 `["2wiki", "triviaqa"]`.
   * Pipeline tối ưu cho T4 x2: spaCy GPU pre-extract $\rightarrow$ vLLM **DP=2** (`cuda:0:8000` & `cuda:1:8001`, `--enable-prefix-caching`) $\rightarrow$ Gemma 2 micro-batch 2 GPU (`hf_openai_server.py`) $\rightarrow$ chunked cache precompute $\rightarrow$ 3-seed training + single-pass `K=1..24` $\rightarrow$ `eval_baselines.py`.

---

## Chạy bằng API ngoài (tùy chọn)

Hệ thống hỗ trợ cả OpenAI-compatible server (qua `OPENAI_BASE_URL`), Together AI (`TOGETHER_API_KEY`), hoặc OpenAI (`OPENAI_API_KEY`):

```bash
# Ví dụ trỏ tới vLLM server local
export OPENAI_BASE_URL="http://localhost:8000/v1"
export OPENAI_API_KEY="EMPTY"
```
