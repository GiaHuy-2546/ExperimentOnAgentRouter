# Phase 2 Upgrade Plan — AgentRouter+ & Vietnamese QA Application

> **Cập nhật 22/12/2026:** cách chia lượt chạy trong tài liệu này đã được thay bằng ba run mới, xem [TEAMMATE_RUN_GUIDE.md](TEAMMATE_RUN_GUIDE.md). Các ý nâng cấp router bên dưới vẫn được đo, và được so với việc sửa khâu đọc.

Tài liệu tổng hợp kế hoạch nâng cấp **Pha 2** cho đề tài **LM01** (dựa trên *AgentRouter*, ACL 2026) sau khi hoàn tất Baseline Session 1 (`HotpotQA` & `NewsQA`) và phân tích sâu kết quả thực nghiệm tại [SESSION1_BASELINE_REPORT.md](results/SESSION1_BASELINE_REPORT.md) và [SESSION1_DEEP_DIAGNOSTICS.md](results/SESSION1_DEEP_DIAGNOSTICS.md).

---

## 1. Quyết định phạm vi đã chốt

1. **Giữ nguyên kho đáp án Tiếng Anh của Session 1 (không chạy lại Phase 2 / bỏ H6):**
   - Tái sử dụng 100% cache `hotpotqa_agent_answers_cache.jsonl` (16,800 dòng) và `newsqa_agent_answers_cache.jsonl` (12,240 dòng) từ Kaggle Dataset `lmcu000/agentrouter-baseline-s1-outputs`.
   - Đảm bảo mọi phép **ablation trên Tiếng Anh công bằng tuyệt đối** trên cùng trần Oracle (`73.59` HotpotQA / `74.89` NewsQA), nơi `70–72%` lỗi của Baseline đã được chứng minh là cứu được chỉ bằng nâng cấp phía Đồ thị + Router + Tổng hợp.
2. **Chốt cặp benchmark Tiếng Việt đối xứng 1–1 với Tiếng Anh (đã kiểm định thực tế từng bộ trên Hugging Face):**
   - **Multi-hop QA Tiếng Việt:** `nguyenlab/vimqa` *(VIMQA, LREC 2022 — tương ứng HotpotQA, 10 đoạn Wiki/câu, Pure Parquet, `gated=False`)*.
     - *Xử lý bẫy đã phát hiện:* Dữ liệu gốc bị xếp cụm theo Yes/No (`train[0:100]` là 100% `đúng`/`không`), cột `type` cố định `'bridge'` → **bắt buộc shuffle cố định `seed=42`** trước khi lấy `500 train / 100 val / 100 test`, không dùng cột `type` gốc làm nhãn phân loại.
   - **Direct / Extractive QA Tiếng Việt:** `taidng/UIT-ViQuAD2.0` *(COLING 2020 / VLSP 2021 — tương ứng NewsQA, Pure Parquet, `gated=False`)*.
     - *Xử lý bẫy đã phát hiện:* Split `test` bị ẩn đáp án (`answers=None`) → lọc `is_impossible == False` & đáp án không rỗng **trước khi cắt**, lấy **500 mẫu từ `train`** (shuffle `seed=42`) và chia `validation` theo **nhóm bài viết (`title`) không trùng nhau** thành **100 `val` + 100 `test`** (đúng giao thức Appendix B.3 của bài báo gốc).
   - **Công cụ NLP Tiếng Việt đã kiểm định (`gated=False`, thuần PyTorch GPU, không Java):**
     - Embedder đa ngôn ngữ: `intfloat/multilingual-e5-base` (768-dim, cùng chiều với `bert-base-uncased` để không tăng tham số Router).
     - NER Tiếng Việt: `NlpHUST/ner-vietnamese-electra-base` (`PERSON/LOCATION/ORGANIZATION/MISCELLANEOUS`) + regex `DATE`/`NUMBER` + tiêu đề Wikipedia.
     - Quan hệ cú pháp Tiếng Việt: `stanza` (`vi`, UD_Vietnamese-VTB) trên GPU kèm fallback đồng xuất hiện trong câu.

---

## 2. Năm trụ cột nâng cấp (`AgentRouter+`)

### Trụ cột 1 — Đồ thị đa ngôn ngữ có ngữ nghĩa thật & Bỏ 24× LLM dựng đồ thị (`H1` + `H5`)
- **Biểu diễn node đầy đủ & đa ngôn ngữ (`H1`):**
  - Embed câu hỏi thật (prefix `"query: "`), mô tả hành vi backbone + chiến lược của 24 agent, và thực thể/quan hệ bằng `intfloat/multilingual-e5-base`.
  - Gắn thêm đặc trưng cấu trúc cho mỗi node thực thể (`log(1+mentions)`, `is_qhit`, `is_rel`, bậc chuẩn hóa, khoảng cách hop từ `q_ref`, loại NER).
  - Bổ sung cạnh ngược `inc:src_rev` / `inc:tgt_rev` (lan truyền 2 chiều) và nối `q_ref` ngữ nghĩa (`match_question_entities_sem`) + sửa Unicode giữ nguyên dấu Tiếng Việt.
- **Dựng cạnh `agent → entity` không cần LLM (`H5` — `KG-ZeroLLM`):**
  - Thay **24 lần gọi LLM/câu hỏi** ở Phase 1b (tốn 53 phút HotpotQA, 22 phút NewsQA) bằng cơ chế liên kết ngữ nghĩa–cấu trúc **0 LLM calls** theo đúng tính cách 6 chiến lược:
    - `raw`: ưu tiên 1-hop quanh `q_ref` + độ tương đồng trực tiếp với câu hỏi.
    - `cot`: ưu tiên thực thể cầu nối 2-hop có độ trung tâm/bậc cao.
    - `sc`: ưu tiên độ đồng thuận tần suất xuất hiện (`mentions`) + ngữ nghĩa.
    - `mad`: chọn bằng **MMR (Maximal Marginal Relevance)** để phủ các ứng viên cạnh tranh đa dạng.
    - `react_reflect`: ưu tiên thực thể có cả hỗ trợ quan hệ (`degree ≥ 1`) lẫn khớp câu hỏi.
    - `summary`: tập lõi gọn nhất theo PageRank/hub của đồ thị.
  - *Ablation đối đầu trên Tiếng Anh:* So sánh trực tiếp **`KG-LLM-24` (đã sửa lỗi truyền `rel_triples` & `is_qhit`)** vs **`KG-ZeroLLM` (0 LLM calls)** về cả F1/EM lẫn tổng số LLM calls/câu hỏi.

### Trụ cột 2 — Học tập trung câu bất đồng + Router phân rã & Tự đoán loại câu hỏi (`H2`)
- **Disagreement-Weighted Supervision:** Giảm trọng số (hoặc lọc) `30–41%` mẫu train mà cả 24 agent đều đúng hoặc đều sai (nhãn đều `1/24`), dồn tín hiệu gradient vào `~55–60%` câu hỏi có phân hóa thực sự giữa các agent.
- **Sửa tối ưu hóa:** `F.kl_div(..., reduction="sum")`, thay `use_instance_norm=1` cứng bằng **learnable logit temperature**, mini-batch **gradient accumulation (`8`)**, cosine LR schedule.
- **Factorized Backbone × Strategy Scoring:**
  $$s(q, a) = s_{\text{joint}}(h_q^{(L)}, h_a^{(L)}) + \alpha_b\, s_{\text{bb}}(h_q^{(L)}, e_{b(a)}) + \alpha_r\, s_{\text{role}}(h_q^{(L)}, e_{r(a)}) + \gamma\, s_{\text{task}}(\hat{t}(q), h_a^{(L)})$$
  giúp chia sẻ thống kê giữa 6 chiến lược cùng backbone và 4 backbone cùng chiến lược, chống học vẹt trên 377–500 mẫu.
- **Online Question-Type Auxiliary Head:** Huấn luyện đầu phân loại phụ với `question_type` (khi có ở train), nhưng ở inference tự dự đoán phân phối mềm $\hat{t}(q) = \sum_t \hat{p}(t|q)e_t$ và trộn vào `logits` → **0 phụ thuộc nhãn `question_type` lúc test / thực tế**.
- **Smooth Early Stopping:** Chọn checkpoint theo **Validation Expected-F1 Reward** ($\mathbb{E}_{a\sim p_\theta}[\text{F1}(y_a, g)]$) mượt và ổn định hơn bỏ phiếu rời rạc trên 65–100 mẫu val.

### Trụ cột 3 — Chọn đa dạng Backbone & Định tuyến động có tính độ trễ thật (`H4`)
- **Diversity-Aware Selection:** Kết hợp phạt entropy theo backbone lúc train và cơ chế ưu tiên đa dạng backbone khi chọn Top-$K$ / Adaptive (chống sụp đổ dồn cả Top-5 vào 1 backbone duy nhất như Baseline HotpotQA/NewsQA).
- **Adaptive Top-$p$ & Cost-Aware Routing:**
  - Chọn tập agent động nhỏ nhất $S(q)$ đạt tổng xác suất $\ge \tau_p$ (kẹp trong $[K_{\min}, K_{\max}]$).
  - Dùng **độ trễ thực đo từ Session 1** (`Qwen 6.6p`, `Llama 7.9p`, `Phi 16.4p`, `Gemma 47.8p`) làm vector chi phí $c_a$ trong hàm mục tiêu $\mathcal{L}_{\text{cost}} = \lambda \sum_a p_\theta(a|q) c_a$.
  - Tạo đường cong **Pareto Frontier (F1/EM theo Avg #Agents, Tổng LLM calls gồm cả dựng đồ thị, và Thời gian suy luận thực tế)** — giải quyết trực tiếp **Limitation #1** của bài báo ACL 2026.

### Trụ cột 4 — Đồng thuận theo nghĩa có lọc nhiễu (`H3` — Filtered Hybrid MBR)
- Thay exact-string voting bằng **Minimum Bayes Risk (MBR) Weighted Consensus** trên tập agent đã được Router lọc & cân trọng số:
  $$\hat{y}(q) = \arg\max_{c \in \mathcal{C}(S(q))} \sum_{a \in S(q)} p_\theta(a \mid q, \mathcal{G}) \cdot \Big[(1-\beta)\,\text{F1}_{\text{tok}}(c, y_a) + \beta\,\cos(\mathbf{e}_c, \mathbf{e}_{y_a})\Big] - \eta \cdot \text{len\_pen}(c)$$
- Kèm kiểm soát độ dài nhẹ (`len_pen`) để tránh bẫy câu trả lời dài dòng của agent yếu cướp phiếu (đã phát hiện trên Majority Vote của NewsQA).

### Trụ cột 5 — Đối chuẩn học được & Chuyển giao Tiếng Việt / Xuyên ngôn ngữ (`H8` + `H7`)
- **Learned Routing Baselines (`H8`):** Chạy trên cùng cache & 3 seeds để khóa chặt phản biện về vai trò của KG:
  1. `Query-Only MLP Router` (chỉ dùng embedding câu hỏi, không đồ thị).
  2. `Bipartite GraphRouter` (chỉ nối `Question ↔ Agent`, bỏ toàn bộ node `Entity`/`REL`).
- **Ứng dụng Tiếng Việt & Cross-Lingual Transfer (`H7`):**
  - Chạy trọn bộ trên `VIMQA` (500/100/100) và `UIT-ViQuAD 2.0` (500/100/100) với cùng 4 backbone (2B–3.8B), prompt tiếng Việt chuẩn hóa `đúng`/`không`, `max_tokens=96`, `truncate=5500`.
  - Đánh giá **Cross-Task EN** (`HotpotQA ↔ NewsQA`, `Joint EN`), **Zero-Shot Cross-Lingual (`HotpotQA EN → VIMQA VN`, `NewsQA EN → UIT-ViQuAD VN`)**, và **Joint Bilingual (EN + VN)**.

---

## 3. Kế hoạch chạy thực nghiệm trên Kaggle T4 × 2 (đa tài khoản, chạy song song)

| Kernel / Notebook | Mục tiêu | Input Mount | Thời gian dự kiến | Output chính (zip cả `runs/` & `data/*_json`) |
| :--- | :--- | :--- | :---: | :--- |
| **Session 2:** `kaggle_upgrade_en.ipynb` | Toàn bộ Upgrade & Ablation Tiếng Anh (`HotpotQA` + `NewsQA`, 3 seeds): `H8` baselines, thang ablation `+H1 → +H2 → +H3 → +H4`, đối đầu `H5` (`KG-LLM-24` vs `KG-ZeroLLM`), `H7` cross-task EN, Pareto | `lmcu000/agentrouter-baseline-s1-outputs` | **~2.5–3h** | Bảng Ablation EN, Pareto EN, checkpoints EN, graphs EN |
| **Session 3:** `kaggle_vietnamese.ipynb` *(chạy song song)* | Trọn bộ Tiếng Việt (`VIMQA` + `UIT-ViQuAD 2.0`, 500/100/100, 3 seeds): Phase 1 VN (`NlpHUST NER + Stanza vi + KG-ZeroLLM + E5-multi`), Phase 2 cache 4 backbone, Phase 3+4 (5 heuristics + `H8` + Baseline-style VN + Full `AgentRouter+` + Pareto) | *(không cần mount, hoặc mount Session 2 để chạy luôn H7)* | **~5.5–6.5h** | Cache VN sạch, Bảng chính VN, Pareto VN, checkpoints & graphs VN |
| **Session 4:** `kaggle_crosslingual_analysis.ipynb` | Tổng hợp cuối: **H7 Zero-Shot Cross-Lingual (`EN → VN`)**, **Joint Bilingual**, xuất bảng LaTeX/Markdown, đồ thị Pareto và **Error Analysis / Case Studies** cho bài báo ACL 4 trang | Outputs Session 2 + Session 3 | **~10–15 phút** | Toàn bộ bảng, hình, và ví dụ định tính cho báo cáo |

---

## 4. Mapping trực tiếp vào Báo cáo ACL Short Paper (4 trang Tiếng Anh)

- **Mục 4 (Method) & Mục 8 (Summarization of Proposed Method):** Trình bày gọn 4 đóng góp cốt lõi của `AgentRouter+`: (1) Zero-LLM Multilingual Semantic-Structural KG, (2) Disagreement-Weighted Factorized Online-Type RouterGNN, (3) Diversity-Aware Adaptive & Cost-Aware Selection, (4) Filtered Hybrid MBR Consensus.
- **Mục 6 (Results and Analysis):**
  - *Table 1:* Kết quả chính trên 4 benchmark (`HotpotQA`, `NewsQA`, `VIMQA`, `UIT-ViQuAD 2.0`) vs 5 Heuristics + 2 Learned Baselines (`Query-MLP`, `Bipartite GraphRouter`) + `Baseline AgentRouter` + **`AgentRouter+`**.
  - *Table 2:* Thang Ablation từng thành phần (`+H1 → +H2 → +H3 → +H4`, `24×LLM vs 0-LLM KG`) + Cross-Lingual Transfer (`EN → VN`).
  - *Figure 2:* Biểu đồ Pareto **F1/EM vs Thời gian suy luận thực tế & Tổng số LLM calls/câu** (giảm từ 48 calls → ~3–6 calls, tiết kiệm >85% độ trễ).
  - *Error Analysis:* Phân tích định tính 2–3 ví dụ EN & VN (MBR cứu lệch phrasing, Diversity-Aware cứu single-backbone collapse, Cost-Aware loại bỏ nút cổ chai Gemma 2).
