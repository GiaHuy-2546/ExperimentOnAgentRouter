# Kế hoạch Thực nghiệm 2 Trục — Squad 4 Model Lớn (Đề tài LM01)

> **Đề tài:** *Integrating LLM and KG in Agent Routing for Collaborative QA*  
> **Squad đánh giá:** `Qwen2.5-7B`, `Llama-3-8B`, `Mixtral-8x7B`, `gpt-oss-20b` (kèm mốc mở rộng thế hệ mới `Qwen3.5-9B`)  
> **Tài liệu trực quan đi kèm:** `Docs/plan_large4_2axes.html` (mở trực tiếp trên trình duyệt)

---

## 1. Bức tranh 2 Trục (Vì sao tách thành 2 trục?)

Toàn bộ thực nghiệm được tách thành **2 trục độc lập** để không lẫn lộn giữa *tối ưu kỹ thuật hệ thống* và *kiểm chứng đóng góp khoa học theo đúng tên đề tài*:

1. **Trục 1 — Dọn sạch nền & Tối ưu hệ thống đa model (Thực dụng):**
   - Trả lời: *Bỏ hết các lượt gọi thừa của bài báo gốc (48 calls/câu) thì phối hợp 4 model lớn kiểu nào cho điểm cao nhất và nhanh/rẻ nhất?*
   - Gồm: cô lập `Zero-LLM KG` (bỏ 24 call LLM dựng KG), kiểm chứng bỏ `Mixtral-8x7B`, chọn `Best-Prompt-per-Backbone`, gọi tuần tự + dừng sớm theo độ trễ thật (`Mạnh trước` vs `Nhanh trước`), nâng cấp bộ chốt đáp án (`Listwise Answer Scorer` vs `MBR F1`), và thử cắm thêm `Qwen3.5-9B` (0 gọi LLM).
2. **Trục 2 — Kiểm chứng sòng phẳng 3 giả thuyết lõi về KG, Agent Routing & Thích nghi (Khoa học, 0 GPU):**
   - Trả lời: *Trong điều kiện cụ thể nào thì **KG**, **Agent Routing theo từng câu hỏi**, và **Học thích nghi trực tuyến** thực sự có ích?*
   - Gồm 3 bài kiểm chứng độc lập trên CPU từ dữ liệu sẵn có: **H1** (cô lập `Paragraph-Entity Graph` & cầu nối 2-hop ở ca mù mờ), **H2** (Agent Routing trên luồng trộn `Mixed-EN/VI` có rào chắn triệt shortcut số đoạn), và **H3** (học thích nghi trực tuyến `Continual` sau khi vá cơ chế tự chấm thưởng và thêm kiểm toán nhỏ `ε-Audit`).
   - Nguyên tắc trung thực: chạy trọn vẹn trên `validation` trước để lấy bức tranh kết quả tốt nhất và trung thực nhất, sau đó mới chọn lọc phần mạnh/sạch nhất để đưa vào báo cáo.

---

## 2. Quy tắc Thống nhất & Chống rò rỉ

- **Tập thiết kế (`validation`):** `HotpotQA (700)`, `ViMQA (698)` *(2 bộ chính)*; `NewsQA (510)`, `ViQuAD (700)` *(2 bộ phụ)* — tổng `2,608` câu, khóa sẵn trong `data/llm_answers/paper_models/validation/<task>/` (dùng đúng `folds.csv` chia theo bài đọc).
- **Tập xác nhận (`test`):** `HotpotQA (2,400)`, `NewsQA (1,500)`, `ViMQA (1,650)`, `ViQuAD (1,149)` — tổng `6,699` câu. **Tuyệt đối không nhìn nhãn hay chấm điểm `test` trước Bước 3 (Freeze Gate); chỉ chấm đúng 1 lần ở Bước 4B.**
- **Chống quá khớp (5-fold Nested CV):** Mọi lựa chọn thiết kế (*best prompt*, kích thước pool, ngưỡng dừng `τ`, giá dừng `p`, siêu tham số) phải chọn hoàn toàn bên trong **inner fold**, chấm out-of-fold ở **outer fold**.
- **Thước đo bắt buộc:** `F1`, `EM`, **paired cluster bootstrap 95% CI** theo `group` (bài đọc), `Calls/câu`, `Token vào/ra`, `Độ trễ thực (s/câu)`.
- **Kiểm soát lối tắt ViMQA:** 46% ViMQA là câu đúng/sai và 78% trong đó có nhãn `"đúng"`. Mọi bảng kết quả của ViMQA bắt buộc báo cáo song song **`All`** và lát cắt **`Non-Yes/No`**.
- **Các mục đã cắt bỏ (để không phí GPU / tránh nhiễu thí nghiệm):**
  - Bỏ sinh `24 call KG-LLM` (~161k calls) và `Mixtral-8x7B` (~80k calls, lỗi cắt ngữ cảnh trên L4 / lệch hạ tầng A100) trên toàn bộ 6,699 câu `test` → chuyển sang **B-Lite**.
  - Bỏ `M1b` (tắt lẻ 1/9 biến của `SPECS["upgraded"]`), bỏ `M4d KGSensor` (đồ thị thực thể phẳng đã thất bại 3 lần), bỏ `Static Router không fallback (0%)`, và bỏ đo `concurrent VRAM` OOM trên 1 GPU.

---

## 3. Kế hoạch Thực nghiệm Chi tiết (Bước 0 → Bước 4)

### Bước 0 — Chuẩn hóa nền & Vá mã nguồn (Local nhẹ)
1. **Audit dữ liệu nhanh:** Kiểm tra số lượng thiếu/rỗng trên `data/llm_answers/paper_models/validation/<task>/agent_answers.parquet`, ghép `large_llm_answers.parquet` (`Qwen3.5-9B`), chuẩn hóa yes/no ViMQA (`normalize_vi_yes_no`), gắn cờ `is_yesno`.
2. **Vá 3 điểm mã nguồn:**
   - `improved/agentrouter_train/routing_utils.py`: thêm hỗ trợ bảng chi phí độ trễ cho 4 model lớn (`qwen2p5_7b`, `llama3_8b`, `mixtral_8x7b`, `gpt_oss_20b`), nạp được từ `telemetry_large4.json` của Bước 1.
   - `upgrades/continual/ContinualLearning/data_loader.py`: bổ sung loader cho `paper_models/validation/` và sửa view NewsQA từ `"cut"` → `"full"`.
   - `upgrades/continual/ContinualLearning/reward.py`: thay `kg_grounding_score` lỗi (chấm cứng yes/no `0.80`, chấm `0.90` cho thực thể nhiễu, thiếu `"đúng"/"không"`) bằng **Consensus-Calibrated Proxy Reward** từ độ đồng thuận `MBR F1` / biên độ tự tin `Scorer`, tách riêng xử lý yes/no EN/VI.
3. **Smoke test:** Chạy toàn bộ script Gói E1–E5 với `--limit 10` (10 câu/bộ) trên local để xác nhận 0 lỗi, 0 rò rỉ trước khi đẩy Kaggle.

---

### Bước 1 — Đo Telemetry tốc độ & VRAM thật (Colab Pro L4 — GPU ngắn)
- **Mẫu đo:** 50 câu phân tầng/bộ (= 200 câu), chạy **tuần tự từng model** trên cùng 1 GPU L4 24GB (giải phóng 100% VRAM giữa các model) dùng `improved/scripts/colab_vllm_runner.py`.
- **Thu thập:** `latency (s/câu)` tách theo ngôn ngữ (EN/VI) và prompt (`raw`, `cot`, `react_reflect`, `summary`), `prompt_tokens`, `completion_tokens`, `peak_VRAM` (báo cáo cả `max VRAM` cho batch và `sum VRAM` ước tính cho triển khai online đồng trú).
- **Đầu ra:** `telemetry_large4.json` → nạp vào vẽ đường cong Pareto (Gói E2b) và `routing_utils.py`.
- *(Bước 2 có thể chạy trước bằng proxy token/tỉ lệ rồi ghép `telemetry_large4.json` vào vẽ Pareto sau trong vài giây.)*

---

### Bước 2 — Thực nghiệm toàn diện 2 Trục trên `validation` (5 gói độc lập)

#### TRỤC 1 — Dọn sạch nền & Tối ưu hệ thống
- **Gói E1a — Cô lập `Zero-LLM KG`:**
  - So trực tiếp `SPECS["original_fixed"]` (24 call KG-LLM) vs `SPECS["formula_fixed"]` (0 call KG-LLM, có sẵn trong `improved/agentrouter_train/fast_router.py`) trên 4 bộ (3 seeds × 5 folds).
  - *Mục tiêu:* ΔF1 ≈ 0 (95% CI chứa 0) → chứng minh sạch 24 call KG-LLM = vô ích.
- **Gói E1b — Cổng tỉa `Mixtral` & Pool `Best-Prompt-per-Backbone`:**
  - So trên cùng `Answer Scorer` và `Best Single Agent` (Nested CV): `4×6 (24)` vs `3×6 (18, bỏ Mixtral)` vs `3×2` vs `3×1 best-prompt` vs `4 raw` cũ (so cả chọn prompt trong inner-fold lẫn bộ 2 prompt cố định toàn cục).
  - *Cổng quyết định:* Nếu bỏ Mixtral có 95% CI không giảm rõ → chốt vận hành trên **3 model vLLM**.
- **Gói E2 — Nâng cấp `Answer Scorer`, Dừng sớm & Mở rộng `+ Qwen3.5-9B`:**
  - **E2a (Aggregator):** Trên pool chốt, so `Majority Vote`, `One-Weight-Per-Agent`, `MBR F1 (0-train)`, `MSE Answer Scorer` (`improved/agentrouter_train/answer_scorer.py`) vs **`Listwise Answer Scorer`** (LambdaRank/softmax theo câu hỏi + tương tác `backbone × cấu trúc` + tỷ lệ bao hàm span, chính quy hóa mạnh, Nested CV).
  - **E2b (Dừng sớm & Thứ tự gọi):** So **Mạnh trước (`20B → 7B/8B`)** vs **Nhanh trước (`7B → 20B/8B`)** kết hợp **Learned Stopping** (`{STOP, ASK}`, `k=1..`, quét giá `p`) vs **Agreement Cascade** (0-train, `k_init=2`, quét ngưỡng `τ`). Dựng đường cong **Pareto F1 – Độ trễ thực (s/câu)** và kiểm tra xem nhánh `Nhanh trước` có tụt F1 nặng ở `k=1` không (căn cứ quyết định có cần chạy bù `logprobs` trên `val` không).
  - **E2c (Plug-and-Play `+ Qwen3.5-9B`, 0 GPU):** Cắm `large_llm_answers.parquet` (`Qwen3.5-9B`) vào pool cùng `gpt-oss-20b` (+ `Qwen2.5-7B`) → so trực tiếp với `Qwen3.5-9B (1 call)` và `gpt-oss-20b (1 call)` trên đủ 4 bộ (`All` + ViMQA `Non-Yes/No`).

#### TRỤC 2 — Kiểm chứng 3 giả thuyết lõi (100% CPU, 0 GPU)
- **Gói E3 — H1: Cô lập `Paragraph-Entity Graph` & Cầu nối 2-hop ở ca mù mờ:**
  - **H1a (Thượng nguồn — `evidence.py`):** Trên HotpotQA & ViMQA, cô lập 3 biến thể cùng ngân sách ký tự: `TF-IDF thuần` vs `TF-IDF + thưởng khớp tiêu đề in_question (0 cạnh)` vs `Full Paragraph-Entity PPR`. Đo `evidence_kept` / gold-paragraph recall và đóng góp vào `Answer Scorer`.
  - **H1b (Hạ nguồn — `Bridge-Path` trong `Answer Scorer`):** Bổ sung đặc trưng cầu nối 2-hop trên đồ thị đoạn văn–thực thể (khoảng cách từ đoạn chứa thực thể câu hỏi → đoạn chứa ứng viên, chênh lệch điểm PPR giữa ứng viên cạnh tranh, cờ 2-hop bridge). So `Scorer thường` vs `Scorer + Bridge-Path` trên **toàn tập** VÀ **riêng lát cắt mù mờ / nơi 2 model đầu bất đồng**.
- **Gói E4 — H2: Agent Routing theo câu hỏi trên Luồng trộn `Mixed-EN / Mixed-VI`:**
  - Tạo 2 luồng không gắn nhãn miền: `Mixed-EN (HotpotQA 700 + NewsQA 510)` và `Mixed-VI (ViMQA 698 + ViQuAD 700)`.
  - **Triệt shortcut `n_paras`:** Chuẩn hóa chia đoạn / dựng **Sentence–Entity Graph** đồng nhất cho cả 4 bộ và **cấm tuyệt đối** đặc trưng đếm số đoạn / độ dài context thô trong router đồ thị (chỉ dùng đặc trưng topology bất biến quy mô: độ phân tán thực thể câu hỏi, mật độ cầu nối 2-hop, khoảng cách/entropy PPR top-1 vs top-2).
  - **H2a (First-Agent Routing):** So 5 đối thủ qua Nested CV: `Static 20B-first`, `Static 7B-first`, `Text-only Router`, `Normalized Graph-Topology Router`, `Text + Graph Router` *(kèm 1 dòng chẩn đoán `Format-only` để xác nhận đã triệt shortcut)*.
  - **H2b (State-Conditioned Partner Routing ở bước 2):** So `Fixed Cascade Order` vs `Partner Router` chọn `{STOP, Llama-8B, gpt-oss-20b}` trên `Mixed-EN/VI` và từng bộ lẻ (Nested CV; chỉ giữ nếu 95% CI > 0).
- **Gói E5 — H3: Học thích nghi trực tuyến (`Continual`):**
  - Chạy pool 3 model vLLM trên 3 kịch bản: **C1** (đổi/xen kẽ miền đảo ngôi `HotpotQA ↔ NewsQA`, `ViMQA ↔ ViQuAD`), **C2** (Cold-Start tiêm `Qwen3.5-9B` và/hoặc `gpt-oss-20b`), **C3** (Dropout có fallback & suy giảm âm thầm).
  - Đối đầu 4 phương pháp (Oracle & Label-Free đã vá, quét `ε-Audit ∈ {0, 0.10, 0.15}`): `Static (có fallback)` vs `Global-Only Beta Bandit (0 KG)` vs `Flat Online Text/LinUCB` vs `KG-Abstract Beta (11 motif)`.

---

### Bước 3 — Cổng Khóa Cấu hình (Freeze Gate)
- Tổng hợp kết quả thật từ Bước 1 + Bước 2 (Gói E1–E5), đóng băng `frozen_large4_config.json`:
  - Khóa pool 3 model vLLM × 2–3 prompt, `Aggregator` thắng, thứ tự gọi & ngưỡng dừng.
  - Chốt các thành phần Trục 2 đạt cổng (95% CI > 0) để đưa sang kiểm chứng trên `test`.
  - Quyết định có cần chạy tùy chọn bù `logprobs` trên `val` (~7.8k calls) hay không.
- **Cấm chỉnh sửa bất kỳ tham số nào sau cổng này.**

---

### Bước 4 — Đánh giá xác nhận đúng 1 lần trên Tập `test` (`6,699` câu — Phương án B-Lite)
- **4A (Sinh cache đáp án — Colab Pro L4 24GB):** Chỉ sinh **3 model vLLM × 2–3 prompt đã khóa, `phases=answers` (0 call KG-LLM, bỏ Mixtral, bật sẵn `logprobs=5` miễn phí)** trên `6,699` câu (~40k–60k calls, tiết kiệm >80% GPU so với 321k calls). Chỉ kiểm đếm đủ dòng, không chấm điểm.
- **4B (Chấm xác nhận 1 lần — Kaggle CPU + T4 10 phút cho baseline `formula_fixed`):** Chấm đồng thời tất cả baseline (`Best Single`, `Majority Vote`, `AgentRouter Zero-LLM`, `Qwen3.5-9B` đã có sẵn cache) + Hệ thống chốt + các nhánh Trục 2 đạt cổng trên đủ `6,699` câu `test` (kèm 95% CI, độ trễ thật & ViMQA `Non-Yes/No`).

---

## 4. Tổng quan Phân bổ Hạ tầng (Local / Kaggle CPU / Kaggle T4 / Colab L4)

> **Lưu ý phần cứng quan trọng:** `openai/gpt-oss-20b` (native MXFP4 + `bfloat16`) và `Qwen2.5-7B`/`Llama-3-8B` (`bfloat16` ~15–16 GB) chạy chuẩn trên **Colab Pro L4 (24GB, sm_89)** — **không tương thích với Kaggle T4 (15GB, sm_75)**. Vì vậy:
> - **Kaggle CPU:** Chạy gần như toàn bộ Bước 2 (cả Trục 1 lẫn Trục 2) và Bước 4B chấm `test`.
> - **Kaggle GPU T4:** Chỉ dùng ~5–10 phút để train PyG `RouterGNN` + embedding (<2 GB VRAM) ở Gói E1a và baseline `formula_fixed` ở Bước 4B.
> - **Colab Pro L4 (24GB):** Chỉ dùng đúng 2 lần chạy LLM thực (Bước 1 Telemetry ~20 phút và Bước 4A sinh `test` B-Lite ~2–3.5 giờ).

| Thứ tự | Bước / Gói | Nơi chạy | Thời gian ước tính | Trạng thái (28/12) | Đầu ra chính |
| :-: | :--- | :--- | :---: | :---: | :--- |
| **1** | **Bước 0:** Audit + vá 3 file + script E1–E5 + smoke test (`--limit 10`) | **Local** (nhẹ) | ~15–20 phút code | **ĐÃ XONG** | `upgrades/large4/` đã đẩy & chạy sạch |
| **2a** | **Kernel CPU #1:** Gói **E1b + E2** (Tỉa Mixtral, Best-Prompt, Scorer, Stopping, `+9B`) | **Kaggle CPU** *(song song)* | ~20–40 phút | **ĐÃ XONG** | `results/large_model/two_axis/e1b_e2/out/` |
| **2b** | **Kernel CPU #2:** Gói **E3 + E4** (H1a PPR, H1b Bridge-Path, H2 `Mixed-EN/VI`) | **Kaggle CPU** *(song song)* | ~15–30 phút | **ĐÃ XONG** | `results/large_model/two_axis/e3_e4/out/` |
| **2c** | **Kernel CPU #3:** Gói **E5** (H3 Continual `C1/C2/C3` + `ε-Audit`) | **Kaggle CPU** *(song song)* | ~10–20 phút | **ĐÃ XONG** | `results/large_model/two_axis/e5/out/` |
| **2d** | **Kernel GPU T4 #1:** Gói **E1a** (`original_fixed` vs `formula_fixed` PyG GNN) | **Kaggle GPU T4** *(<2GB VRAM)* | ~5–10 phút | **ĐÃ XONG** | `results/large_model/two_axis/e1a/out/` |
| **3** | **Bước 1:** Telemetry 50 câu/bộ × 3 model vLLM tuần tự | **Colab Pro L4 (24GB)** | ~15–25 phút | **ĐÃ XONG** | `telemetry_large4.json`, `e1b_e2_pareto_real.json` |
| **4** | **Bước 3: FREEZE GATE** — Chốt cấu hình cuối | **Thảo luận nhóm** | — | **ĐÃ XONG** | `frozen_large4_config.json` |
| **5a** | **Bước 4A:** Sinh tập `test` B-Lite (3 vLLM × 3 prompt, 0 KG-LLM, `logprobs=5`) | **Colab Pro L4 (24GB)** | ~3–4.8 giờ | **ĐÃ XONG** | `data/llm_answers/paper_models/test/*/agent_answers.parquet` (`60,291` dòng) |
| **5b** | **Bước 4B:** Chấm xác nhận 1 lần trên `6,699` câu `test` | **Kaggle CPU + T4** | ~1.5 giờ CPU + 10p T4 | **ĐÃ XONG** | `test_final_report.md`, `test_final_results.json` |
| **6** | **Báo cáo nháp & phân tích kết quả** (theo khung 5 phần `ditmeAgentRouter`) | **Local / Docs** | — | **ĐÃ LƯU NHÁP** | `Docs/draft_report_large4.md` *(chưa sửa câu chữ cuối)* |

---

## 5. Prompt mẫu cho Session Thực thi (Bước 0 → Hết Bước 2 + Chuẩn bị Bước 1)

```markdown
Bạn đang thực thi kế hoạch thực nghiệm 2 Trục cho đề tài **LM01** (*Integrating LLM and KG in Agent Routing for Collaborative QA*) trên **squad 4 model lớn** (`qwen2p5_7b`, `llama3_8b`, `mixtral_8x7b`, `gpt_oss_20b`) theo tài liệu `Docs/experiment_plan_large4.md` và `Docs/plan_large4_2axes.html`.

## 1. Tài liệu & hạ tầng cần kiểm tra nhanh đầu session
- Đọc `SESSION_HANDOFF.md` và `Docs/experiment_plan_large4.md`.
- Dữ liệu `validation` 4 model lớn đã có sẵn tại `data/llm_answers/paper_models/validation/{hotpotqa,newsqa,vimqa,viquad}/{agent_answers.parquet, kg_links.parquet, folds.csv}` (`700 / 510 / 698 / 700` = 2,608 câu).
- Dữ liệu `Qwen3.5-9B` đã có sẵn tại `data/llm_answers/{validation,test}/{hotpotqa,newsqa,vimqa,viquad}/large_llm_answers.parquet`.
- Mẫu chạy Kaggle CPU: clone commit đã push của repo + chạy `improved/scripts/get_questions.py --split validation` + chạy script gói thực nghiệm và xuất `results.json` + `report.md`.

## 2. Ràng buộc cứng
1. **Local máy tính:** Chỉ sửa code, chạy kiểm tra/smoke-test vài giây (`--limit 10`), và lệnh git/kaggle. **KHÔNG chạy training/CV CPU nặng trên local** — đẩy toàn bộ sang Kaggle CPU.
2. **Chống rò rỉ:** Chỉ làm việc trên `validation` (`folds.csv`). **KHÔNG nhìn nhãn hay chấm điểm tập `test`.** Dùng **5-fold Nested CV** cho mọi lựa chọn thiết kế (best prompt, ngưỡng dừng, siêu tham số).
3. **Thống kê bắt buộc:** `F1`, `EM`, **paired cluster bootstrap 95% CI** theo `group`. Riêng **ViMQA bắt buộc tách song song `All` và `Non-Yes/No`**.
4. **Quyền GPU & Git:** Kaggle CPU kernels chạy tự do không cần hỏi. Các lượt **GPU LLM Colab L4** (Bước 1 & Bước 4A) **CHỈ chuẩn bị sẵn script/notebook, KHÔNG tự chạy**. Riêng **Kaggle GPU T4 ngắn (~5–10p) cho GNN Gói E1a**: hỏi xác nhận ngắn trước khi đẩy. Không đưa thông tin cá nhân/token vào repo công khai, không rewrite git history.

## 3. Sự thật mã nguồn ĐÃ KIỂM CHỨNG
- Độ lệch `Best Agent` trên ViMQA/ViQuAD ở `results/large_model/02_original_code_results.md` (Bảng 1 vs Bảng 5) là OOF vs in-sample, không phải bug.
- `SPECS["formula_fixed"]` đã có sẵn trong `improved/agentrouter_train/fast_router.py` để cô lập `Zero-LLM KG` so với `original_fixed`.
- `DEFAULT_BACKBONE_LATENCY_MIN` trong `improved/agentrouter_train/routing_utils.py` mới có 4 model nhỏ.
- `upgrades/continual/ContinualLearning/reward.py` thiếu `"đúng"/"không"`, chấm cứng yes/no `0.80` và chấm `0.90` cho thực thể nhiễu; `data_loader.py` đang để NewsQA view `"cut"` thay vì `"full"`.

## 4. Nhiệm vụ của session này (Bước 0 → Hết Bước 2 + chuẩn bị Bước 1)
1. **Bước 0 (Local):** Audit nhanh dữ liệu + vá 3 file (`routing_utils.py`, `continual/data_loader.py`, `continual/reward.py`) + viết bộ script modular cho 5 gói **E1a, E1b, E2 (E2a/E2b/E2c), E3 (H1a/H1b), E4 (H2a/H2b), E5 (H3)** đúng như `Docs/experiment_plan_large4.md` + chạy smoke test `--limit 10` rồi commit/push để Kaggle clone.
2. **Bước 2 (Kaggle):** Đẩy chạy song song 3 Kaggle CPU kernels (**#1: E1b+E2**, **#2: E3+E4**, **#3: E5**) và 1 Kaggle T4 kernel ngắn (**E1a: `original_fixed` vs `formula_fixed`**, hỏi xác nhận nhanh trước khi chạy GPU).
3. **Chuẩn bị sẵn Bước 1 (KHÔNG tự chạy):** Chuẩn bị sẵn script/notebook gọn dựa trên `improved/scripts/colab_vllm_runner.py` để đo Telemetry tuần tự 50 câu/bộ × 3 model vLLM trên Colab Pro L4 (24GB) ra `telemetry_large4.json`.

## 5. Điểm dừng & Bàn giao
- Kéo toàn bộ output (`results.json`, `report.md`) từ Kaggle về và tổng hợp 1 bảng kết quả đầy đủ (95% CI, ViMQA `Non-Yes/No`, trạng thái ĐẠT/TRƯỢT từng cổng H1/H2/H3 và đề xuất cấu hình khóa).
- **DỪNG LẠI TRƯỚC BƯỚC 3 (Freeze Gate) VÀ BƯỚC 1/4A (GPU L4)** để duyệt cấu hình chốt và duyệt chạy GPU.
```
