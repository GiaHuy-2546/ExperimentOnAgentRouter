# Session 1 Deep Diagnostics — Empirical Foundation for Phase 2

Tài liệu ghi lại các phân tích sâu chạy trực tiếp trên kết quả thực nghiệm thật của Session 1 (`lmcu000/agentrouter-baseline-s1`, 3 seeds `42/43/44`) tại `kaggle_datasets/baseline_s1_outputs/baseline_outputs_{hotpotqa,newsqa}.zip`.

---

## 1. Phân bố phong độ Backbone theo từng split (`train` / `val` / `test`)

### HotpotQA (`500` train / `100` val / `100` test)
- **Train F1 (%):** `phi3p5_mini` **54.69** > `llama3p2_3b` 53.12 > `qwen2p5_3b` 52.03 > `gemma2_2b` 50.24
- **Val F1 (%):** `phi3p5_mini` **54.71** > `qwen2p5_3b` 51.77 > `llama3p2_3b` 51.16 > `gemma2_2b` 44.37
- **Test F1 (%):** `llama3p2_3b` **53.62** > `phi3p5_mini` 48.74 > `qwen2p5_3b` 48.50 > `gemma2_2b` 47.74
- **Test Role F1 (%):** `react_reflect` 51.57 > `cot` 50.61 > `raw` 50.55 > `sc` 49.17 > `summary` 49.00 > `mad` **47.00**

### NewsQA (`377` train / `65` val / `68` test)
- **Train F1 (%):** `phi3p5_mini` **57.19** > `qwen2p5_3b` 56.75 > `llama3p2_3b` 54.94 > `gemma2_2b` 52.74
- **Val F1 (%):** `qwen2p5_3b` **58.13** > `phi3p5_mini` 56.25 > `llama3p2_3b` 51.99 > `gemma2_2b` 51.63
- **Test F1 (%):** `phi3p5_mini` **62.77** > `qwen2p5_3b` 60.28 > `gemma2_2b` 54.05 > `llama3p2_3b` 50.89
- **Test Role F1 (%):** `cot` 58.60 > `raw` 58.00 > `sc` 56.93 > `mad` 56.72 > `summary` 55.96 > `react_reflect` 55.78

---

## 2. Chẩn đoán 4 nguyên nhân gốc khiến Baseline dưới sức

### 2.1. Router bị "mù câu hỏi" & sụp đổ về 1 backbone tĩnh (Static Single-Backbone Collapse)
- Độ lệch chuẩn trung bình của xác suất mỗi agent qua các câu hỏi test cực nhỏ:
  - **HotpotQA:** `avg_cross_q_std = 0.01175`, entropy `2.865` (max `3.178`).
  - **NewsQA:** `avg_cross_q_std = 0.01330`, entropy `2.923` (max `3.178`).
- **Top-5 agent trung bình trên HotpotQA đều thuộc đúng 1 backbone (`phi3p5_mini`):**
  `phi3p5_mini:react_reflect (0.1219)`, `phi3p5_mini:raw (0.0944)`, `phi3p5_mini:cot (0.0921)`, `phi3p5_mini:sc (0.0835)`, `phi3p5_mini:mad (0.0789)` (~55% tổng trọng số vào riêng `phi3p5_mini`).
- **Top-3 agent trung bình trên NewsQA đều thuộc đúng 1 backbone (`qwen2p5_3b`):**
  `qwen2p5_3b:cot (0.0757)`, `qwen2p5_3b:summary (0.0744)`, `qwen2p5_3b:raw (0.0744)`.
- **Kiểm chứng đối chiếu:** Một trọng số cố định không dùng GNN (`Static Train-F1 Prior`, $\tau=0.05$) đạt chính xác `51.96%` F1 trên HotpotQA — khớp đúng với Baseline AgentRouter seed 42 (`51.96%`), khẳng định Baseline chỉ đang học một thứ hạng tĩnh dễ sụp đổ khi `val` và `test` đảo thứ tự backbone.

### 2.2. Ô nhiễm tín hiệu huấn luyện từ các câu hỏi không phân hóa (Zero-Signal Dilution)
| Dataset (Train) | Tổng mẫu | Cả 24 agent sai (`F1=0`) | Cả 24 agent đúng (`F1=1`) | **Tỷ lệ 0 tín hiệu (nhãn đều `1/24`)** | Phân hóa thấp (`Δ<0.2`) | **Câu hỏi có bất đồng thực sự** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HotpotQA** | 500 | 112 (22.4%) | 95 (19.0%) | **41.4%** | 20 (4.0%) | **273 (54.6%)** |
| **NewsQA** | 377 | 44 (11.7%) | 66 (17.5%) | **29.2%** | 41 (10.9%) | **226 (59.9%)** |

Trên nhóm câu hỏi có bất đồng, cả 4 backbone đều có rất nhiều câu dẫn đầu riêng (HotpotQA: `qwen` 127, `llama` 68, `phi` 43, `gemma` 35; NewsQA: `qwen` 95, `llama` 60, `phi` 50, `gemma` 21). Việc huấn luyện đều trên 30–41% câu 0-tín-hiệu liên tục kéo Router về phân phối đồng đều.

### 2.3. Bất cân xứng Chi phí vs Đóng góp Oracle của 4 Backbone
| Cấu hình pool | HotpotQA Oracle F1 (%) | NewsQA Oracle F1 (%) | Ghi chú chi phí thực đo (NewsQA Phase 2) |
| :--- | :---: | :---: | :--- |
| Đầy đủ 24 agents (4 backbone × 6 roles) | **73.59** | **74.89** | Tổng `78.7 phút` (`Gemma 2`: **47.8p = 60.7%**, `Phi`: 16.4p, `Llama`: 7.9p, `Qwen`: 6.6p) |
| **Loại bỏ hoàn toàn `gemma2_2b` (18 agents)** | **73.59 (-0.00)** | **74.07 (-0.82)** | Tiết kiệm **60.7% thời gian suy luận thực tế** mà gần như không mất trần Oracle |
| 4 agents đa dạng backbone (`raw` × 4) | 68.76 | 72.46 | Chỉ 1/6 số lượng agent |
| 4 agents đa dạng backbone (`cot` × 4) | 68.68 | 72.94 | Tiệm cận sát trần 24 agents trên NewsQA (`-1.95 F1`) |

### 2.4. Khả năng cứu lỗi trên tập Test & Kiểm chứng nhanh MBR Consensus (0 train, 0 LLM calls)
- **Tỷ lệ lỗi cứu được ngay trên kho cache Session 1 (không cần đổi prompt Phase 2):**
  - HotpotQA (`61/100` câu EM=0): `17` câu cả 24 agent F1=0, còn lại **`44/61` câu (72.1%) cứu được hoàn toàn nhờ cải tiến Router/Aggregation**.
  - NewsQA (`33/68` câu EM=0): `10` câu cả 24 agent F1=0, còn lại **`23/33` câu (69.7%) cứu được hoàn toàn**.
- **Thử nghiệm nhanh Expected-F1 MBR trên đúng trọng số Baseline:**
  - **NewsQA (3 seeds):** Exact Vote `65.28 ± 0.24` → Expected-F1 MBR **`66.24 ± 0.00` (+0.96 F1)** miễn phí.
  - **Cảnh báo quan trọng:** Trên Majority Vote không trọng số của NewsQA, MBR thuần bị tụt (`66.36 → 62.84`) do các agent yếu sinh câu dài dòng dễ trùng từ → thiết kế Phase 2 bắt buộc dùng **Filtered Hybrid MBR** (chỉ gộp trên tập đã lọc/cân trọng số bởi Router + ưu tiên ngắn gọn khi hòa điểm).
