# Báo cáo Thực nghiệm Tổng hợp 4 Bộ dữ liệu — Track #3 (`ContinualLearning`)

**Tổng dữ liệu:** `2,608` câu hỏi (`HotpotQA` 700 · `NewsQA` 510 · `ViMQA` 698 · `ViQuAD` 700), **24 tác tử cơ bản** (+ **Arcee-VyLinh 3B** trên ViMQA).  
**Đánh giá:** 5 seeds `[42, 123, 2024, 7, 99]` (`mean ± std`), chia theo `group` chống lộ bài đọc, chuẩn hóa đúng/sai tiếng Việt trên ViMQA.

---

## 1. Stress Test 3A — Chuyển giao Liên miền & Liên ngôn ngữ (`HotpotQA → NewsQA → ViMQA → ViQuAD`)

Khởi tạo **chỉ trên HotpotQA (500 câu)**, sau đó cho chạy tuần tự qua 3 miền chưa gặp (`NewsQA` → `ViMQA` → `ViQuAD`, tổng 1,908 câu), cuối cùng kiểm tra lại trên `HotpotQA Test` để đo **Forgetting**.

| Phương pháp | Hotpot (Trước) | NewsQA (EN) | ViMQA (VI) | ViQuAD (VI) | **TB 3 miền mới** | Hotpot (Sau) | Forgetting ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Static AgentRouter (HotpotQA only) | 69.01 ± 0.00% | 59.04 ± 0.00% | 60.67 ± 0.00% | 67.62 ± 0.00% | **62.44 ± 0.00%** | 69.01 ± 0.00% | +0.00% |
| 2. Online SGD Router | 69.86 ± 0.00% | 54.83 ± 0.51% | 62.23 ± 1.74% | 67.75 ± 0.26% | **61.60 ± 0.69%** | 66.82 ± 1.02% | +3.04% |
| 3. Flat LinUCB (Text-Only, No KG) | 70.62 ± 0.00% | 56.39 ± 0.39% | 61.39 ± 0.44% | 66.66 ± 0.60% | **61.48 ± 0.22%** | 67.41 ± 0.93% | +3.21% |
| 4. Track3 KG Memory (Zero-Shot Static) | 69.09 ± 0.00% | 58.82 ± 0.00% | 58.93 ± 0.00% | 66.38 ± 0.00% | **61.38 ± 0.00%** | 69.09 ± 0.00% | +0.00% |
| 5. Track3 KG Memory (Online Oracle, lambda=0.95) | 69.09 ± 0.00% | 55.89 ± 1.10% | 61.05 ± 1.07% | 67.49 ± 0.70% | **61.48 ± 0.43%** | 63.83 ± 1.76% | +5.26% |
| 6. Track3 KG Memory (Online Label-Free, 0 Labels) | 69.09 ± 0.00% | 58.60 ± 0.60% | 54.86 ± 11.85% | 63.86 ± 6.26% | **59.11 ± 6.21%** | 70.03 ± 1.52% | -0.94% |

## 2. Stress Test 3B — Tiêm Tác tử Chuyên biệt Tiếng Việt Mới (`Arcee-VyLinh 3B` trên ViMQA)

* Tác tử mạnh nhất trong 4 LLM gốc: `BACKBONE::qwen2p5_3b::AGENT::reason (70.58% F1)`  
* Tác tử mới được tiêm lúc test (0 train lại GNN): `BACKBONE::vylinh_3b::AGENT::reason (68.49% F1)`  
* Tập test ViMQA (chia theo `group`): `349` câu × 5 seeds

| Phương pháp | Cum F1 | Last-100 F1 | Số lần chọn VyLinh 3B |
| :--- | :---: | :---: | :---: |
| Static (4 Base LLMs, No VyLinh) | 70.05 ± 0.97% | 73.24 ± 1.55% | 0.0 ± 0.0 |
| Online SGD + VyLinh Injected | 67.56 ± 1.74% | 67.46 ± 2.44% | 1.4 ± 1.2 |
| Flat LinUCB + VyLinh Injected | 67.46 ± 1.64% | 68.38 ± 3.35% | 0.0 ± 0.0 |
| Track3 KG Memory + VyLinh (Oracle + 30 Probes) | 66.09 ± 1.87% | 65.12 ± 2.65% | 71.2 ± 45.6 |
| Track3 KG Memory + VyLinh (Label-Free, 0 Labels) | 65.20 ± 0.26% | 63.11 ± 4.28% | 3.6 ± 3.8 |

## 3. Stress Test 3C — Agent Dropout Quy mô lớn trên Luồng Hỗn hợp 4 Bộ (829 câu EN+VI, tắt Top-2 tại $t=414$)

* 2 tác tử bị tắt giữa luồng: `['BACKBONE::qwen2p5_3b::AGENT::raw', 'BACKBONE::qwen2p5_3b::AGENT::cot']`

| Phương pháp | Pre-Dropout F1 | **Post-Dropout F1** | Gọi nhầm agent chết ↓ | Thời gian phục hồi (câu) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Static AgentRouter (Frozen) | 63.48 ± 1.96% | **0.00 ± 0.00%** | 415.0 ± 0.0 | 415.0 ± 0.0 |
| Flat LinUCB (Text-Only, No KG) | 63.10 ± 0.70% | **47.77 ± 10.58%** | 93.6 ± 72.2 | 2.4 ± 3.5 |
| Track3 KG Memory (Oracle, lambda=0.92) | 62.92 ± 1.75% | **62.82 ± 2.53%** | 1.8 ± 1.3 | 0.6 ± 1.2 |
| Track3 KG Memory (Label-Free, lambda=0.92) | 63.32 ± 2.04% | **61.75 ± 1.72%** | 5.8 ± 1.3 | 6.2 ± 2.9 |
