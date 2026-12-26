# Báo cáo Thực nghiệm Track #3 — Học Liên tục trên Bộ nhớ KG Trừu tượng

**Bộ dữ liệu:** HotpotQA (500 train / 100 val / 100 test, 24 tác tử = 4 backbone × 6 chiến lược)  
**Số seed xáo trộn luồng câu hỏi:** 5 seeds `[42, 123, 2024, 7, 99]` (báo cáo `mean ± std`, 0 lần gọi lại LLM)

---

## 0. Đánh giá Tập Test Bình thường (100 câu HotpotQA, 5 seeds)

| Phương pháp | Top-1 F1 | Top-3 Vote F1 | Top-3 Vote EM |
| :--- | :---: | :---: | :---: |
| Static Baseline (Frozen) | 49.96 ± 0.00% | 48.96 ± 0.00% | 36.00 ± 0.00% |
| kg_abstract Memory (Offline Static) | 49.81 ± 0.00% | 48.96 ± 0.00% | 36.00 ± 0.00% |
| Track3 KG Memory Online (Oracle) | 50.42 ± 1.95% | 51.96 ± 1.16% | 39.40 ± 1.02% |
| Track3 KG Memory Online (Label-Free) | 48.33 ± 1.99% | 48.96 ± 0.00% | 36.00 ± 0.00% |

## 1. Stress Test 1 — Tiêm 4 Tác tử Cold-Start (Ẩn lúc train → Tiêm lúc test, 200 câu × 5 seeds)

| Phương pháp | Cum F1 | Last-50 F1 | Cum Regret ↓ | Số lần chọn tác tử mới (/200) |
| :--- | :---: | :---: | :---: | :---: |
| Static AgentRouter (Frozen) | 50.80 ± 0.00% | 46.70 ± 7.76% | 43.24 ± 0.00 | 0.0 ± 0.0 |
| Online SGD Router | 48.23 ± 1.30% | 44.19 ± 6.96% | 48.36 ± 2.61 | 57.8 ± 9.7 |
| Flat LinUCB (Text-Only, No KG) | 50.29 ± 1.43% | 47.13 ± 9.84% | 44.25 ± 2.86 | 4.0 ± 8.0 |
| Track3 KG Memory (Oracle + Micro-Probe) | 52.37 ± 1.52% | 49.20 ± 6.29% | 40.09 ± 3.04 | 146.4 ± 53.1 |
| Track3 KG Memory (Label-Free, 0 Gold Labels) | 51.90 ± 0.76% | 48.32 ± 9.00% | 41.03 ± 1.51 | 200.0 ± 0.0 |

## 2. Stress Test 2 — Sự cố Agent Dropout (Tắt 2 tác tử mạnh nhất tại $t=100$, 200 câu × 5 seeds)

| Phương pháp | Pre-Dropout F1 | **Post-Dropout F1** | Gọi nhầm agent chết (/100) ↓ | Thời gian phục hồi (câu) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Static AgentRouter (Frozen) | 53.72 ± 4.87% | **0.00 ± 0.00%** | 100.0 ± 0.0 | 100.0 ± 0.0 |
| Online SGD Router | 48.75 ± 5.09% | **48.40 ± 5.06%** | 2.8 ± 1.9 | 3.2 ± 2.8 |
| Flat LinUCB (Text-Only, No KG) | 49.94 ± 5.52% | **40.21 ± 8.01%** | 17.2 ± 8.4 | 19.0 ± 13.0 |
| Track3 KG Memory (Oracle, lambda=0.90) | 52.49 ± 3.40% | **49.42 ± 4.14%** | 2.2 ± 1.0 | 0.6 ± 1.2 |
| Track3 KG Memory (Label-Free, lambda=0.90) | 51.31 ± 4.94% | **46.85 ± 3.93%** | 8.0 ± 1.3 | 9.0 ± 3.0 |

## 3. Ablation Study (5 seeds)

### 3.1 Ảnh hưởng hệ số suy giảm $\lambda$ (Kịch bản Dropout)
| Hệ số suy giảm | Post-Dropout F1 | Gọi nhầm agent chết (/100) ↓ | Thời gian phục hồi (câu) ↓ |
| :--- | :---: | :---: | :---: |
| `lambda=1.00` | 49.50 ± 4.60% | 2.0 ± 1.5 | 0.4 ± 0.5 |
| `lambda=0.98` | 47.74 ± 7.01% | 4.4 ± 5.0 | 4.8 ± 5.5 |
| `lambda=0.95` | 49.06 ± 4.19% | 2.8 ± 2.0 | 1.8 ± 2.2 |
| `lambda=0.90` | 49.42 ± 4.14% | 2.2 ± 1.0 | 0.6 ± 1.2 |
| `lambda=0.85` | 50.21 ± 4.16% | 2.4 ± 1.2 | 2.0 ± 3.0 |

### 3.2 Ảnh hưởng số câu thăm dò Micro-Probe (Kịch bản Cold-Start)
| Số câu Probe | Cum F1 | Last-50 F1 | Số lần chọn tác tử mới (/200) |
| :--- | :---: | :---: | :---: |
| `probes=0` | 51.36 ± 0.99% | 49.46 ± 6.81% | 28.0 ± 18.3 |
| `probes=15` | 50.70 ± 2.00% | 45.46 ± 6.04% | 92.0 ± 53.0 |
| `probes=30` | 52.37 ± 1.52% | 49.20 ± 6.29% | 146.4 ± 53.1 |
| `probes=50` | 51.05 ± 0.88% | 46.90 ± 9.58% | 125.6 ± 48.1 |
