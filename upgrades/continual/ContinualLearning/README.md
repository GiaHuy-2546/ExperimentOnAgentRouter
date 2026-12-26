# `ContinualLearning` — Track #3: Học Trực tuyến & Học Liên tục cho AgentRouter

Thư mục này triển khai đầy đủ kế hoạch **Track #3** (xem [track_3_handoff_online_and_continual_kg_routing.md](../track_3_handoff_online_and_continual_kg_routing.md)), xây dựng trực tiếp trên nền tầng trừu tượng và bộ nhớ Beta trong [`../kg_abstract/`](../kg_abstract/README.md).

Mục tiêu cốt lõi: **tách biệt suy luận cấu trúc (GNN đóng băng) khỏi bộ nhớ hiệu năng khả biến trên các cạnh KG trừu tượng**, giải quyết 4 điểm yếu của AgentRouter tĩnh:
1. Thêm tác tử mới lúc test (*Cold-Start Agent Injection*) **không cần train lại GNN**.
2. Thích nghi khi tác tử lỗi / suy giảm chất lượng (*Non-Stationary Agent Dropout*).
3. Chuyển giao qua thực thể chưa từng gặp (*Domain-Incremental Shift*).
4. Tránh hiện tượng quên thảm khốc (*Catastrophic Forgetting*) của Online SGD.

---

## 1. Cấu trúc module đã triển khai

| File | Vai trò |
| :--- | :--- |
| `onboarding.py` | Khởi tạo tác tử Cold-Start không cần train lại: **Inductive Text Prior** (chuyển prior theo độ tương đồng mô tả tác tử) + **Stratified Micro-Probe Calibration** (tập thăm dò 20–50 câu phân tầng đều qua toàn bộ 11 motif/type). |
| `reward.py` | Hỗ trợ đủ 2 chế độ phản hồi: **(1) Oracle F1/EM** và **(2) Label-Free Self-Supervised** không cần nhãn vàng (dựa trên *KG Grounding Confidence* + *Top-2 Consistency* khi độ không chắc chắn $\sigma$ cao). |
| `baselines.py` | 3 đường cơ sở đối chứng thuần Python (0 phụ thuộc thư viện nặng): **Static AgentRouter**, **Online SGD Router**, và **Flat Contextual Bandit (LinUCB)** chỉ dùng văn bản câu hỏi (không có KG). |
| `run_experiments.py` | Bộ benchmark đa seed (`5 seeds`) chạy toàn bộ **Benchmark Test thường**, **Stress Test 1 (Cold-Start)**, **Stress Test 2 (Dropout)** và **Ablation ($\lambda$, Micro-Probe)** trên 700 câu HotpotQA đã cache (0 lần gọi LLM). |
| `results/report.md` | Bảng kết quả Markdown chi tiết (`mean ± std` qua 5 seeds). |
| `results/summary.json` | Dữ liệu số liệu đầy đủ dạng JSON phục vụ vẽ biểu đồ & báo cáo. |

---

## 2. Cách tái hiện toàn bộ thí nghiệm (chạy local ~20 giây, 0 tốn API)
```powershell
.venv\Scripts\python.exe upgrades\continual\ContinualLearning\run_experiments.py
```
Kết quả tự động được ghi vào:
* `ContinualLearning/results/report.md`
* `ContinualLearning/results/summary.json`

---

## 3. Tóm tắt phát hiện chính
Xem chi tiết bảng số liệu đầy đủ tại [`results/report.md`](results/report.md):
* **Chịu lỗi Non-Stationary Dropout:** Khi 2 tác tử mạnh nhất ngừng hoạt động giữa luồng ($t=100$), Router tĩnh sập về `0% F1`, `Flat LinUCB` tụt mạnh và mất hàng chục câu mới phục hồi; trong khi `ContinualKGMemory` ($\lambda = 0.90$) phục hồi gần như tức thì — **kể cả ở chế độ Label-Free (0 nhãn vàng)** nhờ tín hiệu *KG Grounding*.
* **Cold-Start Agent Injection:** Tích hợp 4 tác tử chưa từng thấy mà không cần train lại GNN, vượt Static Router và Flat LinUCB về khả năng khám phá tác tử mới.
* **Ablation:** Lớp trừu tượng `kg_abstract` (100% độ phủ Train↔Test) vượt trội so với việc gắn bộ nhớ trực tiếp vào thực thể bề mặt thô (chỉ 14% độ phủ).
