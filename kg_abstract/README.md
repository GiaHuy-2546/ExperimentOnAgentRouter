# `kg_abstract` — Tầng Trừu tượng Motif & Bộ nhớ Cạnh Beta cho AgentRouter

Thư mục này chứa **2 thành phần lõi dùng chung** cho cả **pipeline AgentRouter chuẩn (offline / Web UI)** lẫn **nhánh Học liên tục (`ContinualLearning/`)**.

---

## 1. Động lực thiết kế
Trong AgentRouter gốc (ACL 2026), các cạnh năng lực của tác tử chỉ nối vào **thực thể bề mặt thô** (ví dụ `"Gay Lawrence"`, `"Inception"`). Kiểm tra thực nghiệm trên tập HotpotQA của repo cho thấy:
* Tập Train có `11,137` thực thể bề mặt; tập Test có `2,396` thực thể bề mặt → chỉ **14.0%** (`335 / 2,396`) từng xuất hiện trong Train (**86.0% là thực thể mới hoàn toàn**).
* Khi nâng cấp cạnh năng lực lên **Tầng trừu tượng (`Entity-Type` + `Structural Motif`)**, độ phủ giữa Train và Test đạt **100.0% (`11 / 11` nút)** — cho phép chuyển giao tri thức qua thực thể mới và miền dữ liệu mới mà không cần gọi thêm LLM.

> **Lưu ý kiến trúc:** Thực thể thật (`manages`) vẫn được giữ nguyên trong đồ thị cục bộ của từng câu hỏi để hiểu cấu trúc và kiểm tra grounding; tầng trừu tượng chỉ là nơi **tích lũy trọng số năng lực dài hạn** xuyên suốt giữa các câu hỏi.

---

## 2. Các module đã triển khai

### `motifs.py` — Trích xuất Tầng Trừu tượng (0 lần gọi LLM)
Tự động trích xuất vector trọng số chuẩn hóa $w_c$ trên **11 nút trừu tượng cố định** trực tiếp từ file đồ thị JSON (`data/hotpotqa_*_json/*.graph.json`) hoặc từ `graph_build.builders.build_graph_qa`:
* **6 nút Loại thực thể (`ENTITY_TYPE_NODES`):** `TYPE::PERSON`, `TYPE::ORG`, `TYPE::LOC`, `TYPE::DATE`, `TYPE::NUM`, `TYPE::WORK` *(đồng bộ với `_COARSE_TYPE_MAP` trong `graph_build/pyg_utils.py`)*.
* **5 nút Motif cấu trúc (`STRUCTURAL_MOTIF_NODES`):**
  * `MOTIF::1-hop-lookup` — truy vấn trực tiếp không có cầu nối 2-hop.
  * `MOTIF::2-hop-bridge` — tồn tại thực thể ở `hop_dist == 2` qua nút `REL`.
  * `MOTIF::entity-comparison` — câu hỏi so sánh (phủ 22.4% HotpotQA).
  * `MOTIF::numeric-aggregation` — câu hỏi số học / thời gian / đếm (phủ 25.0%).
  * `MOTIF::high-distractor-subgraph` — đồ thị ngữ cảnh dày đặc nhiều thực thể nhiễu (`entity_num >= 135`, phủ 25.6%).

### `memory.py` — Bộ nhớ Cạnh Beta Phân tầng (`ContinualKGMemory`)
Lưu phân phối $\text{Beta}(\alpha_{a,c}, \beta_{a,c})$ trên từng cạnh `(tác tử a, nút trừu tượng c)` kèm nút gốc phân tầng `ROOT::GLOBAL`:
* **Chế độ Offline / Pipeline chung:** Dùng `warm_start_offline()` chạy 1 lượt duy nhất trên tập Train (< 0.1s trên CPU, không cần GPU), rồi dùng `select_top_k(..., explore=False)` độc lập hoặc trộn với `RouterGNN` đóng băng qua tham số `gnn_weight`.
* **Chế độ Online / Học liên tục:**
  * Chấm điểm có nhận thức độ không chắc chắn (**UCB** hoặc **Thompson Sampling**):
    $$\text{score}(a \mid q, G_t) = \hat{\mu}(a \mid q, G_t) + \gamma \cdot \sigma(a \mid G_t)$$
  * Cập nhật cạnh có hệ số suy giảm (**Discounted Beta Update** với $\lambda \in (0, 1]$):
    $$\alpha_{a,c} \leftarrow \lambda \alpha_{a,c} + w_c r_t, \qquad \beta_{a,c} \leftarrow \lambda \beta_{a,c} + w_c (1 - r_t)$$
  * Thêm tác tử mới tại thời điểm test không cần train lại GNN: `register_agent(agent_id)`.

---

## 3. Ví dụ sử dụng nhanh
```python
from kg_abstract import ContinualKGMemory, extract_motifs_and_types

motifs = extract_motifs_and_types(graph_json)
mem = ContinualKGMemory(agent_ids, decay=0.95, gamma=0.35, global_weight=0.35)
mem.warm_start_offline(train_records)

top3 = mem.select_top_k(motifs["active_nodes"], k=3, explore=True)
mem.update(top3[0][0], motifs["active_nodes"], reward=f1_val)
```
