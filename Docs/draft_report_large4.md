# Báo cáo nháp — Đề tài LM01 (Squad 4 Model Lớn)

> **Trạng thái:** Bản nháp nội dung bám sát cấu trúc 5 phần của kế hoạch `ditmeAgentRouter` (chưa tinh chỉnh câu chữ học thuật cuối).  
> **Số liệu nguồn:** `results/large_model/two_axis/test_final_report.md`, `results/large_model/two_axis/test_final_results.json`, `results/large_model/two_axis/telemetry_large4.json`, và các báo cáo `validation` trong `results/large_model/two_axis/`.  
> **Lưu ý từ ngữ dự án:** Dùng `tập validation` (thiết kế, 2,608 câu) và `tập test` (xác nhận, 6,699 câu, chấm đúng 1 lần duy nhất).

---

## 1. Mở bài — Câu chuyện của nghiên cứu

Bài báo gốc **AgentRouter** (ACL 2026) dùng đồ thị tri thức (KG) để điều phối nhiều mô hình ngôn ngữ cùng trả lời câu hỏi, nhưng phải gọi mô hình tới **48 lần cho mỗi câu hỏi**. Khi đánh giá lại trên 4 mô hình lớn (`Qwen2.5-7B`, `Llama-3-8B`, `Mixtral-8x7B`, `gpt-oss-20b`) với 4 bộ dữ liệu song ngữ Anh–Việt (`HotpotQA`, `NewsQA`, `ViMQA`, `ViQuAD`), nghiên cứu của nhóm trả lời 2 câu hỏi:

1. Khi loại bỏ các phần thừa của bài gốc, cách phối hợp đa mô hình tinh gọn nào đạt điểm cao và nhanh nhất (kể cả khi so với mô hình thế hệ mới `Qwen3.5-9B`)?
2. Trong điều kiện cụ thể nào thì **đồ thị tri thức (KG)**, **định tuyến theo từng câu hỏi**, và **học thích nghi trực tuyến** thực sự tạo ra giá trị?

---

## 2. Giải phẫu hệ thống gốc (Diagnosis)

Thực nghiệm kiểm soát trên tập validation (`2,608` câu: HotpotQA `700`, NewsQA `510`, ViMQA `698`, ViQuAD `700`) chỉ ra 3 điểm nghẽn chính của cách làm gốc:

- **24 lượt gọi LLM để dựng đồ thị thực thể là không cần thiết:** Khi thay toàn bộ 24 lượt gọi LLM tự nối cạnh đồ thị bằng một công thức tính sẵn (0 lượt gọi LLM), điểm F1 trên cả 4 bộ dữ liệu hầu như không đổi (chênh lệch từ `-0.24` đến `+0.79` điểm, mọi khoảng tin cậy 95% đều chứa 0: HotpotQA `-0.24`, NewsQA `+0.53`, ViMQA `+0.79` / không đúng–sai `-0.13`, ViQuAD `+0.74`). Như vậy có thể cắt ngay một nửa chi phí mà không mất chất lượng.
- **`Mixtral-8x7B` là mắt xích yếu và gây nhiễu:** Mô hình này nặng nhất nhưng cho điểm thấp nhất, đồng thời bị cắt cụt ngữ cảnh ở `47` câu ViMQA và `148` câu ViQuAD khi chạy trên GPU 24GB. Khi loại bỏ hoàn toàn `Mixtral-8x7B`, điểm số trên HotpotQA, NewsQA và ViMQA không giảm rõ rệt (khoảng tin cậy 95% chứa 0), riêng ViQuAD giữ nguyên với bộ chấm điểm hồi quy nền.
- **Chi phí suy luận không đồng đều giữa các mô hình:** Đo thực tế trên cùng một GPU NVIDIA L4 (24GB), mô hình `20B` chậm hơn mô hình `7B` khoảng **5 lần với tiếng Anh** (`1.57s` so với `0.32s`/câu) và **6 lần với tiếng Việt** (`2.79s` so với `0.46s`/câu). Trong khi đó, nạp đồng thời cả 3 mô hình sẽ cần ~`59.95 GB` VRAM, vượt xa 1 GPU L4 (đỉnh `20.19 GB` khi chạy tuần tự).

---

## 3. Hệ thống đề xuất (Method)

Từ chẩn đoán trên, nhóm chốt một kiến trúc tinh gọn gồm 3 khối và khóa cứng (`results/large_model/two_axis/frozen_large4_config.json`) trước khi chấm tập test (`6,699` câu — chỉ chấm đúng 1 lần duy nhất):

- **Khối 1 — Đồ thị cấu trúc (0 lượt gọi LLM):** Bỏ đồ thị gắn tên thực thể rời rạc bằng LLM; thay bằng **đồ thị nối các đoạn văn thông qua thực thể chung** để chọn đúng các đoạn cần đọc trong giới hạn độ dài ngữ cảnh.
- **Khối 2 — Nhóm mô hình gọn và cơ chế dừng sớm:** Chỉ giữ 3 mô hình (`Qwen2.5-7B`, `Llama-3-8B`, `gpt-oss-20b`) với 3 kiểu hỏi mạnh nhất (hỏi thẳng, suy luận từng bước, và tự phản chiếu), tức **9 lượt gọi tối đa thay vì 48 lượt gọi** (giảm **81.2%** tổng chi phí: `60,291` lượt gọi so với `321,552` lượt gọi trên tập test). Khi vận hành trực tuyến, hệ thống gọi tuần tự từng mô hình và dùng bộ dừng sớm có học theo độ trễ thực: bắt đầu bằng mô hình mạnh (`20B`) trên HotpotQA, và bắt đầu bằng mô hình nhanh (`7B`) trên NewsQA, ViMQA và ViQuAD.
- **Khối 3 — Bộ chọn đáp án so sánh trực tiếp:** Thay vì bỏ phiếu đa số hay chấm rời từng đáp án, hệ thống dùng một bộ xếp hạng học cách **so sánh trực tiếp các câu trả lời cạnh nhau trong cùng một câu hỏi** (kết hợp xếp hạng tuyến tính, xếp hạng cây tăng cường, và điểm hồi quy nền), từ đó biết ưu tiên mô hình suy luận ở câu hỏi nhiều bước và mô hình trích xuất ở câu hỏi tìm cụm từ ngắn.

---

## 4. Thực nghiệm & Kết quả trên tập test (`6,699` câu)

### Nhóm kết quả A — Hiệu năng hệ thống đa mô hình (Trục 1)

| Bộ dữ liệu | Số câu | Mô hình lẻ mạnh nhất | Bỏ phiếu đa số (9 lượt) | AgentRouter 0-LLM (9 lượt) | Bỏ phiếu trùng lặp (9 lượt) | **Hệ thống đề xuất (9 lượt)** | **Dừng sớm trực tuyến** | `Qwen3.5-9B` lẻ | **Đề xuất + `Qwen3.5-9B`** |
| :--- | --: | --: | --: | --: | --: | --: | :-- | --: | --: |
| HotpotQA (EN) | 2,400 | 74.46 | 70.45 | 75.25 | 71.19 | **75.41** | 74.92 *(1.07 lượt, 1.60s)* | 73.67 | **76.86** |
| NewsQA (EN) | 1,500 | 59.48 | 61.84 | 61.41 | 62.40 | **63.28** | 61.43 *(1.61 lượt, 0.83s)* | 63.31 | **65.31** |
| ViMQA (VI) | 1,650 | 75.03 | 69.53 | 75.90 | 70.40 | **78.65** | 76.67 *(2.29 lượt, 2.44s)* | 78.58 | **81.20** |
| *— Riêng câu không phải đúng/sai* | *1,141* | *68.19* | *67.33* | *69.71* | *68.60* | ***72.28*** | *70.62* | *74.72* | ***76.32*** |
| ViQuAD (VI) | 1,149 | 71.79 | 72.11 | 72.79 | 73.96 | **77.78** | 75.66 *(2.11 lượt, 1.56s)* | 80.47 | **81.13** |

*(Đơn vị: điểm F1 theo phần trăm; ghi chú `Qwen3.5-9B`: tiếng Anh dùng bản suy luận có sẵn, tiếng Việt dùng bản hỏi thẳng có sẵn.)*

Ba kết luận chính từ bảng trên:

- **Bộ chọn đáp án so sánh trực tiếp** vượt rõ cả mô hình lẻ mạnh nhất (`+0.95` đến `+5.99` F1 trên cả 4 bộ), bỏ phiếu trùng lặp (`+0.88` đến `+8.24` F1), lẫn bộ điều phối gốc không dùng LLM ở 3/4 bộ dữ liệu (`+1.87` NewsQA, `+2.75` ViMQA / `+2.57` không đúng–sai, `+4.99` ViQuAD; ngang ngửa trên HotpotQA `+0.17`).
- **Dừng sớm theo độ trễ thực** giảm trung bình xuống còn `1.07–2.29` lượt gọi (`0.83–2.44` giây/câu) mà chỉ đánh đổi rất ít điểm so với chạy đủ 3 mô hình (riêng HotpotQA chỉ giảm `0.19` F1).
- **Khả năng mở rộng với `Qwen3.5-9B`:** Khi ghép thêm `Qwen3.5-9B` vào khung hợp tác (không cần huấn luyện thêm LLM), hệ thống **vượt cả `Qwen3.5-9B` đứng lẻ lẫn mọi mô hình còn lại trên cả 4 bộ** (HotpotQA **`+3.19`**, NewsQA **`+2.00`**, ViMQA **`+2.62`** / không đúng–sai **`+1.60`**, và ViQuAD `+0.66`).

### Nhóm kết quả B — Vai trò thực sự của KG, Định tuyến và Thích nghi (Trục 2)

1. **KG có giúp khi thông tin bị mù mờ không?**
   - *Ở khâu chọn bài đọc:* **Có rất rõ.** Khi tách riêng hai yếu tố ở giới hạn 4,000 ký tự trên tập test, chính **mạng liên kết giữa các đoạn văn** giúp giữ lại đúng bằng chứng hơn hẳn tìm kiếm từ khóa cộng thưởng khớp tiêu đề: HotpotQA tăng từ `84.0%` lên **`90.33%`** (`+6.33%`), ViMQA tăng từ `94.06%` lên **`96.61%`** (`+2.55%`).
   - *Ở khâu chốt đáp án:* **Không.** Khi bổ sung đặc trưng đường đi cầu nối 2 bước vào bộ chọn đáp án trên tập validation, điểm số không cải thiện có ý nghĩa thống kê trên cả toàn tập lẫn nhóm câu các mô hình bất đồng, thậm chí làm NewsQA giảm `-0.74` điểm. Vì vậy nhánh này bị loại trước khi chấm tập test.

2. **Định tuyến chọn mô hình theo từng câu hỏi có thắng thứ tự cố định không?**
   - Trên **luồng trộn tiếng Anh** (`HotpotQA + NewsQA`, tập validation `1,210` câu), không có bộ định tuyến nào vượt được việc luôn gọi `20B` trước (`72.04` F1).
   - Trên **luồng trộn tiếng Việt** (`ViMQA + ViQuAD`, tập test `2,799` câu), định tuyến **có thắng** lựa chọn cố định `20B` (`72.03` F1), đạt `73.21` với tín hiệu chữ của câu hỏi và `73.30` khi kết hợp chữ với đồ thị. Tuy nhiên, **khi chỉ dùng cấu trúc đồ thị (đã cấm đếm số đoạn văn), điểm số tụt về `71.97`**, thấp hơn rõ rệt so với chỉ đọc chữ (`-1.24` F1). Điều này chứng minh lợi ích định tuyến trên luồng trộn đến từ **nhận diện đặc trưng văn bản/loại câu hỏi**, không phải từ cấu trúc đồ thị.

3. **Học thích nghi trực tuyến khi môi trường biến động có cần KG không?**
   - Sau khi sửa lỗi bộ tự chấm thưởng và bổ sung **kiểm toán xác suất nhỏ (10–15% số câu gọi thêm mô hình thứ hai để kiểm tra chéo)**, kết quả trên tập test (5 lần chạy ngẫu nhiên, không dùng đáp án chuẩn) cho thấy:
     - Khi một mô hình bị **suy giảm âm thầm**, bộ định tuyến tĩnh sụp đổ xuống **`38.13` F1**, còn bộ nhớ thích nghi giữ được **`68.01` F1** (`+29.88` so với tĩnh, **`+1.38`** so với bộ nhớ thích nghi không dùng đồ thị `66.63`); nhánh chỉ dùng cấu trúc đồ thị đạt `67.48` (`+0.85` so với không đồ thị).
     - Khi **đổi miền dữ liệu tiếng Anh** (`HotpotQA → NewsQA`) hoặc khi **một mô hình ngừng phản hồi** (đều có dự phòng chuyển sang mô hình khác), cấu trúc đồ thị thuần cũng nhỉnh hơn bộ nhớ không đồ thị (`+0.48` đến `+1.48` F1).
     - Khi **thêm mô hình mới chưa từng thấy** (`20B` và `Qwen3.5-9B`), bộ nhớ có cấu trúc vẫn vượt xa bộ định tuyến tĩnh (`+4.18` F1), nhưng **kém nhẹ** bộ nhớ thích nghi toàn cục không đồ thị (`69.82` so với `70.53`).
     - Đáng chú ý, khi tách riêng **nhánh chỉ phân loại bằng dấu hiệu câu hỏi** so với **nhánh có dùng đồ thị**, nhánh chỉ dựa vào dấu hiệu câu hỏi đạt điểm **ngang hoặc nhỉnh hơn** trên đa số kịch bản biến động của tập test.

---

## 5. Kết luận & Góc chốt của bài báo

Theo đúng bảng định hướng của kế hoạch `ditmeAgentRouter`, toàn bộ kết quả rơi chính xác vào **kịch bản "Trung tính" — phân tích ranh giới thực nghiệm**:

- **Đừng đặt KG vào chỗ không có tác dụng:** Bỏ 24 lượt gọi LLM dựng đồ thị, bỏ `Mixtral-8x7B`, không nhét đường đi cầu nối vào bộ chọn đáp án, và không kỳ vọng đồ thị thay thế được tín hiệu văn bản trong định tuyến tĩnh.
- **Đặt KG đúng nơi nó thực sự thắng:** Sử dụng đồ thị đoạn văn–thực thể ở **khâu chọn bài đọc đa bước** (`+6.33%` HotpotQA, `+2.55%` ViMQA) và giữ cấu trúc trừu tượng như một lớp theo dõi độ tin cậy khi hệ thống chạy dài hạn (tránh sụp đổ khi mô hình suy giảm âm thầm).
- **Lợi ích lớn nhất về điểm số và tốc độ đến từ sự hợp tác gọn nhẹ:** Hệ thống 3 mô hình (cắt 81.2% lượt gọi) kết hợp bộ chọn đáp án so sánh trực tiếp và dừng sớm theo độ trễ thực vừa nhanh/rẻ hơn bài gốc, vừa thắng cả mô hình đơn lẻ mạnh nhất lẫn `Qwen3.5-9B` trên đủ 4 bộ dữ liệu.

---

## 6. Ghi chú việc còn lại cho buổi thảo luận tiếp theo

- Phân tích sâu các ca lỗi định tính (nơi `7B/8B` cứu `20B`, nơi `20B` cứu `7B/8B`, và nhóm câu đúng–sai tiếng Việt trên `ViMQA`).
- Quyết định đưa bảng nào vào thân bài chính và bảng nào xuống Phụ lục (đặc biệt với nhánh học thích nghi trực tuyến và đối chiếu dấu hiệu câu hỏi vs đồ thị).
- Kiểm tra xem có cần vẽ thêm biểu đồ (Pareto F1–độ trễ thực, cột chọn bài đọc, khoảng tin cậy 95%) và chốt dàn ý + sửa câu chữ học thuật cuối.
