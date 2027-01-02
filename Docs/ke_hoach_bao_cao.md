# LM01: câu hỏi, bố cục, hệ thống và các lần chạy cho bài báo cáo

Cập nhật 30/12/2026. Ba câu hỏi, bố cục và 8 hệ thống đã chốt. Mục 5 là phần cần nhóm góp ý.

## Ý chính

AgentRouter (ACL 2026) cho nhiều LLM cùng trả lời một câu hỏi, rồi dùng đồ thị tri thức (KG) để quyết định nên tin LLM nào. Bài của nhóm chia quy trình đó thành 3 bước: **đọc bài → đánh trọng số cho agent → chọn câu trả lời**. Câu hỏi chung là: **bước nào thật sự làm tăng điểm, và KG có giúp ở bước nào không?**

Một agent là một LLM đi với một kiểu prompt. Nhóm dùng 9 agent: 3 LLM (Qwen2.5-7B, Llama-3-8B, gpt-oss-20b) × 3 prompt (`raw`, `cot`, `react_reflect`).

## 1. Ba câu hỏi

1. **Đọc:** cắt bớt bài đọc làm mất bao nhiêu điểm? Chọn đoạn bằng KG có tốt hơn chọn bằng từ khóa không? (HotpotQA và ViMQA)
2. **Đánh trọng số cho agent:** router có hơn một LLM đơn lẻ không? Nếu hơn thì có phải nhờ KG không?
3. **Chọn câu trả lời:** chọn thẳng câu trả lời có tốt hơn chọn agent không? Cần ít nhất bao nhiêu lần gọi LLM?

Câu 2 và câu 3 dùng cả 4 bộ dữ liệu: HotpotQA, NewsQA (tiếng Anh), ViMQA, ViQuAD (tiếng Việt).

## 2. Bố cục bài (ACL short paper, tối đa 4 trang, tiếng Anh)

1. **Introduction:** AgentRouter dùng KG để chọn agent, tốn 48 lần gọi LLM mỗi câu. Bước nào thật sự có ích?
2. **Task and related work:** một câu hỏi ví dụ đi qua cả 3 bước.
3. **Method:** nhóm làm gì ở mỗi bước.
4. **Setup:** 4 bộ dữ liệu, 2 ngôn ngữ. Huấn luyện và chọn cấu hình trên tập validation, chấm trên tập test.
5. **Results:** một bảng chung, mỗi câu hỏi một mục ngắn, cuối cùng là phân tích lỗi.
6. **Conclusion and future work**

## 3. Tám hệ thống

| # | Hệ thống | Đọc cả bài | Chọn đoạn | KG chọn đoạn | Nhiều agent | KG trong router | Chọn thẳng câu trả lời | Dừng sớm | Dùng cho câu | Vì sao cần | Tình trạng |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|---|---|---|
| 1 | Một LLM, bài đọc bị cắt giữa (như code của paper) |  |  |  |  |  |  |  | 1 | biết việc cắt làm mất bao nhiêu điểm | đã có điểm |
| 2 | Một LLM, bài đọc đầy đủ | ✓ |  |  |  |  |  |  | 1 | biết chọn đoạn có hơn đưa cả bài không | đã có điểm |
| 3 | Một LLM, đoạn chọn bằng từ khóa |  | ✓ |  |  |  |  |  | 1 | tách phần nhờ KG khỏi phần nhờ chọn đoạn | đã có điểm |
| 4 | Một LLM, đoạn chọn bằng KG |  | ✓ | ✓ |  |  |  |  | 1, 2, 3 | mốc so sánh, chỉ 1 lần gọi | đã có điểm |
| 5 | Router không có KG |  | ✓ | ✓ | ✓ |  |  |  | 2 | biết phần hơn của router có nhờ KG không | đã có điểm |
| 6 | Router có KG, 9 lần gọi (**đại diện cho paper**) |  | ✓ | ✓ | ✓ | ✓ |  |  | 2, 3 | phương pháp của AgentRouter | đã có điểm |
| 7 | Bộ chọn câu trả lời của nhóm, 9 câu trả lời |  | ✓ | ✓ | ✓ |  | ✓ |  | 3 | biết chọn câu trả lời có hơn chọn agent không | đã có điểm |
| 8 | Bộ chọn câu trả lời, dừng sớm |  | ✓ | ✓ | ✓ |  | ✓ | ✓ | 3 | biết cần ít nhất bao nhiêu lần gọi | đã có điểm |

Ô trống nghĩa là không có. Ba cột về bài đọc chỉ đúng với HotpotQA và ViMQA; trên NewsQA và ViQuAD, dòng 4 đến 8 đọc bài đọc thường dùng, không chọn đoạn.

Để so sánh công bằng:

- **Dòng 1 đến 4** dùng cùng LLM và cùng prompt trên mỗi bộ dữ liệu. Dòng 1, 3 và 4 có cùng giới hạn độ dài: 3.500 ký tự ở HotpotQA, 4.000 ở ViMQA.
- **Dòng 3** cũng được cộng điểm cho đoạn có tiêu đề nằm trong câu hỏi, giống dòng 4. Nhờ vậy khác biệt còn lại chỉ là KG.
- **Dòng 5 và 6** dùng cùng 9 câu trả lời và cùng cách huấn luyện, chỉ khác KG.
- **Dòng 4 trên NewsQA và ViQuAD** là LLM tốt nhất với bài đọc thường dùng, vì hai bộ này không chọn đoạn.

Ngoài bảng chính:

- **Qwen3.5-9B** là một dòng tham khảo, một lần gọi.
- **Router gốc 48 lần gọi** chỉ có điểm trên tập validation, không chạy trên tập test để tiết kiệm tài nguyên (khoảng 261 nghìn lần gọi).

### Điểm F1 hiện có trên tập test

| Hệ thống | HotpotQA | NewsQA | ViMQA | ViQuAD |
|---|--:|--:|--:|--:|
| 1. Một LLM, bài bị cắt giữa | 61,61 | | 64,71 | |
| 2. Một LLM, bài đầy đủ | 76,16 | | 73,89 | |
| 3. Một LLM, chọn đoạn bằng từ khóa | 71,77 | | 73,89 | |
| 4. Một LLM, chọn đoạn bằng KG (NewsQA, ViQuAD: bài đọc thường dùng) | 74,46 | 59,48 | 75,03 | 71,79 |
| 5. Router không có KG | 75,01 | 60,98 | 76,18 | 72,07 |
| 6. Router có KG | 75,25 | 61,41 | 75,90 | 72,79 |
| 7. Bộ chọn câu trả lời | 75,41 | 63,28 | 78,65 | 77,78 |
| 8. Dừng sớm | 74,92 | 61,43 | 76,67 | 75,66 |
| Số lần gọi trung bình của dòng 8 | 1,07 | 1,61 | 2,29 | 2,11 |
| Tham khảo: Qwen3.5-9B | 73,67 | 63,31 | 78,58 | 80,47 |

- Cắt giữa bài làm mất nhiều điểm nhất: so với bài đầy đủ, mất 14,5 điểm ở HotpotQA và 9,2 điểm ở ViMQA.
- Khi độ dài bị giới hạn, chọn đoạn bằng KG hơn từ khóa rõ ràng ở HotpotQA (+2,7 điểm). ViMQA tăng 1,1 điểm nhưng chưa rõ.
- Bài đầy đủ vẫn hơn đoạn chọn bằng KG ở HotpotQA (1,7 điểm). Ở ViMQA, hai bên chưa khác biệt rõ. KG đọc ít token hơn khoảng 27% ở HotpotQA và 17% ở ViMQA.
- Ở HotpotQA, một lần gọi với bài đầy đủ (76,16) có điểm cao nhất bảng. Nó hơn rõ dòng 8, còn so với dòng 6 và 7 thì chưa rõ. Dòng 5 đến 8 chỉ đọc đoạn chọn bằng KG, nên bài phải nói rõ giới hạn này. Ở ViMQA thì ngược lại: cả 3 dòng 6, 7 và 8 đều hơn rõ.
- Router hơn một LLM rõ ràng ở HotpotQA, NewsQA và ViMQA. ViQuAD thì chưa rõ.
- Chưa thấy KG giúp router một cách chắc chắn ở bộ nào. Chênh lệch chỉ từ -0,3 đến +0,7 điểm. NewsQA tăng khoảng 0,5 điểm, nhưng mức này sát ranh giới: lần chạy mới thì rõ, lần chạy cũ thì chưa. Router không có KG vẫn hơn một LLM rõ ràng ở HotpotQA, NewsQA và ViMQA.
- Bộ chọn câu trả lời hơn router rõ ràng ở NewsQA, ViMQA và ViQuAD. Ở HotpotQA, hai bên chưa thấy khác biệt.
- Dừng sớm hơn một LLM rõ ràng ở cả 4 bộ. So với router, nó hơn rõ ở ViQuAD, còn 3 bộ kia chưa thấy khác biệt rõ, dù chỉ cần 1,07 đến 2,29 lần gọi thay vì 9.
- Qwen3.5-9B chỉ gọi một lần mà gần bằng dòng 7 ở NewsQA và ViMQA, và cao hơn ở ViQuAD. Bài phải nói rõ điều này.

### Hai điều cần viết đúng trong bài

- **Router không đọc nội dung câu hỏi.** Trong code gốc của paper, mọi câu hỏi có cùng một nút câu hỏi, dù paper viết rằng nút này mã hóa câu hỏi. Router chỉ phân biệt các câu hỏi qua các nút thực thể của KG. Vì vậy dòng 5 cho mọi câu hỏi cùng một bộ trọng số.
- **Dòng 6 đại diện cho paper, nhưng không phải bản gốc.** Trên tập validation, thay 24 lần gọi LLM để dựng KG bằng công thức chưa cho thấy khác biệt rõ về F1. Bài nên viết "không thấy khác biệt rõ", không viết "bằng nhau", và không nói là đã thắng AgentRouter gốc trên tập test.

## 4. Các lần chạy

| Lần chạy | Số lần gọi LLM | Chạy ở đâu | Tình trạng |
|---|--:|---|---|
| Dòng 1 đến 3, gpt-oss-20b, HotpotQA và ViMQA | 12.150 | Colab, GPU L4 | **đã xong** |
| Dòng 5, router không có KG | 0 | Kaggle, GPU T4 | **đã xong** |
| So router gốc 24 agent với router 9 agent, tập validation | 0 | Kaggle, GPU T4 (cùng notebook với lần chạy dòng 5) | **đã xong** |
| Dòng 7 và 8, chạy lại để lưu điểm từng câu | 0 | Kaggle, CPU | **đã xong** |

Cả 8 hệ thống đã có điểm. Trên tập validation, router 9 agent (dòng 6) không khác rõ so với router gốc 24 agent ở cả 4 bộ.

Phân tích lỗi sẽ làm lúc viết bài. Hướng dự kiến là xem những câu mà trong 9 câu trả lời có câu đúng nhưng hệ thống không chọn.

## 5. Cần nhóm góp ý

Hướng đang nghiêng về là **không đưa hai phần sau vào bài chính**, chỉ nhắc trong future work:

- **Continual learning** (router tự thích nghi khi dữ liệu hoặc agent thay đổi): đã có thí nghiệm, nên kết quả cụ thể để ở phụ lục. Router thích nghi có lợi ở một số tình huống, nhưng chưa cho thấy phần lợi đó đến từ KG.
- **Mỗi agent chỉ được đọc một phần tài liệu**, để xem KG có giúp chọn đúng agent không: chưa chạy thử, nên chỉ nêu là hướng tiếp theo.
