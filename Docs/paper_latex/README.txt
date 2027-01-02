PAPER ACL SHORT — LM01 / AGENTROUTER

Cách mở
- Overleaf → New Project → Upload Project, chọn nguyên file ZIP.
- Tài liệu chính: main.tex. Trình biên dịch: pdfLaTeX.
- Chế độ mặc định: review (ẩn danh, có số dòng). Đổi [review] thành [preprint] trong main.tex khi cần hiện tác giả.

Cấu trúc
- sections/00 đến 09: bài chính, theo 9 mục của yêu cầu đồ án.
- sections/A đến G: phụ lục.
- figures/overview.pdf: Hình 1 (vector).
- references.bib: tài liệu tham khảo đang được trích dẫn.

Còn thiếu (trong PDF hiện dạng [TODO: ...] in nghiêng)
- main.tex: trích dẫn cho các mô hình, LambdaRank, LightGBM, vLLM, chiến thuật prompt, Personalized PageRank.
- main.tex: tên tác giả và trường (chỉ hiện ở chế độ preprint).
- 09_resources: link Google Drive.
- A_implementation (Bảng prompt): toàn văn prompt.
- B_reduction: F1 của bước 18 → 9 và bản chạy lại 48 → 24 → 18 → 9 bằng router.
- C_context_selection: dòng embedding similarity.
- F_continual_learning: bản chạy chỉ dùng phản hồi của các agent đã gọi.
