# AgentRouter với LLM nhỏ và hệ thống QA hai agent (LM01)

Đề tài **LM01**: *Integrating Knowledge Graphs and Large Language Models in Agent Routing for Collaborative Question Answering Systems*, dựa trên bài báo [AgentRouter, ACL 2026](Docs/2026.acl-long.33.pdf).

Repo gồm hai phần:

- **Đối thủ:** AgentRouter chạy lại với bốn LLM 2 đến 4 tỉ tham số, và các baseline đơn giản hơn.
- **Hệ thống mới (đang làm):** hai agent trả lời độc lập. Nếu khác nhau, KG tìm câu bằng chứng cho từng đáp án, hai agent xem đáp án của nhau rồi giữ hoặc sửa.

Đánh giá trên HotpotQA và ViMQA (chính), NewsQA và ViQuAD (phụ).

## Đang ở đâu

| | Tập validation (để thiết kế) | Tập test (để kết luận) |
| :-- | :-- | :-- |
| **Đối thủ** | Xong, trừ Qwen3.5-9B | Cần chạy: Cũ 1, 2a, 2b, 4. Cũ 3 (Qwen3.5-9B) có người viết riêng |
| **Hệ thống mới** | Đang viết code (Mới 1) | Sau khi chốt hệ thống (Mới 2) |

**Muốn chạy giúp phần Cũ:** đọc [Docs/RUN_GUIDE.md](Docs/RUN_GUIDE.md).

## Bản đồ repo

| Thư mục | Nội dung |
| :-- | :-- |
| `agentrouter_train/` | Engine chạy LLM theo lô, prompt, cách đọc đoạn văn, router, bộ chấm đáp án |
| `graph_build/` | Nạp dữ liệu, trích thực thể, dựng KG |
| `prompts/` | 24 agent (4 LLM × 6 prompt), bản tiếng Anh và tiếng Việt |
| `scripts/` | Các chương trình chạy, xem bảng dưới |
| `kaggle_kernels/cu/` | Notebook đang dùng |
| `kaggle_kernels/finished/` | Notebook đã chạy xong, giữ để tra cứu |
| `results/` | Báo cáo baseline đầu tiên |
| `ContinualLearning/`, `kg_abstract/` | Hướng phát triển: học liên tục và bộ nhớ motif KG |
| `Docs/` | Đề bài, bài báo, hướng dẫn chạy, ghi chú cũ |

| Chương trình | Việc |
| :-- | :-- |
| `scripts/run_confirm.py` | Cũ 1, 2a, 2b, 4: đáp án của 24 agent, đáp án suy luận, KG trên tập test |
| `scripts/run_big_llm.py` | Cũ 3: bản nháp chưa thử xong, chỉ để tham khảo. Yêu cầu ở mục 6 của hướng dẫn chạy |
| `scripts/run_upgrade.py` | Các run trên tập validation, đã xong |
| `scripts/eval_action_router.py` | Router chọn hành động (dừng, hỏi thêm, trao đổi, bằng chứng KG): học và đánh giá trên CPU từ đáp án đã lưu và output Mới 1 |
| `scripts/verify_action_router.py` | Test của router trên, không cần dữ liệu |
| `scripts/upgrade_report.py`, `scripts/final_analysis.py` | Báo cáo của các run trên |

Code của tập validation đóng băng ở commit `d6ccb9d`.

## Dữ liệu

Đáp án LLM, KG và router đã chạy nằm trong một Kaggle dataset riêng tư của nhóm, vì có kèm bài đọc và đáp án chuẩn. Repo chỉ giữ mã băm và số dòng của các câu trong tập test (`scripts/confirm_questions.json`).

## Cài trên máy

```bash
pip install -r requirements.txt torch_geometric
python -m spacy download en_core_web_trf
```

Các run cần hai GPU T4, nên chạy trên Kaggle. Pipeline baseline đầu tiên (vLLM, server riêng cho Gemma) được mô tả trong [Docs/old_notes/BASELINE_NOTES.md](Docs/old_notes/BASELINE_NOTES.md).
