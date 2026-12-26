# AgentRouter với LLM nhỏ và hệ thống QA hai agent (LM01)

Đề tài **LM01**: *Integrating Knowledge Graphs and Large Language Models in Agent Routing for Collaborative Question Answering Systems*, dựa trên bài báo [AgentRouter, ACL 2026](Docs/2026.acl-long.33.pdf).

Nhóm chạy lại AgentRouter với bốn LLM 2 đến 4 tỉ tham số, cải tiến nó, rồi thử các hướng nâng cấp. Đánh giá trên HotpotQA, NewsQA (tiếng Anh), ViMQA, ViQuAD (tiếng Việt).

## Bản đồ repo

| Thư mục | Nội dung |
| :-- | :-- |
| `paper_original/` | Code AgentRouter ban đầu, trước khi nhóm sửa. Không sửa thư mục này |
| `improved/` | Code cải tiến dùng chung: engine chạy LLM theo lô, dựng KG, prompt, router, bộ chấm đáp án |
| `upgrades/two_agent/` | Hai agent trao đổi khi khác đáp án, và router chọn hành động |
| `upgrades/resource/` | Giảm số lần gọi LLM: bớt agent, dừng sớm (v2) |
| `upgrades/continual/` | Học liên tục và bộ nhớ KG |
| `data/llm_answers/` | Đáp án của các LLM, đã chạy sẵn |
| `notebooks/finished/` | Notebook Kaggle đã chạy xong |
| `results/` | Báo cáo baseline đầu tiên |
| `Docs/` | Đề bài, bài báo, hướng dẫn chạy, ghi chú cũ |

## Dùng đáp án có sẵn, không cần gọi LLM

```bash
pip install -r requirements.txt
python improved/scripts/get_questions.py     # tải câu hỏi và đáp án chuẩn từ nguồn gốc
python improved/scripts/score_answers.py     # F1 của từng agent trên tập validation
```

Repo chỉ có đáp án của LLM, vì câu hỏi, bài đọc và đáp án chuẩn thuộc về các bộ dữ liệu gốc. `get_questions.py` tải chúng về `data/questions/`; git bỏ qua thư mục này, **đừng commit nó**.

Mỗi thư mục `data/llm_answers/<tập>/<bộ>/` có:

| File | Nội dung |
| :-- | :-- |
| `agent_answers.parquet` | 28 dòng mỗi câu: 4 LLM × (6 prompt trả lời thẳng + 1 prompt suy luận) |
| `large_llm_answers.parquet` | Qwen3.5-9B gọi một lần. Tập test chỉ có prompt đã chọn trên validation |
| `folds.csv` | Fold của từng câu, chỉ có ở validation |

Cột: `qid`, `llm`, `prompt`, `answer`, `reasoning`, `tokens_in`, `tokens_out`, `cut_off`, `run_id`.

| Bộ | validation | test |
| :-- | --: | --: |
| hotpotqa | 700 | 2.400 |
| vimqa | 698 | 1.650 |
| newsqa | 510 | 1.500 |
| viquad | 700 | 1.149 |

Bản đầy đủ (KG, lần chọn cạnh, bài đọc, output thô) nằm ở Kaggle dataset riêng tư `lmcu000/lm01-qa`.

**Quy tắc:** thiết kế và chỉnh trên `validation`. Chỉ chấm `test` một lần, sau khi đã chốt hệ thống.

## Các chương trình chính

Chạy từ thư mục gốc của repo.

| Chương trình | Việc |
| :-- | :-- |
| `improved/scripts/run_upgrade.py`, `run_confirm.py` | Sinh đáp án của 24 agent, đáp án suy luận và KG, trên validation và test (đã chạy xong) |
| `improved/scripts/run_big_llm.py` | Baseline Qwen3.5-9B (đã chạy xong) |
| `improved/scripts/upgrade_report.py`, `final_analysis.py` | Báo cáo của các run trên |
| `upgrades/two_agent/scripts/run_moi1.py`, `eval_moi1.py` | Hai agent trao đổi, chạy và đánh giá (đã chạy xong) |
| `upgrades/two_agent/scripts/eval_action_router.py` | Router chọn hành động: dừng, hỏi thêm, trao đổi, bằng chứng KG |
| `upgrades/two_agent/scripts/verify_*.py` | Test, không cần dữ liệu hay GPU |

Dựng KG cần thêm `torch_geometric` và `python -m spacy download en_core_web_trf`. Các run sinh đáp án cần hai GPU T4, nên chạy trên Kaggle.

Notebook cũ ghim code theo commit, nên vẫn chạy như trước khi repo được sắp lại.
