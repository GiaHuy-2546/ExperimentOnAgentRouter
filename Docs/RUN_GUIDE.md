# Hướng dẫn chạy phần "Cũ" trên Kaggle

> **Đã chạy xong cả 5 phần (25/12/2026).** Giữ lại để tra cứu. Notebook tự lấy đúng phiên bản code cũ theo commit, nên đường dẫn `scripts/...` bên trong notebook là đúng.

Bạn chỉ cần mở notebook, bấm chạy, xem một dòng log rồi gửi lại output. Không phải sửa code.

## 1. Phần này để làm gì

Nhóm so hệ thống QA mới với các **đối thủ** (AgentRouter và baseline). Việc thiết kế làm trên **tập validation**, kết luận lấy trên **tập test**, tức những câu chưa ai dùng để thiết kế.

| | Tập validation | Tập test |
| :-- | :-- | :-- |
| **Đối thủ** | Đã có, chỉ thiếu Qwen3.5-9B | **Cũ 1, 2a, 2b, 3, 4** |
| **Hệ thống mới** | Mới 1 | Mới 2 |

Hai tập này do nhóm tự chia, không phải split validation và test có sẵn của từng bộ dữ liệu. Chỗ nào nói về split có sẵn thì ghi là "split gốc".

Phần Cũ sinh đáp án của các đối thủ trên tập test. Notebook không chấm điểm, chỉ đếm đủ hay thiếu.

## 2. Các phần

| Phần | Nội dung | Giờ GPU T4 x2 |
| :-- | :-- | :-- |
| 1 | HotpotQA, 2.400 câu | 4,5 đến 5,1 |
| 2a | ViMQA, 836 câu của split test gốc | 4,2 đến 4,8 |
| 2b | ViMQA, 814 câu của split validation gốc | 4,1 đến 4,6 |
| 4 | NewsQA 1.500 câu và ViQuAD 1.149 câu | 4,6 đến 5,2 |

Bốn phần này độc lập, chạy song song được. Mỗi phần chạy trọn trên một tài khoản. Giờ đã gồm bước tự kiểm tra. Phần 3 (Qwen3.5-9B) chưa có notebook chạy ngay, xem mục 6.

## 3. Cách chạy

1. Mở link Kaggle được gửi, bấm *Copy & Edit*. Notebook chưa có output là đúng, vì mới được lưu chứ chưa chạy.
   Không có link thì tải `notebooks/finished/cu/kaggle_cu.ipynb`, import vào Kaggle, rồi sửa `PART` ở ô đầu tiên.
2. *Settings*: **GPU T4 x2**, **Internet On**. Nhìn lại hai mục này ngay trước khi chạy.
3. *Save Version → Save & Run All (Commit)*. Đừng chỉ bấm *Run All*, vì đóng trình duyệt là mất kết quả.
4. Sau khoảng 15 đến 20 phút, mở log và tìm dòng `CỔNG KIỂM TRA`:
   - `ĐẠT`: có thể tắt máy.
   - `HỎNG`: notebook tự dừng. Gửi log lại, đừng chạy lại.

Bước tự kiểm tra cho máy trả lời lại vài câu của tập validation. Đáp án phải giống bản đã lưu.

## 4. Khi chạy xong

Mở `report.md` trong tab *Output*. Dòng đầu cho biết kết quả:

- **ĐỦ output**: gửi link notebook hoặc file `cu_<phần>_FULL.zip`.
- **THIẾU output**: gắn output của lần chạy đó vào *Input*, rồi chạy lại notebook. Máy chỉ làm phần thiếu.

## 5. Khi gặp lỗi

| Hiện tượng | Cách xử lý |
| :-- | :-- |
| `Hãy chọn ... GPU T4 x2` | Chọn lại *Accelerator* rồi chạy lại |
| `Máy này không có Internet` | Bật *Internet* rồi chạy lại |
| `Thư viện ... không hợp nhau` | *Settings → Environment → Pin to original environment*, rồi chạy lại |
| `CHẬM hơn 1,5 lần` | Cứ để chạy, nhắn lại cho nhóm |
| `FAILED (exit code ...)` nhưng run vẫn đi tiếp | Để yên, chương trình tự thử lại |

Đừng sửa dòng `CODE`: mọi phần phải dùng cùng một phiên bản code thì kết quả mới so được với nhau.

## 6. Phần 3: Qwen3.5-9B, người nhận tự viết code

Phần này là baseline "một LLM lớn, gọi một lần mỗi câu". Người nhận tự chọn thư viện và cách tối ưu. `improved/scripts/run_big_llm.py` là bản nháp **chưa thử xong**, dùng để tham khảo hoặc bỏ qua đều được.

Để kết quả so được với các phần khác, cần giữ:

- **Model:** `Qwen/Qwen3.5-9B`, bản `c2022362`, tắt chế độ suy nghĩ. Nếu không chạy nổi thì dùng `Qwen/Qwen3-8B` và báo cho nhóm.
- **Bài đọc:** đúng đoạn mà các LLM nhỏ đã đọc, lấy ở `q["views"][VIEW[task]]`. Câu của tập validation lấy bằng `prepare` trong `improved/scripts/run_upgrade.py`, câu của tập test lấy bằng `load_confirm` trong `improved/scripts/run_confirm.py`.
- **Prompt:** hai prompt đang có, trả lời thẳng (`raw`) và suy luận (`reason`), trong `improved/agentrouter_train/batch_prompts.py`. Nhiệt độ 0,3.
- **Thứ tự:** chạy cả hai prompt trên tập validation, giữ prompt có F1 cao hơn cho từng bộ, rồi chỉ chạy prompt đó trên tập test.
- **Không chấm điểm tập test.** Chỉ đếm đủ dòng.

| Bộ | Tập validation, 2 prompt | Tập test, 1 prompt |
| :-- | --: | --: |
| HotpotQA | 1.400 | 2.400 |
| ViMQA | 1.396 | 1.650 |
| NewsQA | 1.020 | 1.500 |
| ViQuAD | 1.400 | 1.149 |

Output là file JSONL, mỗi dòng một đáp án, gồm `task`, `qid`, `llm`, `set` (`raw` hoặc `reason`), `view`, `kind` (`direct` hoặc `reason`), `ans`, `pt` và `ct` (số token vào và ra). Ghi thêm giây GPU mỗi câu và loại GPU đã dùng.

Model nặng khoảng 19 GB nên không vừa một T4. Engine của bốn LLM nhỏ cũng không chạy được model này.
