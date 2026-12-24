# Hướng dẫn chạy phần "Cũ" trên Kaggle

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
| 3 | Qwen3.5-9B trên cả bốn bộ, tập validation và tập test | 4 đến 7, phỏng đoán |
| 4 | NewsQA 1.500 câu và ViQuAD 1.149 câu | 4,6 đến 5,2 |

Năm phần độc lập, chạy song song được. Mỗi phần chạy trọn trên một tài khoản. Giờ đã gồm bước tự kiểm tra. Phần 3 chưa đo bao giờ, notebook sẽ in ước lượng thật sau bước tự kiểm tra.

## 3. Cách chạy

1. Mở link Kaggle được gửi, bấm *Copy & Edit*. Notebook chưa có output là đúng, vì mới được lưu chứ chưa chạy.
   Không có link thì tải `kaggle_kernels/cu/kaggle_cu.ipynb`, import vào Kaggle, rồi sửa `PART` ở ô đầu tiên.
2. *Settings*: **GPU T4 x2**, **Internet On**. Nhìn lại hai mục này ngay trước khi chạy.
3. *Save Version → Save & Run All (Commit)*. Đừng chỉ bấm *Run All*, vì đóng trình duyệt là mất kết quả.
4. Sau khoảng 15 đến 20 phút, mở log và tìm dòng `CỔNG KIỂM TRA`:
   - `ĐẠT`: có thể tắt máy.
   - `HỎNG`: notebook tự dừng. Gửi log lại, đừng chạy lại. Riêng phần 3, làm theo hướng dẫn in trong log.

Bước tự kiểm tra cho máy trả lời lại vài câu của tập validation. Ở phần 1, 2a, 2b, 4, đáp án phải giống bản đã lưu. Ở phần 3, máy kiểm tra định dạng và tốc độ.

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
