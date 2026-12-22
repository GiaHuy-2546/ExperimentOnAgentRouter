# Hướng dẫn chạy bản FULL trên Kaggle

Tài liệu này dành cho người chưa biết gì về dự án. Bạn chỉ cần mở notebook, bấm chạy, kiểm tra vài dấu hiệu rồi gửi lại file. Không phải sửa code.

> **Bốn lượt FULL của bản hướng dẫn cũ đã bỏ.** Chỉ chạy ba run dưới đây.

## 1. Dự án đang trả lời câu hỏi gì

Nhiều "agent" (mô hình ngôn ngữ nhỏ, mỗi con một cách trả lời) cùng trả lời một câu hỏi. Một "router" học cách chọn câu trả lời nào đáng tin.

Bản chạy trước cho thấy phần lớn điểm bị mất từ sớm hơn: bài đọc dài bị cắt bớt trước khi đưa cho agent, nên agent không thấy bằng chứng. Ba run này đo xem sửa khâu đọc hay nâng cấp router giúp nhiều hơn, trên cả tiếng Anh và tiếng Việt.

## 2. Ba run

| Run | Notebook | Dữ liệu | Thời gian ước tính |
| :-- | :-- | :-- | :-- |
| 1 | `kaggle_upgrade_en.ipynb` | HotpotQA (tiếng Anh, 10 đoạn văn mỗi câu) | 4 đến 5 giờ |
| 2 | `kaggle_vietnamese.ipynb` | ViMQA (tiếng Việt, 10 đoạn văn mỗi câu) | 2,5 đến 3,5 giờ |
| 3 | `kaggle_single_passage.ipynb` | NewsQA và ViQuAD (mỗi câu một bài đọc) | 2,5 đến 3,5 giờ |

- Ba run độc lập, **chạy song song được**. Một tài khoản Kaggle chạy được tối đa hai run cùng lúc, nên run thứ ba dùng tài khoản khác hoặc đợi.
- **Không cần gắn dataset nào**, tài khoản nào cũng chạy được.
- Cả ba cộng lại khoảng 9 đến 12 giờ GPU. Kaggle cho mỗi tài khoản khoảng 30 giờ mỗi tuần, xem số giờ còn lại trước khi bấm.
- Thời gian là ước tính từ tốc độ đo được ở bản chạy thử, không phải số đo của bản FULL. Nếu một run vượt quá gấp rưỡi con số này, báo chủ dự án, nhưng cứ để nó chạy: chương trình tự dừng trước giới hạn 12 giờ của Kaggle.

## 3. Cách chạy một run

1. **Mở notebook:** bấm link Kaggle mà chủ dự án gửi, rồi bấm *Copy & Edit*. Bản mới nhất chưa có output là đúng, vì nó mới được lưu chứ chưa chạy.
2. **Nếu không có link:** tải file `.ipynb` từ repo GitHub `GiaHuy-2546/ExperimentOnAgentRouter`, nhánh `main`, rồi vào *Create → New Notebook → File → Import Notebook*.
3. **Cấu hình ở cột bên phải (*Settings*):**
   - *Accelerator*: **GPU T4 x2**. Không chọn P100.
   - *Internet*: **On**. Nếu nút bị khóa, tài khoản cần xác minh số điện thoại trước. **Nhìn lại nút này ngay trước khi bấm chạy**, vì khi mở notebook nó có thể đang tắt.
4. **Kiểm tra ô code đầu tiên** có `MODE = "FULL"`. Ngoài ra không cần đổi gì.
5. **Chạy:** bấm *Save Version → Save & Run All (Commit)*. Đừng chỉ bấm *Run All* trong trình soạn thảo, vì phiên đó bị ngắt khi bạn rời đi và kết quả không được lưu.
6. **Đợi khoảng 5 phút rồi mở log.** Thấy dòng `code: 4374cdc ...` và không có `Could not resolve host` là máy có mạng, có thể tắt máy tính.

Cả ba notebook dùng chung một phiên bản code cố định (dòng `CODE = ...` ở ô thứ hai), nên push thêm lên `main` không ảnh hưởng gì. Đừng sửa dòng này. Dòng `code: ...` trong log cho biết run đã dùng phiên bản nào.

## 4. Theo dõi khi đang chạy

Năm phút một lần, log in một dòng như sau:

```
[ 125.0m] GPU busy 95% / 93% | LLM chunks 61 done, 48 waiting (about 70 min for two GPUs) | routers 0 done
```

- `GPU busy` là mức bận của hai GPU. Thấp trong vài phút đầu và lúc gần xong là bình thường.
- `about 70 min` là thời gian còn lại của phần gọi LLM. Sau đó còn khoảng 15 đến 20 phút dựng đồ thị, huấn luyện router và viết báo cáo.

Nếu một mô hình chết giữa chừng, chương trình tự chạy lại nó. Nếu chạy quá lâu, chương trình tự dừng phần gọi LLM ở giờ thứ 9 để kịp viết báo cáo.

## 5. Biết là chạy thành công

Mở tab *Output*, trong thư mục của run (`hotpotqa`, `vimqa` hoặc `single`) phải có:

| File | Nội dung |
| :-- | :-- |
| `report.md` | Báo cáo đọc được ngay. Dòng đầu phải ghi **(FULL)** |
| `results.json` | Toàn bộ số liệu |
| `answers/` | Câu trả lời của từng agent |
| `router/out/` | Điểm router cho từng câu hỏi |

Ngoài ra, dòng cuối của log là `total ... min` và **không** kèm chữ `stopped early`. Trong báo cáo, bảng "Khâu đọc" không được có cột LLM nào bị trống (ở run 2, Phi và Arcee-VyLinh để trống vài ô là đúng thiết kế).

## 6. Khi gặp lỗi

| Hiện tượng | Cách xử lý |
| :-- | :-- |
| `Hãy chọn GPU T4 x2` | Chọn lại *Accelerator* rồi chạy lại. |
| `Could not resolve host`, hoặc `Chưa có báo cáo` sau khoảng 5 phút | *Internet* đang tắt. Bật lên rồi chạy lại. |
| Lỗi khác khi clone hoặc cài thư viện | Chạy lại một lần nữa; vẫn lỗi thì gửi log cho chủ dự án. |
| `FAILED (exit code ...)` nhưng run vẫn chạy tiếp | Để yên. Chương trình tự thử lại, kết quả cuối vẫn dùng được nếu mục 5 đạt. |
| Kết thúc với `stopped early`, hoặc không có `report.md` | Đừng sửa code. Gửi log và toàn bộ output cho chủ dự án. |

Chạy lại nghĩa là làm lại từ đầu run đó.

## 7. Gửi lại gì

Với mỗi run, gửi link notebook (nhớ *Share* cho chủ dự án) hoặc file `<run>_FULL.zip` ở tab *Output*. Nếu run bị lỗi, gửi thêm log (*Logs → Download*).

## 8. Bước cuối: tổng hợp

Khi cả ba run đã đạt, mở `kaggle_crosslingual_analysis.ipynb`. Bước này không cần GPU và mất khoảng 5 phút.

1. Mở notebook như ở mục 3, *Accelerator* để **None**, *Internet* **On**.
2. Gắn output của ba run: *Add Input → Notebooks → Your Work*, chọn từng notebook **đã chạy FULL**. Notebook gắn sẵn ba notebook gốc của chủ dự án; nếu bạn chạy trên bản sao thì gỡ chúng ra trước. Nếu run nằm ở tài khoản khác, giải nén ba file `.zip`, tạo một dataset **riêng tư** từ đó rồi gắn vào.
3. *Save Version → Save & Run All (Commit)*.

Kết quả nằm trong thư mục `final`: `final_report.md`, `final_results.json`, hình `effects.png`, và bốn file `errors_*.csv` để đọc lỗi bằng tay. Nếu đầu báo cáo có dòng **Thiếu** hoặc **Có output của bản TEST**, kiểm tra lại các input đã gắn.
