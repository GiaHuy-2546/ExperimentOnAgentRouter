# Hướng dẫn chạy bản FULL trên Kaggle

Tài liệu này dành cho người chưa biết gì về dự án. Bạn chỉ cần bấm chạy đúng thứ tự, kiểm tra kết quả và gửi lại file. Không cần sửa code, trừ **một dòng** ở lượt 3.

> **Trước khi bấm chạy:** hỏi lại chủ dự án "bản FULL đã chốt chưa?". Mỗi lượt tốn nhiều giờ GPU, nên đừng chạy khi thiết kế còn có thể đổi.

## 1. Dự án làm gì

Có 24 "agent" (4 mô hình ngôn ngữ nhỏ × 6 cách đặt câu hỏi) cùng trả lời một câu hỏi. Một "router" học cách chọn agent nào đáng tin cho từng câu. Các notebook này đo xem router bản nâng cấp có tốt hơn bản gốc không, trên cả tiếng Anh và tiếng Việt.

## 2. Bốn lượt chạy

| Lượt | Notebook | Chỉnh gì | Tài khoản | Cần thêm input | Thời gian ước tính |
| :-- | :-- | :-- | :-- | :-- | :-- |
| 1 | `kaggle_upgrade_en.ipynb` | Không | **A** | Dataset Session 1 | 5,5–8 giờ |
| 2 | `kaggle_vietnamese.ipynb` | Giữ `FULL_TASK = "vimqa"` | B (hoặc A) | Không | 8–9 giờ |
| 3 | `kaggle_vietnamese.ipynb` | Đổi thành `FULL_TASK = "viquad"` | B (hoặc A) | Không | 4–5 giờ |
| 4 | `kaggle_crosslingual_analysis.ipynb` | Không | **A** | Dataset Session 1 + output của lượt 1, 2, 3 | 1–3 giờ |

- Lượt 1, 2, 3 độc lập, chạy song song được. **Lượt 4 chỉ chạy khi cả ba lượt kia đã xong và đạt.**
- **Tài khoản A** là tài khoản đã được cấp quyền xem dataset `lmcu000/agentrouter-baseline-s1-outputs`. Dataset này đang để riêng tư, tài khoản khác sẽ không tìm thấy. Nếu chưa có quyền, hỏi chủ dự án.
- Tiếng Việt phải tách hai lượt vì chạy gộp có thể vượt giới hạn 12 giờ mỗi phiên của Kaggle.
- Thời gian là ước tính từ bản chạy thử và số đo của Session 1, không phải số đo thật của bản FULL.
- Kaggle giới hạn số giờ GPU mỗi tuần. Xem số giờ còn lại trong phần cài đặt tài khoản, và chỉ bấm chạy khi còn đủ cho cả lượt.

## 3. Cách chạy một lượt

1. **Lấy notebook:** mở repo GitHub `GiaHuy-2546/ExperimentOnAgentRouter`, nhánh `main`, tải file `.ipynb` cần chạy (nút *Download raw file*).
2. **Ghi lại commit:** trên trang GitHub của repo, chép mã commit mới nhất của `main` (dãy 7 ký tự). Notebook tự tải code mới nhất từ `main` khi chạy, nên cần mã này để biết kết quả thuộc phiên bản nào. **Không ai được push lên `main` cho tới khi cả bốn lượt đã xong**, nếu không các lượt sẽ dùng code khác nhau.
3. **Tạo notebook trên Kaggle:** *Create → New Notebook*, rồi *File → Import Notebook* và chọn file vừa tải. Với lượt 2 và 3, tạo **hai notebook riêng**, đặt tên khác nhau (ví dụ `agentrouter-vn-vimqa` và `agentrouter-vn-viquad`).
4. **Cấu hình ở cột bên phải (*Settings*):**
   - *Accelerator*: **GPU T4 x2**. Không chọn P100 hay T4 đơn.
   - *Internet*: **On**. Nếu nút bị khóa, tài khoản cần xác minh số điện thoại trước.
5. **Gắn input** (chỉ lượt 1 và 4), xem mục 4.
6. **Lượt 3:** ở ô "Cấu hình chế độ chạy", đổi `FULL_TASK = "vimqa"` thành `FULL_TASK = "viquad"`. Kiểm tra `RUN_MODE = "FULL"` vẫn giữ nguyên ở mọi lượt.
7. **Chạy:** bấm *Save Version → Save & Run All (Commit)*. Sau đó có thể tắt máy. Đừng chỉ bấm *Run All* trong trình soạn thảo, vì phiên đó bị ngắt khi bạn rời đi và output không được lưu lại.

## 4. Gắn input

**Dataset Session 1 (lượt 1 và 4):** *Add Input → Datasets*, tìm `agentrouter-baseline-s1-outputs`, bấm dấu **+**.

**Output của lượt 1, 2, 3 (lượt 4):** kernel gốc của dự án không chứa kết quả FULL của bạn, nên phải gắn output từ chính các notebook bạn đã chạy.

- *Nếu notebook nằm trong tài khoản A:* *Add Input → Notebooks → Your Work*, chọn từng notebook, bấm **+**.
- *Nếu lượt 2 và 3 chạy ở tài khoản B:* chọn một trong hai cách.
  - B mở notebook, bấm *Share*, thêm tài khoản A làm collaborator. Sau đó A tìm notebook đó trong *Add Input → Notebooks*.
  - Hoặc B tải toàn bộ file ở tab *Output*, rồi A tạo một dataset **riêng tư** từ các file đó và gắn vào. Để output lượt 2 và lượt 3 thành hai dataset riêng.

Trước khi chạy lượt 4, cột *Input* phải có đủ **4 mục**: dataset Session 1, output EN, output vimqa, output viquad. Tên và thư mục không quan trọng, notebook tự tìm theo tên file. Đừng đổi tên file bên trong, và đừng gắn thêm output của bản TEST.

## 5. Biết là chạy thành công

Notebook phải ở trạng thái hoàn tất, và đạt **tất cả** các dấu hiệu dưới đây. Trạng thái xanh chưa đủ, vì vài lỗi chỉ in cảnh báo rồi chạy tiếp.

| Lượt | Trong log phải thấy | File phải có ở tab *Output* |
| :-- | :-- | :-- |
| 1 | `RUN_MODE=FULL` và `[DONE] Total elapsed` | `upen_summary.md`, `upen_summary.json`, `upen_error_analysis_hotpotqa.md`, `upen_error_analysis_newsqa.md`, `upen_runs.zip`, `upen_zerollm_data.zip` |
| 2 | Các dấu hiệu tiếng Việt bên dưới, với `TASKS=['vimqa']` | `vn_ablation_summary_vimqa.md`, `vn_all_results_vimqa.json`, `vn_summary_vimqa.md`, `vn_error_analysis_vimqa.md`, `vimqa_agent_answers_cache.jsonl`, `vn_runs_vimqa.zip`, `vn_data_vimqa.zip` |
| 3 | Như lượt 2, với `TASKS=['viquad']` | Như lượt 2, thay `vimqa` bằng `viquad` |
| 4 | `[OK] Located all 4 caches` và `[DONE] Cross-lingual analysis completed` | `crosslingual_bilingual_summary.md`, `crosslingual_bilingual_summary.json`, `pareto_4benchmarks.png`, `pareto_4benchmarks.pdf` |

Dấu hiệu tiếng Việt (lượt 2 và 3), dùng Ctrl+F trong log:

- Có `Loaded Stanza Vietnamese dependency parser`, và **không** có `Stanza unavailable`.
- Có `[Verify] Gemma 2 OOM count = 0`.
- Các dòng `[Cache ...]` cho cả 4 mô hình đều từ **95% valid** trở lên.
- Có `[DONE] Vietnamese Session finished`.

Nếu tên file có chữ `test` (như `vn_test_...`) thì bạn đã chạy nhầm chế độ TEST, kết quả không dùng được.

## 6. Khi gặp lỗi

| Hiện tượng | Cách xử lý |
| :-- | :-- |
| `Could not find Session 1 cache` | Chưa gắn dataset Session 1, hoặc tài khoản chưa có quyền. Gắn lại rồi chạy lại. |
| `Missing required artifact` (lượt 4) | Thiếu output của một lượt. Dòng lỗi có tên bộ dữ liệu bị thiếu. Kiểm tra đủ 4 input. |
| `N_GPUS=1` hoặc `N_GPUS=0` ở dòng `[Config]` | Dừng ngay, chọn lại **GPU T4 x2** rồi chạy lại. |
| Lỗi kết nối khi clone, cài thư viện hoặc tải mô hình | Kiểm tra *Internet* đang On rồi chạy lại. |
| Có `Stanza unavailable` | Kết quả tiếng Việt không dùng được. Dừng và báo chủ dự án. |
| Gemma OOM khác 0, hoặc có mô hình dưới 95% valid | Giữ nguyên output, báo chủ dự án trước khi dùng kết quả. |
| Phiên bị cắt ở 12 giờ | Không có output để cứu. Báo chủ dự án, đừng chạy lại ngay. |
| Lỗi khác | Đừng tự sửa code. Gửi log cho chủ dự án. |

Notebook không chạy tiếp từ giữa chừng: chạy lại nghĩa là làm lại từ đầu lượt đó.

## 7. Gửi lại gì

Với mỗi lượt, gửi:

1. Mã commit đã ghi ở bước 2.
2. Link notebook hoặc toàn bộ file ở tab *Output*. Giữ nguyên tên file.
3. File log (*Logs → Download*), kể cả khi lượt đó bị lỗi.
