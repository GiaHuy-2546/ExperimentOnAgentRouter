# Giảm tài nguyên (bản v2 của Bách)

Bớt số agent phải gọi, và dừng sớm khi các agent đã đồng ý. Cấu hình được chốt trên tập validation rồi mới chấm trên 1.000 câu test.

| Thư mục | Nội dung |
| :-- | :-- |
| `resource_lib/` | Dừng sớm theo tầng, và thống kê để so sánh |
| `scripts/` | `run_resource_v2.py` chạy thí nghiệm, `resource_v2_report.py` làm báo cáo |
| `tests/` | `python upgrades/resource/tests/test_resource_v2.py`, không cần dữ liệu hay GPU |
| `results/` | Kết quả HotpotQA và NewsQA, bảng và hình |

- Tập test ở đây do Bách chia riêng, **không so trực tiếp** với điểm của các phần khác trong repo.
- `test_results.json` đã bỏ câu hỏi và đáp án chuẩn, nối lại bằng `qid` khi cần.
- Hai notebook ở `notebooks/finished/resource_v2_*` lấy code từ nhánh `bach/resource-efficiency-v2`, nên **đừng xóa nhánh đó**. Bản v1 nằm ở nhánh `bach/resource-efficiency`.
