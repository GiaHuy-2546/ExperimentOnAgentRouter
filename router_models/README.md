# `router_models/` — Pretrained `RouterGNN` Checkpoints

Thư mục này lưu trọn bộ **16 mạng `RouterGNN` đã huấn luyện** tương ứng với **4 tổ hợp cấu hình × 4 bộ dữ liệu QA** (`hotpotqa`, `newsqa`, `vimqa`, `viquad`):

1. **`small_model/original/`** — Code gốc (`SPECS['original']`, KG 24 LLM calls) trên **4 LLM nhỏ** (`qwen2p5_3b`, `llama3p2_3b`, `gemma2_2b`, `phi3p5_mini`).
2. **`small_model/improved/`** — Code cải tiến (`SPECS['upgraded']`, KG `zero_llm`) trên **4 LLM nhỏ**.
3. **`large_model/original/`** — Code gốc (`SPECS['original']`, KG 24 LLM calls) trên **4 LLM lớn theo paper** (`qwen2p5_7b`, `llama3_8b`, `mixtral_8x7b`, `gpt_oss_20b`).
4. **`large_model/improved/`** — Code cải tiến (`SPECS['upgraded']`, KG `zero_llm`) trên **4 LLM lớn theo paper**.

> Tất cả checkpoint được lưu ở định dạng **FP16** (tổng dung lượng **118.00 MB** / 16 file) để gọn nhẹ trên GitHub. Đã kiểm chứng round-trip reload về FP32 cho sai số xác suất lớn nhất chỉ **`0.000006 – 0.000106`**.

---

## 1. Cấu trúc thư mục

```text
router_models/
├── README.md
├── metadata.json                # Metadata chi tiết của cả 16 checkpoint
├── small_model/
│   ├── original/                # 4 LLM nhỏ + RouterGNN gốc (3,549,335 params, 6.80 MB/file)
│   │   ├── hotpotqa.pt
│   │   ├── newsqa.pt
│   │   ├── vimqa.pt
│   │   └── viquad.pt
│   └── improved/                # 4 LLM nhỏ + RouterGNN improved (4,147,365 params, 7.95 MB/file)
│       ├── hotpotqa.pt
│       ├── newsqa.pt
│       ├── vimqa.pt
│       └── viquad.pt
└── large_model/
    ├── original/                # 4 LLM lớn + RouterGNN gốc (3,549,335 params, 6.80 MB/file)
    │   ├── hotpotqa.pt
    │   ├── newsqa.pt
    │   ├── vimqa.pt
    │   └── viquad.pt
    └── improved/                # 4 LLM lớn + RouterGNN improved (4,147,365 params, 7.95 MB/file)
        ├── hotpotqa.pt
        ├── newsqa.pt
        ├── vimqa.pt
        └── viquad.pt
```

---

## 2. Cấu hình huấn luyện

- **Quy trình chia dữ liệu:** Passage-disjoint **fold `0`** của 5-fold CV (`seed=42`, `val_share=0.125` trên phần non-test — xấp xỉ `70% train / 10% val early-stop / 20% test`).
  - `hotpotqa` (700 câu): `490 / 70 / 140`
  - `newsqa` (510 câu): `357 / 51 / 102`
  - `vimqa` (698 câu): `488 / 70 / 140`
  - `viquad` (700 câu): `489 / 71 / 140`
- **Khác biệt giữa `original` và `improved`:**

| Thành phần | `original` (`SPECS['original']`) | `improved` (`SPECS['upgraded']`) |
| :--- | :--- | :--- |
| Xây đồ thị KG | `kg_links.parquet` (24 LLM calls/câu) | `zero_llm` (0 LLM call/câu) |
| Edge types / `REL` | 8 edge types, 1 chiều | 10 edge types, `REL` 2 chiều |
| Embedding / đặc trưng | `id_only` | `rich` + 12-dim `struct_feat` |
| Kiến trúc RouterGNN | `use_instance_norm=True`, `fix_edge_order=False` | `fix_edge_order=True`, `factorized=True`, `online_type=True`, `learnable_temp=True`, `use_residual=True` |
| Huấn luyện | `lr=1e-4`, `epochs=10`, `tau=0.25`, `batch=8`, `val_metric=vote_f1` | `lr=3e-4`, `epochs=20`, `tau=0.20`, `batch=8`, `cosine`, `disagreement=True`, `type_ce=0.25`, `bb_entropy=0.06`, `cost=0.08`, `val_metric=expected_f1` |
| Tham số / Dung lượng | `3,549,335` (`6.80 MB` FP16) | `4,147,365` (`7.95 MB` FP16) |

> **Lưu ý:** Điểm trong bảng dưới là kết quả đánh giá trên **fold `0` (`seed=42`)** của riêng từng checkpoint đã lưu. Để xem kết quả đầy đủ **3 seeds × 5-fold CV**, chuyển giao liên tập và ablation, xem thư mục [`results/`](../results/).

---

## 3. Kết quả chi tiết của 16 checkpoint (Held-out Fold 0 Test Set)

### `small_model` (4 LLM nhỏ: `qwen2p5_3b`, `llama3p2_3b`, `gemma2_2b`, `phi3p5_mini`)

| Mode | Dataset | Best Ep | K=1 F1/EM | K=3 F1/EM | K=5 F1/EM | K=10 F1/EM | K=24 F1/EM | FP16 Max Diff |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `original` | `hotpotqa` | 3/10 | 69.40 / 59.29 | 69.62 / 57.86 | 69.88 / 58.57 | **70.03** / 58.57 | 68.70 / 57.14 | `2.1e-5` |
| `improved` | `hotpotqa` | 7/20 | 66.96 / 54.29 | 68.63 / 55.71 | 68.34 / 55.71 | 67.03 / 54.29 | **69.41** / 57.14 | `2.9e-5` |
| `original` | `newsqa` | 8/10 | 58.25 / 37.25 | 56.02 / 35.29 | 58.52 / 40.20 | 59.30 / 40.20 | **60.56** / 42.16 | `7.5e-5` |
| `improved` | `newsqa` | 15/20 | 59.23 / 40.20 | 58.59 / 41.18 | **60.27** / 41.18 | 58.54 / 39.22 | 60.02 / 40.20 | `5.9e-5` |
| `original` | `vimqa` | 5/10 | 63.73 / 52.86 | 63.69 / 53.57 | 65.08 / 54.29 | 65.40 / 53.57 | **69.34** / 57.86 | `6.0e-6` |
| `improved` | `vimqa` | 18/20 | 66.48 / 54.29 | 66.57 / 54.29 | 63.72 / 50.71 | 66.37 / 54.29 | **67.49** / 55.71 | `1.1e-4` |
| `original` | `viquad` | 6/10 | 70.41 / 32.86 | 70.95 / 39.29 | 71.37 / 38.57 | 71.21 / 39.29 | **72.16** / 40.00 | `5.3e-5` |
| `improved` | `viquad` | 2/20 | 69.36 / 38.57 | 69.18 / 38.57 | 70.26 / 38.57 | **72.38** / 39.29 | 69.84 / 39.29 | `1.4e-5` |

### `large_model` (4 LLM lớn theo paper: `qwen2p5_7b`, `llama3_8b`, `mixtral_8x7b`, `gpt_oss_20b`)

| Mode | Dataset | Best Ep | K=1 F1/EM | K=3 F1/EM | K=5 F1/EM | K=10 F1/EM | K=24 F1/EM | FP16 Max Diff |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `original` | `hotpotqa` | 1/10 | 81.84 / 70.71 | 81.48 / 70.00 | **83.59** / 72.14 | 81.83 / 71.43 | 81.04 / 70.71 | `5.1e-5` |
| `improved` | `hotpotqa` | 1/20 | 81.79 / 68.57 | **83.21** / 71.43 | 82.52 / 70.71 | 82.40 / 71.43 | 80.56 / 69.29 | `9.0e-6` |
| `original` | `newsqa` | 6/10 | 57.55 / 36.27 | 60.20 / 41.18 | 61.22 / 42.16 | 61.72 / 42.16 | **62.20** / 44.12 | `3.8e-5` |
| `improved` | `newsqa` | 4/20 | 63.05 / 43.14 | 63.46 / 43.14 | **63.51** / 42.16 | 62.91 / 43.14 | 62.62 / 44.12 | `2.6e-5` |
| `original` | `vimqa` | 3/10 | 80.60 / 67.86 | 81.07 / 67.86 | 80.47 / 67.14 | **81.38** / 67.14 | 80.43 / 65.71 | `1.3e-5` |
| `improved` | `vimqa` | 3/20 | 78.72 / 65.00 | 78.81 / 64.29 | 79.49 / 65.00 | **79.73** / 65.00 | 76.24 / 62.14 | `1.9e-5` |
| `original` | `viquad` | 3/10 | 70.52 / 39.29 | 71.05 / 40.00 | **72.37** / 39.29 | 71.90 / 40.00 | 72.02 / 39.29 | `2.3e-5` |
| `improved` | `viquad` | 4/20 | 70.07 / 35.71 | 70.15 / 33.57 | 71.74 / 39.29 | 71.71 / 39.29 | **74.13** / 42.86 | `1.5e-5` |

---

## 4. Định dạng bên trong mỗi file `.pt`

Mỗi file `.pt` chứa một dictionary tự đầy đủ (không cần tra cứu config ngoài):

- `state_dict`: trọng số `RouterGNN` lưu ở `float16` (ép về `float32` khi load).
- `model_kwargs`: đầy đủ tham số để khởi tạo lại đúng kiến trúc bằng `build_router_model()` (`arch`, `in_dim`, `hid_dim`, `num_layers`, `metadata`, `bb_vocab`, `role_vocab`, `struct_feat_dim`, ...).
- `train_config`: toàn bộ siêu tham số huấn luyện (`lr`, `epochs`, `batch`, `tau`, `val_metric`, `type_ce`, `bb_entropy`, `cost`, ...).
- `agent_names`: danh sách có thứ tự 24 agent ID tương ứng với 24 logits đầu ra.
- `seed`, `fold`, `val_share`, `n_train`, `n_val`, `n_test`, `num_params`.
- `best_epoch`, `best_val_score`, `val_curve`, `test_metrics`, `fp16_max_prob_diff`.

---

## 5. Cách load và chạy suy luận (Inference)

```python
import sys
import torch

sys.path.insert(0, "improved")
from agentrouter_train.model import build_router_model

def load_router(ckpt_path: str, device: str = "cpu"):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    kw = dict(ckpt["model_kwargs"])
    arch = kw.pop("arch")
    kw["metadata"] = (
        list(kw["metadata"][0]),
        [tuple(et) for et in kw["metadata"][1]],
    )
    model = build_router_model(arch, **kw).to(device).eval()
    sd = {
        k: (v.float() if v.is_floating_point() else v)
        for k, v in ckpt["state_dict"].items()
    }
    model.load_state_dict(sd)
    return model, ckpt["agent_names"], ckpt

model, agent_names, meta = load_router("router_models/large_model/improved/hotpotqa.pt", device="cuda")
print(f"Loaded {meta['profile']}/{meta['mode']}/{meta['task']} | K24 F1={meta['test_metrics']['K=24']['f1']}")

# Với một PyG HeteroData graph `g` đã xây bằng `to_hetero(...)`:
with torch.no_grad():
    probs = torch.softmax(model(g)["logits"], dim=-1)  # shape: [24]
    top_idx = torch.topk(probs, k=5).indices.tolist()
    top_agents = [(agent_names[i], round(float(probs[i]), 4)) for i in top_idx]
print("Top-5 agents:", top_agents)
```

---

## 6. Cách huấn luyện lại từ đầu

Đảm bảo đã tải đủ câu hỏi (`python improved/scripts/get_questions.py`), sau đó chạy:

```bash
python -u improved/scripts/train_and_save_routers.py
```

Script chạy mất khoảng **~15 phút** trên GPU `GTX 1050 Ti` (hoặc **~2–3 phút** trên `T4`/`L4`), tự động train, kiểm tra round-trip FP16, lưu 16 file `.pt` và cập nhật `metadata.json`.
