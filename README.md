# Vietnamese Receipt KIE (MC-OCR 2021) — Finetune & Benchmark Qwen2.5-VL / Qwen3-VL

Project end-to-end **finetune QLoRA (4-bit)** bằng **Unsloth** trên bộ dữ liệu hóa đơn tiếng Việt **MC-OCR 2021** (`domixi1989/vietnamese-receipts-mc-ocr-2021`) để trích xuất thẳng ảnh hóa đơn ra **JSON 4 trường**:
- `SELLER`: Tên cửa hàng / đơn vị bán
- `ADDRESS`: Địa chỉ cửa hàng
- `TIMESTAMP`: Ngày giờ giao dịch
- `TOTAL_COST`: Tổng tiền thanh toán

Project được tối ưu cho **Google Colab Pro (`L4 24GB` / `A100 40GB`) + Google Drive**, benchmark công bằng giữa **3 model**:
1. `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit` (**Qwen3-VL-4B**)
2. `unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit` (**Qwen2.5-VL-7B**)
3. `unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit` (**Qwen3-VL-8B**)

---

## Cấu trúc thư mục

```text
e:\finetune/
├── src/
│   ├── __init__.py
│   ├── config.py        # Registry 3 model, hyperparams L4/A100 (effective batch size = 8), image size 768px
│   ├── prompts.py       # Prompt chuẩn tiếng Việt, Unsloth message builder, safe JSON parser
│   ├── data_utils.py    # Parse MC-OCR CSV -> JSON, sắp xếp polygon, chia train/val/test cố định, resize EXIF
│   └── metrics.py       # CER, Normalized Edit Similarity, Exact Match, TOTAL_COST Norm EM, bảng so sánh
├── notebooks/
│   ├── 01_prepare_dataset.ipynb      # Mount Drive, tải dataset qua kagglehub, EDA & tạo split cố định
│   ├── 02_train_and_eval_colab.ipynb # Zero-shot + QLoRA Finetune + Eval cho từng model (Colab Pro L4/A100)
│   └── 03_benchmark_and_report.ipynb # Tổng hợp bảng, vẽ 3 biểu đồ & Error Analysis (CPU)
├── tests/
│   └── test_pipeline.py # Unit tests cho toàn bộ pipeline & notebook validation
├── app.py               # Demo Gradio (upload ảnh -> JSON + bảng + latency)
├── requirements.txt
└── README.md
```

---

## Quy trình chạy trên Google Colab Pro (`L4 24GB` / `A100 40GB`)

### 1. Upload Project lên Google Drive
- Upload toàn bộ thư mục `finetune` lên Google Drive với đường dẫn:
  `MyDrive/mcocr_finetune` (tức `/content/drive/MyDrive/mcocr_finetune`).

### 2. Chạy Notebook 1 — Chuẩn bị dữ liệu (CPU, ~1 phút)
- Mở `notebooks/01_prepare_dataset.ipynb` bằng Google Colab (**Runtime → CPU**).
- Notebook tự động mount Google Drive, tải dataset `domixi1989/vietnamese-receipts-mc-ocr-2021` bằng `kagglehub`, chạy EDA và lưu cố định `train.jsonl`, `val.jsonl`, `test.jsonl` (`seed=42`, stratify theo `anno_image_quality`) vào `MyDrive/mcocr_finetune/data/prepared/`.

### 3. Chấm lại trên CPU

Chạy `python -m src.review` ở thư mục gốc. Lệnh đọc prediction và metadata đã lưu, kiểm tra ID và nhãn giữa các lượt, rồi tạo [bảng điểm](outputs/benchmark_review.md), [CSV](outputs/benchmark_review.csv) và [nhãn cần kiểm tra](outputs/labels_to_review.csv). Notebook 03 dùng cùng cách tính và vẽ biểu đồ trong `outputs/charts_review/`.

- Raw JSON đo tỷ lệ chuỗi gốc đọc được bằng JSON. Raw Schema yêu cầu đúng bốn khóa, giá trị là chuỗi hoặc null. Parse Success tính sau hậu xử lý.
- Cost digit EM dùng cùng phép chuẩn hóa tiền trên 95/116 nhãn có chữ số. Chỉ số chính vẫn giữ toàn bộ 116 mẫu. Đối chiếu ảnh gốc trước khi sửa nhãn.
- VRAM train và inference được lấy riêng từ metadata của từng lượt chạy.

### 4. Notebook 02 trên GPU (tùy chọn)

Mặc định `RUN_FINETUNE = False`, `RUN_ZEROSHOT = False`, `RUN_FINETUNED_EVAL = True`. Chạy notebook này sẽ sinh lại prediction bằng adapter trong outputs và cần GPU. Chọn `MODEL_KEYS = ['qwen3_4b']` nếu chỉ cần một model. Kết quả mới vào `outputs/reeval/<thời gian>/`.

Đặt giới hạn mẫu để chạy thử trong `outputs/smoke/<thời gian>/`. Muốn train mới, bật `RUN_FINETUNE` và dùng RUN_TAG riêng. Khi đánh giá lại, dùng đúng RUN_TAG của adapter. Báo cáo chính chỉ đọc các file trực tiếp trong outputs.

## Kiểm thử Local & Chạy Demo Gradio

Cài đặt các thư viện local (CPU):
```bash
pip install -r requirements.txt
```

Chạy unit tests kiểm tra toàn bộ parser, metrics và notebooks:
```bash
python -m unittest discover -s tests -v
```

Chạy Gradio Demo (cần môi trường có GPU NVIDIA + Unsloth):
```bash
python app.py
```
