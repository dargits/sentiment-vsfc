# Phân tích cảm xúc và chủ đề phản hồi tiếng Việt của sinh viên

Phân loại phản hồi của sinh viên theo **cảm xúc** và **chủ đề** bằng SVM, BiLSTM và PhoBERT, kèm ứng dụng web FastAPI.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Giới thiệu
Đồ án nhận một câu phản hồi tiếng Việt của sinh viên và trả về:
- nhãn **cảm xúc**: tiêu cực / trung tính / tích cực;
- nhãn **chủ đề**: giảng viên / chương trình đào tạo / cơ sở vật chất / khác;
- **xác suất** dự đoán của từng lớp.

Dữ liệu huấn luyện là UIT-VSFC (hơn 16.000 câu, nhãn mất cân bằng, lớp "trung tính" rất hiếm).
Ba mô hình được so sánh công bằng: **SVM + TF-IDF** (cơ sở), **BiLSTM** và **PhoBERT** (fine-tune);
mô hình tốt nhất được tích hợp vào ứng dụng web.

## Tính năng
Tiến độ: Giai đoạn 1 (dữ liệu, tiền xử lý, EDA) đã xong; các mục còn lại đang thực hiện theo [docs/SPEC.md](docs/SPEC.md).

- [x] Tải dữ liệu bằng script, tiền xử lý dùng chung (`src/preprocess.py`), EDA, kiểm thử tiền xử lý.
- [ ] Huấn luyện và đánh giá SVM, BiLSTM, PhoBERT (nhiều cấu hình, nhiều seed, xử lý mất cân bằng nhãn).
- [ ] Đánh giá trên test gốc và tập ~100 câu tự soạn; phân tích lỗi; đo thời gian/kích thước mô hình.
- [ ] Web: nhập 1 câu, tải CSV, bảng kết quả, thống kê cảm xúc theo chủ đề (biểu đồ), tải kết quả về.
- [ ] Xử lý lỗi đầu vào: rỗng, quá dài, CSV sai định dạng, không phải tiếng Việt.
- [ ] Đóng gói một Docker image, hướng dẫn triển khai EC2.

## Kiến trúc / luồng làm việc
1. Một bộ dữ liệu, một bước tiền xử lý duy nhất (`src/preprocess.py`) dùng chung cho train, đánh giá và app.
2. Ba mô hình đại diện ba hướng: máy học cổ điển (SVM), học sâu tuần tự (BiLSTM), mô hình tiền huấn luyện (PhoBERT).
3. Mô hình tốt nhất được nạp bởi `Predictor` và phục vụ qua FastAPI + giao diện web.

```
Local (code, EDA, SVM, app, test) -> GitHub -> Colab GPU (git pull, train BiLSTM/PhoBERT)
   -> lưu trọng số ra Drive/Hugging Face -> tải về models/ -> app + Docker -> EC2
```

## Cấu trúc thư mục
```
sentiment-vsfc/
├── README.md, LICENSE, AGENTS.md, requirements.txt, Dockerfile, docker-compose.yml, Makefile
├── data/        download.py, raw/ (không commit), custom/ (tập ~100 câu tự soạn)
├── notebooks/   01_eda, 02_svm, 03_bilstm, 04_phobert, 05_evaluation (notebook mỏng)
├── src/         config, utils, preprocess, abbreviations, data_loader, eda, models_*, train_*,
│                evaluate, error_analysis, benchmark, predictor
├── models/      svm/, bilstm/, phobert/ (log + trọng số; trọng số không commit)
├── app/         main, schemas, validators, stats, templates/, static/
├── tests/       test_preprocess, test_data_loader, test_predictor, test_api, test_performance
├── results/     file kết quả (csv/json/hình) sinh ra từ các script
└── docs/        SPEC, architecture, results, deploy_ec2, test_report, limitations, figures/
```

## Cài đặt & chạy nhanh
Yêu cầu Python 3.11. Các lệnh dưới đây đã chạy thành công trên Windows (PowerShell); trên Linux/macOS thay `.venv\Scripts\python.exe` bằng `.venv/bin/python`.

```powershell
# 1. Tạo môi trường ảo và cài thư viện (lần đầu mất vài phút vì có PyTorch)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Tải dữ liệu UIT-VSFC vào data/raw/ (không nằm trong repo)
.\.venv\Scripts\python.exe data/download.py

# 3. Chạy kiểm thử
.\.venv\Scripts\python.exe -m pytest tests/test_preprocess.py tests/test_data_loader.py -q

# 4. Khám phá dữ liệu: hình vào docs/figures/, số liệu vào results/eda_stats.json
.\.venv\Scripts\python.exe -m src.eda
```

Ghi chú:
- Bản ghim đầy đủ của môi trường đã kiểm chứng nằm ở `requirements-lock.txt`.
- Docker dùng PyTorch bản CPU (`requirements.txt`).
- **Huấn luyện học sâu trên Google Colab GPU (T4):** dùng `requirements-colab.txt` (**không** cài `requirements.txt` để giữ PyTorch CUDA sẵn có trên Colab), chạy qua notebook mỏng `notebooks/03_bilstm.ipynb` và `notebooks/04_phobert.ipynb` (quét 4 cấu hình với `seed=42` → chọn theo validation macro-F1 → chạy 3 seed `42 123 2024` và gộp `mean ± std`).
  - *Thời gian ước tính trên Colab T4 (ước tính, cần đo thực tế khi chạy):*
    - BiLSTM (quét 4 cấu hình + 3 seed): ~3–6 phút/bài toán (~6–12 phút cả cảm xúc & chủ đề).
    - PhoBERT (`vinai/phobert-base`, fp16 + padding động): ~3–5 phút/lần chạy 4 epoch; quét 4 cấu hình + 2 seed bổ sung khoảng ~20–30 phút/bài toán (~40–60 phút cả 2 bài toán).
- Các lệnh chạy web và Docker sẽ được bổ sung khi hoàn thành các giai đoạn tương ứng.

## Dữ liệu
- Nguồn: Hugging Face [`uitnlp/vietnamese_students_feedback`](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback)
  (UIT-VSFC, nhóm UIT NLP, ĐH Công nghệ Thông tin – ĐHQG-HCM). Tải bằng `python data/download.py`; dữ liệu không nằm trong repo.
- Chia tập theo bộ gốc: train 11.426 / validation 1.583 / test 3.166 câu.
- Giấy phép: dataset card ghi `license: unknown` → **không rõ**. Chỉ dùng cho mục đích học thuật; không tự khẳng định giấy phép.
- Trích dẫn: Kiet Van Nguyen, Vu Duc Nguyen, Phu X. V. Nguyen, Tham T. H. Truong, Ngan Luu-Thuy Nguyen.
  *UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis*. KSE 2018, tr. 19–24. doi:10.1109/KSE.2018.8573337
- Tập tự soạn (~100 câu, văn phong hiện nay): xem [data/custom/README.md](data/custom/README.md).

## Kết quả
_Sẽ cập nhật sau Giai đoạn 4._ Số liệu chỉ lấy từ file kết quả thật trong `results/` (xem `docs/results.md`).

## Hạn chế
Tách từ bằng `pyvi` (PhoBERT gốc dùng VnCoreNLP), dữ liệu một trường giai đoạn 2013–2016, giấy phép dữ liệu không rõ:
xem [docs/limitations.md](docs/limitations.md).

## Giấy phép
Mã nguồn phát hành theo giấy phép [MIT](LICENSE).
**Giấy phép MIT chỉ áp dụng cho mã nguồn của repo này, không áp dụng cho dữ liệu UIT-VSFC**;
dữ liệu thuộc về nhóm tác giả gốc, giấy phép không rõ và chỉ nên dùng cho mục đích học thuật.

## Tác giả và giảng viên hướng dẫn
- Tác giả: Bàn Hữu Sự
- Giảng viên hướng dẫn: _(điền họ tên)_
