# Phân tích cảm xúc và chủ đề phản hồi tiếng Việt của sinh viên

Đồ án: phân loại phản hồi sinh viên (UIT-VSFC) theo **cảm xúc** (tiêu cực/trung tính/tích cực)
và **chủ đề** (giảng viên/chương trình đào tạo/cơ sở vật chất/khác) bằng SVM+TF-IDF, BiLSTM, PhoBERT;
tích hợp mô hình tốt nhất vào ứng dụng web FastAPI.

> README này là khung. Agent điền đầy đủ sau khi có code: cài đặt, cách chạy, kết quả chính.

## Ý tưởng tổng thể
1. Một bộ dữ liệu, một bước tiền xử lý duy nhất (`src/preprocess.py`) dùng chung cho train và app.
2. Ba mô hình đại diện ba hướng: máy học cổ điển (SVM), học sâu tuần tự (BiLSTM), mô hình tiền huấn luyện (PhoBERT).
3. Đánh giá công bằng trên test gốc và tập ~100 câu tự soạn, so sánh và phân tích lỗi.
4. Mô hình tốt nhất được nạp bởi `Predictor` và phục vụ qua FastAPI + giao diện web.
5. Đóng gói một Docker image, chạy trên EC2.

## Luồng làm việc
Local (viết code, EDA, SVM, app, test) -> GitHub -> Colab GPU (`git pull`, train PhoBERT/BiLSTM)
-> lưu trọng số ra Drive/Hugging Face -> tải về `models/` -> app + Docker.

## Cấu trúc
Xem `docs/SPEC.md`.

## Dữ liệu và giấy phép
- Nguồn: Hugging Face [`uitnlp/vietnamese_students_feedback`](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback)
  (UIT-VSFC, nhóm UIT NLP, ĐH Công nghệ Thông tin – ĐHQG-HCM). Tải bằng `python data/download.py`; dữ liệu không nằm trong repo.
- Giấy phép: dataset card ghi `license: unknown` → **không rõ**. Chỉ dùng cho mục đích học thuật; không tự khẳng định giấy phép.
- Trích dẫn: Kiet Van Nguyen, Vu Duc Nguyen, Phu X. V. Nguyen, Tham T. H. Truong, Ngan Luu-Thuy Nguyen.
  *UIT-VSFC: Vietnamese Students' Feedback Corpus for Sentiment Analysis*. KSE 2018, tr. 19–24. doi:10.1109/KSE.2018.8573337
- Hạn chế (tách từ pyvi so với VnCoreNLP của PhoBERT, dữ liệu 2013–2016): xem [docs/limitations.md](docs/limitations.md).

## Cài đặt / Chạy
TODO(agent)

## Kết quả chính
TODO(agent)
