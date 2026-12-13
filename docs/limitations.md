# Hạn chế đã biết (đưa vào báo cáo)

## Tách từ: pyvi thay cho VnCoreNLP
- Toàn dự án dùng **một** bộ tách từ: `pyvi` (`ViTokenizer`), không cần Java, cài được bằng pip.
- PhoBERT (`vinai/phobert-base`) được tiền huấn luyện trên văn bản tách bằng **VnCoreNLP (RDRSegmenter)**.
  Dùng `pyvi` cho đầu vào PhoBERT làm ranh giới từ lệch đôi chút so với lúc tiền huấn luyện,
  có thể làm giảm nhẹ chất lượng so với kết quả đã công bố. Đây là chủ ý đánh đổi để dùng
  một pipeline duy nhất, nhẹ, chạy được trong Docker/EC2 trên CPU.
- Bước tiền xử lý (hạ chữ thường, chuẩn hóa...) điều khiển bằng `PreprocessConfig` trong
  `src/preprocess.py`, nên có thể thử lại cấu hình khác cho PhoBERT mà không sửa code.

## Dữ liệu
- UIT-VSFC: một trường, giai đoạn 2013–2016, câu ngắn; văn phong khác phản hồi hiện nay.
  Vì vậy có thêm tập tự soạn (~100 câu) để kiểm tra khả năng tổng quát.
- Giấy phép trên dataset card Hugging Face là `unknown`; chỉ dùng cho mục đích học thuật.
