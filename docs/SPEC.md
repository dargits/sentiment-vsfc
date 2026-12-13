# Đặc tả đồ án (tóm tắt từ đề cương)

## Bài toán
- Đầu vào: một câu phản hồi tiếng Việt của sinh viên.
- Đầu ra: nhãn cảm xúc (tiêu cực/trung tính/tích cực), nhãn chủ đề (giảng viên/chương trình đào tạo/cơ sở vật chất/khác), xác suất dự đoán.
- Dữ liệu: UIT-VSFC (>16.000 câu, nhãn mất cân bằng, lớp trung tính hiếm; một trường, 2013-2016, câu ngắn).
- Tập tự soạn: ~100 câu, văn phong hiện nay, gán nhãn thủ công, >= 1 người gán độc lập, tính Cohen's kappa.

## Tiêu chí thành công
- Mô hình tốt nhất: Accuracy >= 90% và macro-F1 >= 0,70 trên test UIT-VSFC.
- Web: phản hồi <= 3 giây/câu; 1.000 câu CSV <= 5 phút (CPU); cùng đầu vào cho cùng kết quả.

## Ba mô hình
1. SVM + TF-IDF (n-gram): mô hình cơ sở.
2. BiLSTM + embedding.
3. PhoBERT fine-tune.
Mỗi mô hình >= 3 cấu hình siêu tham số; xử lý mất cân bằng (trọng số lớp hoặc lấy mẫu lại);
mô hình học sâu chạy >= 2 seed, báo cáo mean ± std. Bài toán chủ đề (4 lớp) làm ít nhất cho mô hình tốt nhất.

## Đánh giá
Accuracy, Precision, Recall, F1 từng lớp, macro-F1, ma trận nhầm lẫn (mô hình tốt nhất).
So sánh: macro-F1, Accuracy, thời gian huấn luyện, thời gian suy luận, kích thước mô hình.
Phân tích lỗi >= 30 mẫu sai. So với kết quả đã công bố (nêu rõ điều kiện khác nhau).

## Ứng dụng web (FastAPI + giao diện)
- Nhập 1 câu -> nhãn cảm xúc, chủ đề, xác suất.
- Tải CSV -> bảng kết quả, thống kê tỷ lệ cảm xúc theo chủ đề (biểu đồ), tải kết quả về.
- Xử lý lỗi: rỗng, quá dài, CSV sai định dạng, không phải tiếng Việt -> thông báo rõ ràng.
- >= 15 ca kiểm thử kèm kết quả chạy. Có sơ đồ kiến trúc, hướng dẫn cài đặt/sử dụng.
- Đóng gói 1 Docker image; chạy được trên máy khác và trên EC2.

## Cấu trúc thư mục
```
sentiment-vsfc/
├── README.md, AGENTS.md, requirements.txt, Dockerfile, docker-compose.yml, Makefile
├── data/        download.py, raw/ (không commit), custom/ (tập 100 câu)
├── notebooks/   01_eda, 02_svm, 03_bilstm, 04_phobert, 05_evaluation (mỏng)
├── src/         config, utils, preprocess, data_loader, models_*, train_*, evaluate,
│                error_analysis, benchmark, predictor
├── models/      svm/, bilstm/, phobert/ (log + trọng số, trọng số không commit)
├── app/         main, schemas, validators, stats, templates/, static/
├── tests/       test_preprocess, test_predictor, test_api, test_performance
├── results/     file kết quả (csv/json/hình) sinh ra từ evaluate
└── docs/        SPEC, architecture, results, deploy_ec2, test_report, figures/
```

## Lộ trình (10 tuần)
1. Khảo sát dữ liệu, EDA, chọn công nghệ.
2. Yêu cầu, chuẩn hóa dữ liệu, `preprocess.py`.
3. SVM + TF-IDF.
4. BiLSTM; bắt đầu soạn tập 100 câu.
5. PhoBERT (Colab GPU); hoàn thành tập 100 câu.
6. Tinh chỉnh, nhiều seed, bài toán chủ đề.
7. Đánh giá, so sánh, phân tích lỗi.
8. Web API + giao diện + CSV + biểu đồ.
9. Docker, kiểm thử >= 15 ca, đo hiệu năng, xử lý lỗi.
10. Hoàn thiện báo cáo, slide, demo.

## Báo cáo (3 chương)
1. Tổng quan và cơ sở lý thuyết. 2. Phương pháp, mô hình, thiết kế hệ thống. 3. Thực nghiệm, đánh giá, kết luận.
