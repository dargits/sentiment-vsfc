# Hướng dẫn cho agent viết code

Đọc `docs/SPEC.md` trước khi viết bất cứ thứ gì. Quy tắc:
1. Mỗi file có dòng `TODO(agent)` mô tả nhiệm vụ; thay bằng code thật.
2. Tiền xử lý chỉ có MỘT nơi: `src/preprocess.py`. Train và app đều import từ đó. Không viết lại ở nơi khác.
3. Chỉ dùng MỘT thư viện tách từ cho toàn dự án.
4. Mọi script train: có `--seed`, `--out`, ghi `log.json` (seed, siêu tham số, chỉ số, thời gian).
5. Tách train/val/test, không rò rỉ dữ liệu. Không dùng test để chọn siêu tham số.
6. Notebook mỏng: chỉ gọi script trong `src/`.
7. Không commit dữ liệu thô, trọng số lớn, khóa/token, thông tin cá nhân.
8. Ghim phiên bản trong `requirements.txt`.
9. Làm theo thứ tự tuần trong `docs/SPEC.md` mục "Lộ trình".
