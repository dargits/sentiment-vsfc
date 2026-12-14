---
name: git-commit
description: Dùng khi người dùng yêu cầu commit, tạo nhánh, push, merge hoặc gắn tag; thực hiện quy trình Git của dự án theo CONTRIBUTING.md.
---

# git-commit

Mục tiêu: tạo các commit sạch theo CONTRIBUTING.md. Chỉ COMMIT, không push.

1. Đọc lại `CONTRIBUTING.md` ở thư mục gốc repo (mục 1, 2, 5, 6).
2. Chạy `git status` và `git diff --stat`. Liệt kê file thay đổi.
3. Kiểm tra file cấm: `.venv/`, `data/raw/`, `*.joblib`, `*.pt`, `*.bin`, `*.safetensors`, `*.pkl`, `.env`, khóa/token, thông tin cá nhân, file > 50 MB. Nếu thấy, DỪNG và báo; không commit.
4. Chạy `.venv\Scripts\python.exe -m pytest`. Nếu có test đỏ, DỪNG và báo lỗi.
5. Chạy `git branch --show-current`. Nếu đang ở `main`, tạo nhánh theo mục 1 (`<loại>/<mô-tả>`, ví dụ `feat/svm-baseline`) rồi chuyển sang nhánh đó.
6. Nhóm thay đổi thành các commit nhỏ, mỗi commit một việc theo module. Đề xuất danh sách commit (file + message theo Conventional Commits, dòng đầu <= 72 ký tự) và HỎI người dùng duyệt trước khi chạy. Chỉ bỏ qua bước hỏi nếu người dùng đã nói "cứ làm luôn".
7. Với mỗi commit: `git add <file cụ thể>` (không dùng `git add .`), kiểm tra `git diff --staged --stat`, rồi `git commit -m "<message>"`.
8. Kết thúc bằng `git log --oneline -n 10` và `git status`. Báo cáo kết quả.
9. KHÔNG push, merge, tag. Nhắc người dùng: muốn đẩy lên thì gõ yêu cầu push rõ ràng.
