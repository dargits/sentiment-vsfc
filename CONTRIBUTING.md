# Quy tắc làm việc với Git

Tài liệu này quy định cách đặt tên nhánh, viết commit, mở Pull Request và gắn tag cho repo
`sentiment-vsfc`. Áp dụng cho cả người và agent (AI) viết code. Mô hình dùng là
**GitHub Flow**: gọn, phổ biến trong production, phù hợp dự án 1 người.

---

## 1. Mô hình nhánh

| Nhánh | Vai trò | Quy tắc |
|---|---|---|
| `main` | Luôn ở trạng thái chạy được, là bản "ổn định" | **Không commit trực tiếp** (trừ sửa lỗi chính tả tài liệu). Chỉ nhận code qua Pull Request. |
| `feat/...`, `fix/...`, ... | Nhánh làm việc ngắn hạn, tách từ `main` | Sống vài ngày, xong thì merge và xóa. |

Luồng chuẩn:

```
main ──●────────────●───────────●──── (luôn chạy được, gắn tag theo mốc)
        \          /  \         /
         feat/svm-baseline   feat/bilstm
```

Vì sao không dùng Git Flow đầy đủ (develop, release, hotfix)? Đồ án chỉ có một người và
không phát hành nhiều phiên bản song song, nên nhiều nhánh dài hạn chỉ thêm việc.

### Đặt tên nhánh
`<loại>/<mô-tả-ngắn-viết-thường-nối-bằng-gạch>`

| Loại | Dùng khi | Ví dụ |
|---|---|---|
| `feat` | Thêm chức năng | `feat/phobert-training` |
| `fix` | Sửa lỗi | `fix/preprocess-idempotent` |
| `docs` | Chỉ sửa tài liệu | `docs/readme-results` |
| `refactor` | Đổi cấu trúc code, không đổi hành vi | `refactor/evaluate-module` |
| `test` | Thêm/sửa test | `test/api-edge-cases` |
| `chore` | Cấu hình, phụ thuộc, công cụ | `chore/pin-requirements` |
| `exp` | Thử nghiệm có thể bỏ | `exp/char-ngram-tfidf` |

---

## 2. Quy tắc commit (Conventional Commits)

### Định dạng
```
<loại>(<phạm vi>): <mô tả ngắn>

<thân: giải thích VÌ SAO, không lặp lại code làm gì>   (tùy chọn)

<chân: Refs #12, BREAKING CHANGE: ...>                  (tùy chọn)
```

- **Dòng đầu <= 72 ký tự**, viết ở thể mệnh lệnh, không chấm cuối câu.
- **Phạm vi** (tùy chọn) là module bị tác động: `data`, `preprocess`, `svm`, `bilstm`,
  `phobert`, `evaluate`, `app`, `docker`, `tests`, `docs`.
- Tiếng Việt hay tiếng Anh đều được, **chọn một và dùng nhất quán**. Khuyến nghị: phần
  `loại(phạm vi)` giữ tiếng Anh, mô tả bằng tiếng Việt không dấu hoặc có dấu đều được.
- **Mỗi commit làm đúng một việc** và để repo vẫn chạy được (test không vỡ).

### Bảng loại commit

| Loại | Ý nghĩa |
|---|---|
| `feat` | Thêm chức năng mới |
| `fix` | Sửa lỗi |
| `docs` | Tài liệu |
| `style` | Định dạng, không đổi logic (format, khoảng trắng) |
| `refactor` | Tái cấu trúc code |
| `perf` | Cải thiện hiệu năng |
| `test` | Thêm/sửa test |
| `build` | Docker, requirements, đóng gói |
| `ci` | Cấu hình CI (GitHub Actions) |
| `chore` | Việc vặt: .gitignore, dọn dẹp |
| `revert` | Hoàn tác commit trước |

### Ví dụ đúng cho dự án này
```
feat(data): thêm script tải UIT-VSFC từ Hugging Face
feat(svm): huấn luyện TF-IDF + LinearSVC cho bài toán cảm xúc
fix(preprocess): giữ dấu gạch nối khi tách từ lần hai (idempotent)
refactor(evaluate): tách hàm tính macro-F1 dùng chung cho các mô hình
test(app): thêm ca CSV sai định dạng và câu rỗng
docs(results): cập nhật bảng so sánh 3 mô hình
build(docker): dùng PyTorch CPU để giảm kích thước image
chore: bỏ model.joblib khỏi theo dõi của Git
```

### Ví dụ sai (và cách sửa)
| Sai | Vì sao | Sửa |
|---|---|---|
| `update` | Không nói gì | `feat(svm): thêm quét siêu tham số` |
| `fix bug` | Bug nào? | `fix(app): trả lỗi 422 khi văn bản rỗng` |
| `Giai đoạn 2` | Gộp nhiều việc | Tách thành vài commit nhỏ theo module |
| `final final v3` | Không có thông tin | Mô tả đúng thay đổi |

### Commit lớn và commit thân dài
Nếu thay đổi cần giải thích (đánh đổi, lựa chọn), viết phần thân:
```
feat(svm): dùng class_weight=balanced

Lớp trung tính chỉ chiếm ~4,3% tập train. Bật balanced tăng F1 lớp này
từ 0,37 lên 0,46 trên validation, accuracy gần như không đổi.
```

---

## 3. Quy trình làm một thay đổi

```bash
git switch main
git pull origin main                      # luôn bắt đầu từ main mới nhất
git switch -c feat/bilstm-training        # tạo nhánh làm việc

# ... viết code, chạy pytest ...

git add src/models_bilstm.py src/train_bilstm.py tests/test_bilstm.py
git status                                # đọc lại danh sách sẽ commit
git commit -m "feat(bilstm): thêm mô hình và script huấn luyện"

git push -u origin feat/bilstm-training
# Mở Pull Request trên GitHub -> tự review -> Squash and merge vào main -> xóa nhánh
git switch main && git pull
git branch -d feat/bilstm-training
```

- Ưu tiên `git add <file cụ thể>` thay vì `git add .` để tránh kéo file không mong muốn.
- **Luôn chạy `git status` và `git diff --staged` trước khi commit.**
- Chạy `pytest` trước khi push. Test đỏ thì không merge.

### Pull Request
- Tiêu đề theo đúng định dạng commit (`feat(bilstm): ...`).
- Phần mô tả ghi: làm gì, vì sao, cách kiểm tra, ảnh/bảng kết quả nếu có.
- Dự án 1 người: **tự review** diff trên GitHub trước khi merge (thường phát hiện được file sót).
- Cách merge: **Squash and merge** để `main` có lịch sử gọn, một PR = một commit sạch.

---

## 4. Gắn tag theo mốc

Gắn tag trên `main` khi hoàn thành mỗi giai đoạn, dạng `v<chính>.<phụ>-<tên>`:

| Tag | Mốc |
|---|---|
| `v0.1-data` | Dữ liệu, tiền xử lý, EDA |
| `v0.2-svm` | SVM + TF-IDF, evaluate |
| `v0.3-deep` | BiLSTM, PhoBERT |
| `v0.4-eval` | Đánh giá, so sánh, phân tích lỗi |
| `v0.5-web` | API và giao diện |
| `v1.0` | Bản nộp: Docker, kiểm thử, tài liệu |

```bash
git tag -a v0.2-svm -m "Hoàn thành SVM + TF-IDF và evaluate"
git push origin v0.2-svm
```

---

## 5. Tuyệt đối KHÔNG commit

- `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`
- Dữ liệu thô (`data/raw/*`) và trọng số mô hình (`*.joblib`, `*.pt`, `*.bin`,
  `*.safetensors`, `*.pkl`). Trọng số để ngoài Git (Drive/Hugging Face).
- Khóa, token, mật khẩu, tệp `.env`.
- Thông tin cá nhân: số điện thoại, email, file đề cương `.docx`.
- File lớn hơn 50 MB (GitHub chặn từ 100 MB).

Lỡ commit nhầm một file nhạy cảm: **không chỉ xóa file rồi commit lại**, vì nội dung vẫn
nằm trong lịch sử. Xóa khỏi lịch sử bằng `git filter-repo`, đổi (thu hồi) khóa/token nếu
đã lộ, rồi `git push --force-with-lease`. Làm ngay trước khi người khác kịp clone.

---

## 6. Quy tắc riêng cho agent (AI)

- Agent **không chạy `git commit`, `git push`, `git tag`** trừ khi người dùng yêu cầu rõ.
  Agent chỉ viết code và báo danh sách file đã đổi để người dùng tự commit.
- Khi đề xuất commit, agent gợi ý sẵn message theo chuẩn mục 2 và tách theo module.
- Không dùng lệnh phá hoại lịch sử (`git reset --hard`, `git push --force`,
  `git clean -fd`) khi chưa được cho phép.
- Không sửa `main` trực tiếp; mỗi giai đoạn làm trên một nhánh riêng (xem bảng dưới).

| Giai đoạn | Nhánh gợi ý |
|---|---|
| 1. Dữ liệu + tiền xử lý | `feat/data-preprocess` |
| 2. SVM | `feat/svm-baseline` |
| 3. BiLSTM, PhoBERT | `feat/deep-models` |
| 4. Đánh giá | `feat/evaluation` |
| 5. Web | `feat/web-app` |
| 6. Docker, test, tài liệu | `feat/docker-docs` |

---

## 7. Cấu hình hữu ích (tùy chọn)

Đặt mẫu commit để Git nhắc định dạng mỗi lần commit:

```bash
# tạo file .gitmessage (ở thư mục gốc) với nội dung:
#   <loại>(<phạm vi>): <mô tả ngắn, <= 72 ký tự>
#
#   <vì sao thay đổi?>
git config commit.template .gitmessage
```

Thiết lập chung nên có:
```bash
git config user.name  "Tên của bạn"
git config user.email "email-github-của-bạn"
git config pull.rebase false
git config init.defaultBranch main
```

Nên bật bảo vệ nhánh `main` trên GitHub: **Settings → Branches → Add rule**, tích
*Require a pull request before merging*. Khi thêm CI (`.github/workflows/ci.yml`), bật
thêm *Require status checks to pass* để test đỏ không merge được.

---

## 8. Kiểm tra nhanh trước khi commit

- [ ] `pytest` qua toàn bộ
- [ ] `git status` không có file lạ (.venv, data/raw, trọng số, .env)
- [ ] Mỗi commit một việc, message đúng định dạng
- [ ] Không có số liệu bịa trong tài liệu; mọi con số lấy từ `results/`
- [ ] Đã cập nhật `README.md` / `docs/` nếu hành vi thay đổi