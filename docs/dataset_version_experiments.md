# Thí nghiệm theo phiên bản dữ liệu

## Các nhánh và đầu ra

| Phiên bản dữ liệu | Nhánh | Checkpoint local | Kết quả |
|---|---|---|---|
| b8ef6cf | feature/ml-baseline-dataset-b8ef6cf | models/baseline | results/baseline |
| c809c2e | experiment/ml-baseline-dataset-c809c2e | models/baseline_c809c2e | results/baseline_c809c2e |
| dfe212c (tỉ lệ tự nhiên) | experiment/baseline-natural-data | models/baseline_dfe212c | results/baseline_dfe212c |

Nhánh cũ tách từ main local b8ef6cf, commit pipeline/giao diện/kết quả là 75e3c49.
Nhánh mới tách từ origin/main c809c2e, nhận lại commit pipeline bằng cherry-pick
(8601966). Main local không bị sửa. Chưa push hai nhánh lên GitHub.
Checkpoint nằm trong models/ được gitignore nên không đi theo Git khi đổi nhánh;
cần giữ đúng đường dẫn phiên bản, không sao chép đè checkpoint cũ.
Giao diện demo hiện vẫn dùng models/baseline (phiên bản cũ).

## Lệnh đã chạy

```powershell
.\.venv\Scripts\python -m src.run_baseline all --model-dir models/baseline_c809c2e --output-dir results/baseline_c809c2e
.\.venv\Scripts\python -m src.compare_dataset_versions --old-ref b8ef6cf --new-ref c809c2e --old-results results/baseline --new-results results/baseline_c809c2e --output-dir results/comparison_b8ef6cf_c809c2e
```

Train tạo TF-IDF và estimator mới hoàn toàn cho mỗi lần thử tham số. Không gọi
joblib.load, warm_start hay partial_fit khi train. Evaluate chỉ nạp checkpoint
vừa sinh từ thư mục model-dir mới. Cấu hình, seed và phiên bản thư viện giống
lần cũ; tham số thắng được chọn lại trên validation cùng miền.

Dữ liệu mới bổ sung train_balanced nhưng lần so sánh này dùng train chuẩn như
lần cũ. Báo cáo so sánh nằm tại results/comparison_b8ef6cf_c809c2e/report.md;
các CSV bên cạnh ghi số ID thêm/bỏ, thay đổi nội dung/nhãn, phân bố lớp/nguồn,
chênh lệch metrics. Snapshot cũ được đọc trực tiếp từ Git, không tạo lại dữ liệu.

## Kết quả và diễn giải

Train mỗi miền tăng từ 25.485 lên 30.785 mẫu (+5.300). Đây không chỉ là thêm
dữ liệu: một số ID cũ bị thay thế do sampling. Tỷ lệ Negative/Neutral/Positive
chuyển từ khoảng 21,09%/8,40%/70,51% sang 40%/20%/40%.
Miền A có 8.004 mẫu tiki_book_extra; miền B có 10.957 mẫu foody.
Nhãn và text_ml của các ID còn chung không đổi. Validation/test giữ nguyên
ID, nội dung đầu vào và nhãn, dù một số file Parquet thay đổi byte.

Trên test gốc, Logistic Regression tăng Macro-F1 ở cả bốn chiều, LinearSVC
giảm ở cả bốn chiều. Trên test cân bằng, LinearSVC tăng cả bốn chiều còn LR
giảm cả bốn. Không thể kết luận dữ liệu mới luôn tốt hơn: kết quả phụ thuộc
mô hình và phân bố test. Chưa có kiểm định ý nghĩa thống kê; không quy toàn bộ
chênh lệch cho tăng số lượng mẫu vì nguồn và tỷ lệ nhãn cũng thay đổi.

## Kiểm chứng

15 tests baseline, inference, dataset và comparison đạt. Toàn bộ suite trước
khi thêm 2 tests comparison: 88 đạt, 2 lỗi ở tests/test_segment.py liên quan
Java/VnCoreNLP trên môi trường Windows hiện tại. Không sửa phần preprocessing
trong công việc này. Train/evaluate trên Parquet đã xử lý hoàn tất bình thường.

## Khi có phiên bản dữ liệu tiếp theo

Commit công việc hiện tại, fetch origin, tạo nhánh experiment/ml-baseline-dataset-<sha>
từ origin/main mới, đưa commit code baseline cần thiết sang nhánh đó. Train mới
với model-dir và output-dir riêng theo SHA; chạy compare_dataset_versions với
hai SHA và hai thư mục kết quả tương ứng. Không train vào thư mục checkpoint
cũ. Không dùng tập test để chọn cấu hình.

## Lần 2: c809c2e → dfe212c (dữ liệu tỉ lệ tự nhiên)

Nhánh experiment/baseline-natural-data tách từ main dfe212c. Code baseline và
kết quả cũ được đưa sang bằng cherry-pick 8601966, e8af7ee, 49e7e6e, không xung
đột. Dữ liệu data/processed ở dfe212c giống hệt 51a3175 (dfe212c chỉ thêm EDA).

```powershell
.\.venv\Scripts\python -m src.run_baseline all --model-dir models/baseline_dfe212c --output-dir results/baseline_dfe212c
.\.venv\Scripts\python -m src.compare_dataset_versions --old-ref c809c2e --new-ref dfe212c --old-results results/baseline_c809c2e --new-results results/baseline_dfe212c --output-dir results/comparison_c809c2e_dfe212c
```

Cùng cấu hình, seed, lưới tham số và phiên bản thư viện như lần 1 (provenance
ghi same_config và same_library_versions đều True). Train TF-IDF và estimator
mới hoàn toàn, chọn tham số lại trên validation cùng miền.

### Dữ liệu thay đổi gì

| | c809c2e | dfe212c |
|---|---|---|
| Train mỗi miền | 30.785 | 51.150 |
| Tỷ lệ Neg/Neu/Pos train | A và B cùng 40/20/40 | A 14,1/5,8/80,0; B 25,3/8,2/66,5 (giữ tỷ lệ tự nhiên của từng miền) |
| Test A / B | 6.288 / 3.121 | 6.393 / 6.393 |
| Nguồn train A | tiki_book 22.781 + tiki_book_extra 8.004 | chỉ tiki_book |
| Nguồn train B | res1 19.828 + foody 10.957 | res1 20.318 + foody 30.832 |

Val/test được chia lại từ đầu: A_test có 5.726/6.393 ID mới, B_test có
6.177/6.393 ID mới. Với các ID còn chung, nhãn và text_ml không đổi.

### Kết quả Macro-F1 trên test gốc

| Mô hình | Chiều | c809c2e | dfe212c | Mới − cũ |
|---|---|---:|---:|---:|
| LinearSVC | A→A | 0,6963 | 0,6881 | −0,0082 |
| LinearSVC | B→B | 0,7614 | 0,7750 | +0,0136 |
| LinearSVC | A→B | 0,6880 | 0,6811 | −0,0068 |
| LinearSVC | B→A | 0,5123 | 0,5688 | +0,0565 |
| Logistic Regression | A→A | 0,6997 | 0,6853 | −0,0144 |
| Logistic Regression | B→B | 0,7627 | 0,7580 | −0,0047 |
| Logistic Regression | A→B | 0,6809 | 0,6877 | +0,0069 |
| Logistic Regression | B→A | 0,5150 | 0,5735 | +0,0584 |

Bảng đầy đủ (gồm test cân bằng): results/comparison_c809c2e_dfe212c/report.md
và results/baseline_dfe212c/metrics/summary.md.

### Diễn giải

- B→A cải thiện rõ nhất (+5,7 đến +5,8 điểm). Mức giảm khi đổi miền của mô hình
  train trên B (in-domain − cross-domain, test gốc) giảm từ khoảng 0,25 xuống
  0,18–0,21.
- A→B gần như không bị giảm (LR: −0,0024, tức cross-domain nhỉnh hơn in-domain),
  cùng xu hướng bất đối xứng mà nhánh PhoBERT ghi nhận.
- Train lệch lớp nên 3/4 mô hình chọn class_weight="balanced" trên validation
  (lần 1 chỉ có LinearSVC B chọn balanced). LR B chọn C=10.
- Không kết luận được dữ liệu mới tốt hơn hay kém hơn: tập test cũng đổi (ID,
  kích thước, tỷ lệ lớp), nên chênh lệch gồm cả thay đổi train lẫn thay đổi
  đề thi. Một seed, chưa kiểm định ý nghĩa thống kê.

### So với PhoBERT

Kết quả PhoBERT hiện có (nhánh member3-phobert, results/metrics/phobert_results.csv)
được train/test trên biến thể "full" của 9a26103: test 7.950 mẫu/miền, tỷ lệ
24,8/8,3/67,0 cho cả hai miền. Biến thể này đã bị xoá ở 51a3175. Baseline lần 1
(c809c2e) và lần 2 (dfe212c) đều dùng test khác với PhoBERT, nên chưa so trực
tiếp được. Muốn so công bằng, hai bên phải đánh giá trên cùng tập test, ví dụ
PhoBERT chạy lại trên dfe212c.

### Kiểm chứng

88 tests đạt; 2 lỗi ở tests/test_segment.py (Java/VnCoreNLP trên Windows, như
lần 1). tests/test_run_relabel_api.py lỗi khi thu thập test vì main đã xoá
docs/relabel_prompt.md mà scripts/run_relabel_api.py vẫn đọc file này lúc
import; lỗi có sẵn trên main, không liên quan baseline, không sửa ở nhánh này.
Giao diện demo vẫn dùng models/baseline (phiên bản b8ef6cf).
