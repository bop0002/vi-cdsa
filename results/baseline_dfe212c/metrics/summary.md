# Kết quả đánh giá mô hình

Bộ kết quả: `baseline_dfe212c` · Nguồn: [summary.csv](summary.csv).

A = đánh giá sách Tiki; B = đánh giá nhà hàng. Chiều đọc: **miền train → miền test**.
A→A, B→B: cùng miền. A→B, B→A: khác miền.

Điểm số hiển thị trên thang **0–100%**, làm tròn 2 chữ số thập phân.
**Accuracy** là tỷ lệ dự đoán đúng. **Macro-F1** là trung bình F1 của ba lớp, không phải tỷ lệ dự đoán đúng.
CSV gốc giữ nguyên độ chính xác số liệu. Không train hoặc đánh giá lại để tạo bảng này.

## Test gốc

### So sánh nhanh: Accuracy và Macro-F1

| Train → Test | Số mẫu test | LR · Accuracy | SVC · Accuracy | LR · Macro-F1 | SVC · Macro-F1 |
|---|---:|---:|---:|---:|---:|
| A→A | 6,393 | 84.98% | 88.32% | 68.53% | 68.81% |
| B→B | 6,393 | 89.44% | 89.07% | 75.80% | 77.50% |
| A→B | 6,393 | 81.39% | 84.08% | 68.77% | 68.11% |
| B→A | 6,393 | 78.84% | 76.33% | 57.35% | 56.88% |

### Logistic Regression · Chi tiết

| Train → Test | Precision (macro) | Recall (macro) | F1 (weighted) | Thời gian dự đoán cả tập |
|---|---:|---:|---:|---:|
| A→A | 65.45% | 74.88% | 86.68% | 0.606 giây |
| B→B | 77.94% | 74.44% | 88.88% | 0.833 giây |
| A→B | 67.33% | 70.97% | 82.22% | 0.768 giây |
| B→A | 55.22% | 62.49% | 80.34% | 0.560 giây |

### LinearSVC · Chi tiết

| Train → Test | Precision (macro) | Recall (macro) | F1 (weighted) | Thời gian dự đoán cả tập |
|---|---:|---:|---:|---:|
| A→A | 68.35% | 69.30% | 88.35% | 0.607 giây |
| B→B | 77.07% | 77.96% | 89.16% | 0.910 giây |
| A→B | 71.75% | 65.74% | 83.17% | 0.935 giây |
| B→A | 54.34% | 64.12% | 78.73% | 0.663 giây |

## Test cân bằng

### So sánh nhanh: Accuracy và Macro-F1

| Train → Test | Số mẫu test | LR · Accuracy | SVC · Accuracy | LR · Macro-F1 | SVC · Macro-F1 |
|---|---:|---:|---:|---:|---:|
| A→A | 1,119 | 75.96% | 70.24% | 75.11% | 67.50% |
| B→B | 1,572 | 74.55% | 78.18% | 72.01% | 76.86% |
| A→B | 1,572 | 70.36% | 65.20% | 69.15% | 62.55% |
| B→A | 1,119 | 62.47% | 64.16% | 59.01% | 61.87% |

### Logistic Regression · Chi tiết

| Train → Test | Precision (macro) | Recall (macro) | F1 (weighted) | Thời gian dự đoán cả tập |
|---|---:|---:|---:|---:|
| A→A | 75.94% | 75.96% | 75.11% | 0.102 giây |
| B→B | 76.88% | 74.55% | 72.01% | 0.237 giây |
| A→B | 70.53% | 70.36% | 69.15% | 0.225 giây |
| B→A | 63.98% | 62.47% | 59.01% | 0.084 giây |

### LinearSVC · Chi tiết

| Train → Test | Precision (macro) | Recall (macro) | F1 (weighted) | Thời gian dự đoán cả tập |
|---|---:|---:|---:|---:|
| A→A | 72.78% | 70.24% | 67.50% | 0.106 giây |
| B→B | 78.98% | 78.18% | 76.86% | 0.274 giây |
| A→B | 70.04% | 65.20% | 62.55% | 0.237 giây |
| B→A | 65.62% | 64.16% | 61.87% | 0.101 giây |

## Cách đọc các chỉ số

- **Precision (macro):** precision trung bình của ba lớp, mỗi lớp có trọng số bằng nhau.
- **Recall (macro):** recall trung bình của ba lớp, mỗi lớp có trọng số bằng nhau.
- **F1 (weighted):** F1 trung bình có trọng số theo số mẫu thật của từng lớp.
- **Test cân bằng:** tập con của test gốc với số mẫu bằng nhau giữa ba lớp; đọc riêng hai bảng.
- Điểm từng lớp nằm trong [per_class.csv](per_class.csv). Chênh lệch điểm chưa phải kết luận về ý nghĩa thống kê.
