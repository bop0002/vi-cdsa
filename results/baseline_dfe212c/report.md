# Kết quả Machine Learning Baseline

Macro-F1 là chỉ số chính. Các điểm số ở thang 0–1.
Tham số được chọn trên validation của miền train; TF-IDF chỉ fit trên train.
Performance Drop = F1 cùng miền − F1 khác miền, giữ nguyên miền train.
Test cân bằng là tập con của test gốc, không phải thí nghiệm độc lập.
Các kết quả là ước lượng điểm của một split/seed; chưa kiểm định ý nghĩa thống kê.

## test

| Model | A→A | B→B | A→B | B→A |
|---|---:|---:|---:|---:|
| linear_svc | 0.6881 | 0.7750 | 0.6811 | 0.5688 |
| logistic_regression | 0.6853 | 0.7580 | 0.6877 | 0.5735 |

## test_balanced

| Model | A→A | B→B | A→B | B→A |
|---|---:|---:|---:|---:|
| linear_svc | 0.6750 | 0.7686 | 0.6255 | 0.6187 |
| logistic_regression | 0.7511 | 0.7201 | 0.6915 | 0.5901 |

## Performance Drop

| Model | Miền train | Tập test | Drop Macro-F1 |
|---|---|---|---:|
| linear_svc | A | test | 0.0069 |
| linear_svc | A | test_balanced | 0.0495 |
| linear_svc | B | test | 0.2062 |
| linear_svc | B | test_balanced | 0.1499 |
| logistic_regression | A | test | -0.0024 |
| logistic_regression | A | test_balanced | 0.0596 |
| logistic_regression | B | test | 0.1845 |
| logistic_regression | B | test_balanced | 0.1300 |

