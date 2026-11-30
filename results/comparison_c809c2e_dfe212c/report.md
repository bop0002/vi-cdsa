# So sánh dữ liệu và mô hình

Dữ liệu cũ: `c809c2e1371eeb6fd85388f04be70e04d02a442d`.
Dữ liệu mới: `dfe212ce7980d1471dc7ffe67baaa7af8d0012b2`.

Train mới từ đầu: TF-IDF và classifier mới hoàn toàn; không warm-start, không partial_fit.
Cùng cấu hình: True; cùng phiên bản thư viện: True.
Dùng train chuẩn cho cả hai phiên bản; train_balanced mới chỉ được thống kê, không dùng trong lần train này.

| Tệp | Số dòng cũ | Số dòng mới | ID thêm | ID bỏ | Nhãn đổi (ID chung) | Text ML đổi (ID chung) |
|---|---:|---:|---:|---:|---:|---:|
| A_test.parquet | 6288 | 6393 | 5726 | 5621 | 0 | 0 |
| A_test_balanced.parquet | 1017 | 1119 | 1080 | 978 | 0 | 0 |
| A_train.parquet | 30785 | 51150 | 33065 | 12700 | 0 | 0 |
| A_train_balanced.parquet | 18471 | 8952 | 4907 | 14426 | 0 | 0 |
| A_val.parquet | 6536 | 6393 | 5669 | 5812 | 0 | 0 |
| B_test.parquet | 3121 | 6393 | 6177 | 2905 | 0 | 0 |
| B_test_balanced.parquet | 816 | 1572 | 1542 | 786 | 0 | 0 |
| B_train.parquet | 30785 | 51150 | 31747 | 11382 | 0 | 0 |
| B_train_balanced.parquet | 18471 | 12582 | 7023 | 12912 | 0 | 0 |
| B_val.parquet | 3152 | 6393 | 6147 | 2906 | 0 | 0 |

Các tập test giữ nguyên ID, text_ml và nhãn: False.
Đối chiếu theo ID, không phụ thuộc thứ tự dòng. SHA-256 kết quả đã được đối chiếu với snapshot Git.
File Parquet thay đổi byte không nhất thiết có nghĩa nội dung đầu vào mô hình thay đổi.

## Phân bố train

| Phiên bản | Miền | Negative | Neutral | Positive |
|---|---|---:|---:|---:|
| old | A | 12314 | 6157 | 12314 |
| old | B | 12314 | 6157 | 12314 |
| new | A | 7221 | 2984 | 40945 |
| new | B | 12940 | 4194 | 34016 |

## Nguồn train

| Phiên bản | Tệp | Nguồn | Số mẫu |
|---|---|---|---:|
| old | A_train.parquet | tiki_book | 22781 |
| old | A_train.parquet | tiki_book_extra | 8004 |
| new | A_train.parquet | tiki_book | 51150 |
| old | B_train.parquet | res1 | 19828 |
| old | B_train.parquet | foody | 10957 |
| new | B_train.parquet | foody | 30832 |
| new | B_train.parquet | res1 | 20318 |

## test

| Mô hình | Chiều | Macro-F1 cũ | Macro-F1 mới | Chênh lệch mới − cũ |
|---|---|---:|---:|---:|
| linear_svc | A→A | 0.6963 | 0.6881 | -0.0082 |
| linear_svc | A→B | 0.6880 | 0.6811 | -0.0068 |
| linear_svc | B→A | 0.5123 | 0.5688 | +0.0565 |
| linear_svc | B→B | 0.7614 | 0.7750 | +0.0136 |
| logistic_regression | A→A | 0.6997 | 0.6853 | -0.0144 |
| logistic_regression | A→B | 0.6809 | 0.6877 | +0.0069 |
| logistic_regression | B→A | 0.5150 | 0.5735 | +0.0584 |
| logistic_regression | B→B | 0.7627 | 0.7580 | -0.0047 |

## test_balanced

| Mô hình | Chiều | Macro-F1 cũ | Macro-F1 mới | Chênh lệch mới − cũ |
|---|---|---:|---:|---:|
| linear_svc | A→A | 0.7013 | 0.6750 | -0.0263 |
| linear_svc | A→B | 0.6832 | 0.6255 | -0.0577 |
| linear_svc | B→A | 0.6092 | 0.6187 | +0.0095 |
| linear_svc | B→B | 0.7852 | 0.7686 | -0.0166 |
| logistic_regression | A→A | 0.7298 | 0.7511 | +0.0213 |
| logistic_regression | A→B | 0.6817 | 0.6915 | +0.0099 |
| logistic_regression | B→A | 0.5951 | 0.5901 | -0.0050 |
| logistic_regression | B→B | 0.7676 | 0.7201 | -0.0475 |

## Giới hạn diễn giải

Đây là so sánh điểm số một seed, chưa phải kiểm định ý nghĩa thống kê.
Thay đổi đồng thời quy mô, nguồn và tỷ lệ nhãn train nên không quy chênh lệch cho riêng một yếu tố.
Tham số được chọn lại trên validation theo cùng lưới tìm kiếm.
Test cân bằng là tập con test gốc; không coi hai bảng là hai kiểm chứng độc lập.
