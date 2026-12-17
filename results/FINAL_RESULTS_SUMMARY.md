# BÁO CÁO TỔNG HỢP KẾT QUẢ THỰC NGHIỆM THỐNG NHẤT (`vi-cdsa`)

> **Phiên bản dữ liệu thống nhất:** Commit `dfe212c` (`data/natural-data`) — Đã kiểm chứng khớp **100% SHA-256** trên toàn bộ các tập `train`, `val`, `test` giữa Thành viên 2 (Baseline ML) và Thành viên 3 (PhoBERT).  
> **Miền dữ liệu:** Miền A (Sách — Tiki Books) & Miền B (Nhà hàng — Foody / Res1).  
> **Phân bố thử nghiệm chính:** Dữ liệu tự nhiên (Natural Distribution, tập Test gốc $n = 6.393$ mẫu/miền).

---

## 1. TỔNG HỢP PHÂN TÍCH DỮ LIỆU & EDA (THÀNH VIÊN 1)

### 1.1. Quy mô tập dữ liệu sau làm sạch & gán lại nhãn vùng xám
Nguồn dữ liệu sạch được lưu tại `data/processed/*.parquet` (tổng hợp từ [`data/processed/stats.json`](../data/processed/stats.json) và [`results/metrics/eda_dataset_sizes.csv`](metrics/eda_dataset_sizes.csv)):

| Miền | Pool sau lọc trùng | Train (80%) | Validation (10%) | Test (10%) | Tổng sử dụng |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A (Tiki Books)** | 64.744 | 51.150 | 6.393 | 6.393 | **63.936** |
| **B (Foody / Res1)** | 81.543 | 51.150 | 6.393 | 6.393 | **63.936** |

### 1.2. Phân bố nhãn tự nhiên & Độ dài văn bản
Theo [`results/metrics/eda_label_distribution.csv`](metrics/eda_label_distribution.csv) và [`results/metrics/eda_length_stats.csv`](metrics/eda_length_stats.csv):

| Miền | Negative (`0`) | Neutral (`1`) | Positive (`2`) | Tỷ lệ mất cân bằng (max/min) | Độ dài TB (ký tự / từ) | Trung vị từ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (Sách)** | 9.025 (14.1%) | 3.730 (**5.8%**) | 51.181 (80.1%) | **13.7x** | 160.5 ký tự / **36.1 từ** | 23.0 từ |
| **B (Nhà hàng)** | 16.174 (25.3%) | 5.242 (**8.2%**) | 42.520 (66.5%) | **8.1x** | 283.0 ký tự / **65.0 từ** | 46.0 từ |

* **Nhận xét quan trọng:** Cả hai miền đều mất cân bằng nặng (đặc biệt lớp Neutral ở Miền A chỉ chiếm **5.8%**), nên **Macro-F1** là thước đo công bằng nhất thay cho Accuracy. Đồng thời, review Nhà hàng dài gần gấp đôi review Sách (`65.0` từ so với `36.1` từ).

### 1.3. Khác biệt từ vựng giữa hai miền (Vocabulary Shift)
Theo [`results/metrics/eda_vocab_comparison.csv`](metrics/eda_vocab_comparison.csv) và [`results/metrics/eda_domain_keywords.csv`](metrics/eda_domain_keywords.csv):
* **Từ vựng tập Train (`min_df=5`):** Miền A có `7.492` từ, Miền B có `9.595` từ.
* **Độ chồng lấn Jaccard ($A \cap B / A \cup B$):** Chỉ đạt **38.8%**.
* **Tỷ lệ từ ngoài từ điển (OOV) trên tập Test:**
  * In-domain: Miền A = `0.71%`, Miền B = `0.44%`.
  * Cross-domain: Tăng gấp **5–8 lần** lên **`3.50%`** ($B \to A$) và **`3.59%`** ($A \to B$).
* **Từ khóa đặc trưng theo chỉ số $z$-score:**
  * **Miền A:** `sách`, `giao`, `hàng`, `đọc`, `cuốn`, `đẹp`, `nhanh`, `đóng_gói`, `giấy`, `nội_dung`, `tiki`, `bọc`, `in`.
  * **Miền B:** `ăn`, `ngon`, `quán`, `món`, `nhân_viên`, `gọi`, `phục_vụ`, `nước`, `khách`, `vị`, `đồ_ăn`, `thịt`, `uống`.

*(Các biểu đồ EDA chi tiết xem tại `results/figures/eda_*.png`)*.

---

## 2. SO SÁNH TỔNG HỢP 4 MÔ HÌNH (THÀNH VIÊN 2 VS THÀNH VIÊN 3)

### 2.1. Cấu hình mô hình
* **TF-IDF + Logistic Regression & LinearSVC (TV2):** `TfidfVectorizer(ngram_range=(1, 2), max_features=20000, min_df=2, sublinear_tf=True)` fit duy nhất trên tập train nguồn; siêu tham số chọn theo `val_macro_f1`:
  * Miền A: `LogisticRegression(C=1.0, class_weight="balanced")`, `LinearSVC(C=0.1, class_weight="balanced")`.
  * Miền B: `LogisticRegression(C=10.0, class_weight=None)`, `LinearSVC(C=0.1, class_weight="balanced")`.
* **PhoBERT (TV3):** Backbone `vinai/phobert-base-v2`, `epochs=3`, `batch_size=32`, `lr=2e-5`, `max_length=128`, Mixed Precision `fp16`. Focal Loss dùng $\gamma = 2.0$ với trọng số lớp $\alpha$ tỷ lệ nghịch tần suất lớp.

### 2.2. Bảng kết quả tổng hợp trên Test gốc ($n = 6.393$ mỗi miền)
*(Nguồn dữ liệu: [`results/metrics/final_model_comparison.csv`](metrics/final_model_comparison.csv))*

| Kịch bản | Loại | Mô hình | Macro-F1 | Accuracy | F1 (Negative) | F1 (Neutral) | F1 (Positive) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **A $\to$ A** | In-domain | TF-IDF + Logistic Regression | 0.6853 | 84.98% | 0.7657 | 0.3694 | 0.9209 |
| **A $\to$ A** | In-domain | TF-IDF + LinearSVC | 0.6881 | 88.32% | 0.7804 | 0.3428 | 0.9411 |
| **A $\to$ A** | In-domain | **PhoBERT (Cross-Entropy)** | **0.7915** | **92.60%** | **0.8762** | **0.5349** | **0.9633** |
| **A $\to$ A** | In-domain | PhoBERT (Focal Loss) | 0.7769 | 89.88% | 0.8719 | 0.5124 | 0.9463 |
| **B $\to$ B** | In-domain | TF-IDF + Logistic Regression | 0.7580 | 89.44% | 0.8900 | 0.4403 | 0.9437 |
| **B $\to$ B** | In-domain | TF-IDF + LinearSVC | 0.7750 | 89.07% | 0.8864 | 0.4963 | 0.9424 |
| **B $\to$ B** | In-domain | PhoBERT (Cross-Entropy) | 0.8493 | **93.16%** | 0.9425 | 0.6412 | **0.9641** |
| **B $\to$ B** | In-domain | **PhoBERT (Focal Loss)** | **0.8629** | 93.09% | **0.9445** | **0.6817** | 0.9627 |
| **A $\to$ B** | Cross-domain | TF-IDF + Logistic Regression | 0.6877 | 81.39% | 0.7858 | 0.3877 | 0.8896 |
| **A $\to$ B** | Cross-domain | TF-IDF + LinearSVC | 0.6811 | 84.08% | 0.7942 | 0.3430 | 0.9063 |
| **A $\to$ B** | Cross-domain | PhoBERT (Cross-Entropy) | 0.7541 | 89.69% | 0.8957 | 0.4239 | 0.9426 |
| **A $\to$ B** | Cross-domain | **PhoBERT (Focal Loss)** | **0.8260** | **91.30%** | **0.9167** | **0.6069** | **0.9544** |
| **B $\to$ A** | Cross-domain | TF-IDF + Logistic Regression | 0.5735 | 78.84% | 0.5915 | 0.2477 | 0.8812 |
| **B $\to$ A** | Cross-domain | TF-IDF + LinearSVC | 0.5688 | 76.33% | 0.5722 | 0.2713 | 0.8628 |
| **B $\to$ A** | Cross-domain | **PhoBERT (Cross-Entropy)** | **0.7425** | **89.36%** | 0.8231 | **0.4596** | **0.9448** |
| **B $\to$ A** | Cross-domain | PhoBERT (Focal Loss) | 0.7209 | 85.81% | **0.8235** | 0.4179 | 0.9214 |

### 2.3. Đánh giá mức độ suy giảm hiệu năng (Performance Drop)
*(Nguồn dữ liệu: [`results/metrics/final_performance_drop.csv`](metrics/final_performance_drop.csv); $\text{Drop} = \text{Macro-F1}_{\text{In-domain}} - \text{Macro-F1}_{\text{Cross-domain}}$)*

| Mô hình | Chiều chuyển miền | In-domain Macro-F1 | Cross-domain Macro-F1 | Performance Drop ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression | $A \to B$ | 0.6853 | 0.6877 | **-0.0024** (-0.24%) |
| TF-IDF + LinearSVC | $A \to B$ | 0.6881 | 0.6811 | +0.0069 (+0.69%) |
| PhoBERT (Cross-Entropy) | $A \to B$ | 0.7915 | 0.7541 | +0.0374 (+3.74%) |
| **PhoBERT (Focal Loss)** | $A \to B$ | 0.7769 | **0.8260** | **-0.0491** (-4.91%) |
| TF-IDF + Logistic Regression | $B \to A$ | 0.7580 | 0.5735 | **+0.1845** (+18.45%) |
| TF-IDF + LinearSVC | $B \to A$ | 0.7750 | 0.5688 | **+0.2062** (+20.62%) |
| **PhoBERT (Cross-Entropy)** | $B \to A$ | 0.8493 | **0.7425** | **+0.1068** (+10.68%) |
| PhoBERT (Focal Loss) | $B \to A$ | 0.8629 | 0.7209 | +0.1420 (+14.20%) |

![So sánh Macro-F1 và Performance Drop của 4 mô hình](figures/final_model_comparison.png)

*(Xem thêm Ma trận nhầm lẫn của PhoBERT tại [`results/figures/phobert_confusion_matrices.png`](figures/phobert_confusion_matrices.png)).*

---

## 3. TÓM TẮT PHÂN TÍCH LỖI CROSS-DOMAIN (THÀNH VIÊN 3)

Từ 20 trường hợp lỗi tiêu biểu được trích xuất tự động tại [`results/metrics/error_analysis.md`](metrics/error_analysis.md), các nguyên nhân sai chính của mô hình Cross-domain gồm:

1. **Từ vựng đặc thù miền (Domain-specific vocabulary):** Các thuật ngữ chỉ xuất hiện ở một miền như `quán`, `bàn` (khi chuyển $A \to B$) hoặc `bookcare`, `sách`, `hàng tặng` (khi chuyển $B \to A$).
2. **Cảm xúc lẫn lộn & Xung đột khía cạnh (Mixed Sentiment / Aspect Conflict):** Ví dụ: *"shop check đơn hàng nhanh, nhưng khâu đóng gói mình chưa ưng ý lắm..."* hoặc *"sách ổn nhưng kiện hàng bị móp méo..."*.
3. **Nghịch ngữ / Phủ định phức tạp (Sarcasm & Negation):** Ví dụ câu khen theo phong cách Gen Z dùng từ tiêu cực ở đầu (*"bực mình quá đi, gì mà nhân viên dễ thương, đồ ăn ngon quá zãy"*), hay câu có từ phủ định miêu tả thói quen (*"đúng quán trú của mình không biết ăn ở đây bao nhiêu lần rồi nữa"*).
4. **Review quá ngắn thiếu ngữ cảnh:** Các câu 3 từ như *"tôi yêu sách"*, *"cảm on shop"*, *"không có nhưng"*.

---

## 4. TRẢ LỜI 4 CÂU HỎI NGHIÊN CỨU (RQ1 – RQ4)

* **RQ1 (Hiệu quả Baseline TF-IDF):** TF-IDF kết hợp Logistic Regression / LinearSVC đạt hiệu năng khá trên cùng miền (`68.5% – 77.5%` Macro-F1), nhưng gặp khó khăn lớn với lớp thiểu số **Neutral** (`24.8% – 49.6%` F1-Neutral) và giảm mạnh khi chuyển từ Nhà hàng sang Sách (`56.9% – 57.4%` Macro-F1).
* **RQ2 (PhoBERT vs Baseline):** PhoBERT vượt trội toàn diện ở cả 4 kịch bản, cao hơn Baseline tốt nhất từ **+8.79% đến +16.90% Macro-F1** ($A \to A$: `+10.34%`, $B \to B$: `+8.79%`, $A \to B$: `+13.83%`, $B \to A$: `+16.90%`). Với Focal Loss, F1 lớp Neutral ở $A \to B$ đạt `60.69%` (vượt `38.77%` của LR tới `+21.9%`).
* **RQ3 (Ảnh hưởng của Domain Shift):** Tồn tại hiện tượng **Bất đối xứng chuyển miền (Domain Asymmetry)** rõ rệt trên cả mô hình truyền thống lẫn PhoBERT:
  * Chiều $A \to B$ (Sách $\to$ Nhà hàng): Hầu như không suy giảm (PhoBERT Focal thậm chí tăng lên `0.8260`, Drop = `-0.0491`).
  * Chiều $B \to A$ (Nhà hàng $\to$ Sách): Suy giảm mạnh ở mọi mô hình, nhưng PhoBERT (CE) chống chịu tốt hơn hẳn (Drop `0.1068` so với `0.1845` của LR và `0.2062` của LinearSVC — giảm gần **một nửa** mức tụt điểm).
* **RQ4 (Nguyên nhân lỗi chính):** Xuất phát từ độ chồng lấn từ vựng giữa hai miền chỉ đạt `38.8%` (OOV tăng 5–8 lần), chênh lệch độ dài câu (`65.0` từ vs `36.1` từ), xung đột giữa chất lượng sản phẩm và dịch vụ giao hàng, cùng các cấu trúc phủ định/nghịch ngữ và review quá ngắn.
