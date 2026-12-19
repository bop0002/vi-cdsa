# Phân Tích Cảm Xúc Đánh Giá Tiếng Việt Theo Hướng Cross-Domain (`vi-cdsa`)

Dự án nghiên cứu và xây dựng hệ thống phân loại cảm xúc văn bản tiếng Việt thành 3 lớp (**Negative**, **Neutral**, **Positive**) và đánh giá hiện tượng dịch chuyển miền dữ liệu (**Domain Shift**) khi chuyển giao mô hình giữa hai lĩnh vực khác biệt:

* **Miền A (Domain A - E-commerce):** Đánh giá sách trên sàn thương mại điện tử (**Tiki Books**).
* **Miền B (Domain B - F&B / Service):** Đánh giá nhà hàng, quán ăn (**Foody**).

---

## 1. Mục tiêu & Điểm nổi bật

* **Dữ liệu chuẩn hóa & Khử nhiễu nhãn (Gray-Zone Relabeling):** Sử dụng quy trình gán nhãn mù theo ngữ nghĩa văn bản cho các mẫu "vùng xám" (rating mâu thuẫn với nội dung), đạt độ đồng thuận kiểm toán **92.0%** (Miền A) và **82.0%** (Miền B) ở vòng audit chuẩn hóa, cùng kiểm định độ đồng thuận của **3 người chấm** trên **1.000 mẫu** ([`data/kappa/`](data/kappa/), mỗi người ~333 mẫu) so với nhãn dataset hiện tại: trùng khớp **88.5%**, Cohen's $\kappa = 0.726$, $\kappa_w = 0.833$ (chi tiết: [`results/metrics/kappa_report.csv`](results/metrics/kappa_report.csv)).
* **Tập trung vào Phân bố Tự nhiên (Natural Distribution):** Giữ nguyên phân bố thực tế (**63.936 mẫu/miền**, tổng **127.872 mẫu**), trong đó lớp thiểu số **Neutral** chiếm **5.8%** (Miền A) và **8.2%** (Miền B), giải quyết bằng hàm mất mát **Focal Loss** thay vì cắt bỏ dữ liệu.
* **Thực nghiệm In-Domain & Cross-Domain:** Đánh giá đầy đủ 4 kịch bản ($A \to A$, $B \to B$, $A \to B$, $B \to A$) bằng chỉ số chính **Macro-F1** và đo lường mức độ suy giảm hiệu năng (**Performance Drop**).
* **Phân tích lỗi chuyên sâu (Error Analysis) & Báo cáo học thuật:** Tự động trích xuất và phân loại các trường hợp dự đoán sai theo 8 nhóm nguyên nhân ngôn ngữ học, kèm bộ báo cáo LaTeX hoàn chỉnh chuẩn Overleaf tại [`report/main.tex`](report/main.tex) và bản PDF biên dịch sẵn [`report/main.pdf`](report/main.pdf).

---

## 2. Cấu trúc thư mục dự án

```text
vi-cdsa/
├── data/
│   ├── processed/
│   │   ├── *.parquet              # Dữ liệu sạch phân bố tự nhiên (train/val/test) và stats.json
│   │   ├── label_audit_A.csv      # Mẫu kiểm toán thủ công Miền A
│   │   └── label_audit_B.csv      # Mẫu kiểm toán thủ công Miền B
│   ├── kappa/                     # 1.000 mẫu chấm tay của 3 người (annotator_*.csv) + nhãn Gemini
│   └── relabel/                   # Batch gán nhãn vùng xám và relabel_labels.csv
├── docs/
│   ├── PROJECT_SPEC.md            # Đặc tả kỹ thuật hệ thống chi tiết
│   ├── labeling_bible.md          # Bible gán nhãn chung cho LLM (Gemini) và người chấm
│   └── Kế Hoạch & Phân Chia Nhiệm Vụ Đề Tài Phân Tích Cảm Xúc.pdf
├── notebooks/
│   ├── 01_eda.ipynb               # Notebook phân tích khám phá dữ liệu (EDA)
│   └── 03_phobert_colab.ipynb     # Notebook chạy PhoBERT 1-click trên Google Colab GPU T4
├── report/
│   ├── figures/                   # Hình ảnh EDA, Baseline và PhoBERT cho báo cáo
│   ├── sections/                  # Các chương LaTeX (01_introduction .. 06_conclusion)
│   ├── main.tex                   # File chính biên dịch Overleaf (pdfLaTeX)
│   ├── main.pdf                   # Bản PDF báo cáo đã biên dịch sẵn
│   └── references.bib             # Danh mục tài liệu tham khảo BibTeX
├── results/
│   ├── confusion_matrix/          # Bảng CSV ma trận nhầm lẫn PhoBERT
│   ├── figures/                   # Biểu đồ Confusion Matrix & so sánh mô hình (PNG)
│   ├── metrics/                   # Kết quả thực nghiệm (CSV, JSON) & Error Analysis
│   └── FINAL_RESULTS_SUMMARY.md   # Tổng hợp kết quả TV1, TV2, TV3 trên bản dfe212c
├── scripts/
│   ├── build_final_summary.py     # Script tổng hợp & đối chiếu kết quả toàn nhóm
│   ├── crawl_foody.py             # Script thu thập dữ liệu Foody
│   ├── crawl_tiki_books.py        # Script thu thập dữ liệu Tiki Books
│   ├── extract_tiki_snapshot_books.py # Script trích xuất dữ liệu sách Tiki từ snapshot
│   ├── generate_colab_notebook.py # Script tạo notebook Colab
│   ├── kappa_annotators.py        # Tính Cohen's Kappa 3 người chấm → results/metrics/kappa_report.csv
│   ├── run_phobert.py             # Script CLI huấn luyện & đánh giá PhoBERT
│   └── run_relabel_api.py         # Runner gọi API LLM gán nhãn vùng xám
├── src/
│   ├── config.py                  # Cấu hình đường dẫn, random seed (42), ngưỡng lọc
│   ├── text_norm.py               # Chuẩn hóa Unicode NFKC, teencode, giá tiền, emoji
│   ├── filters.py                 # Lọc độ dài (>=3 từ), ký tự tiếng Việt, deduplication
│   ├── segment.py                 # Tách từ tiếng Việt bằng VnCoreNLP (RDRSegmenter)
│   ├── io_sources.py              # Đọc và chuẩn hóa các nguồn dữ liệu thô
│   ├── prepare.py                 # Pipeline làm sạch dùng chung
│   ├── relabel.py                 # Export, validate, merge và QA kết quả gán nhãn
│   ├── split.py                   # Chia tập Stratified Group Split & ghép cặp 2 miền
│   ├── build_dataset.py           # Pipeline tổng hợp tạo tập dữ liệu sạch (.parquet)
│   ├── dataset.py                 # Helper load_split() nạp dữ liệu đã xử lý
│   ├── checks.py                  # Bộ kiểm tra tính toàn vẹn dữ liệu sau build
│   ├── focal_loss.py              # Cài đặt Multi-class Focal Loss
│   ├── phobert.py                 # Pipeline PhoBERT (Dataset, Dynamic Padding, Trainer, Evaluator)
│   └── error_analysis.py          # Module trích xuất & phân loại lỗi Cross-Domain
├── tests/                         # Bộ kiểm thử tự động (pytest)
├── .env.example                   # Mẫu biến môi trường cho Relabel API
├── .gitignore
├── LICENSE
└── requirements.txt
```

---

## 3. Thông tin Bộ dữ liệu (`data/processed/`)

Dữ liệu đã được xử lý sẵn và lưu dưới dạng `.parquet` với 2 biến thể cột văn bản chính: `text_ml` (cho TF-IDF) và `text_dl` (đã tách từ `_` bởi VnCoreNLP cho PhoBERT). Mỗi miền có cùng tổng quy mô (**63.936 mẫu**) nhưng giữ nguyên **tỷ lệ nhãn tự nhiên riêng của từng miền**:

| Tập dữ liệu | Miền | Tổng mẫu | Negative (`0`) | Neutral (`1`) | Positive (`2`) | Độ dài TB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (80%)** | **A (Sách)** | **51.150** | 7.221 (14.1%) | 2.984 (5.8%) | 40.945 (80.0%) | 36.0 từ |
| **Train (80%)** | **B (Nhà hàng)** | **51.150** | 12.940 (25.3%) | 4.194 (8.2%) | 34.016 (66.5%) | 65.0 từ |
| **Val (10%)** | **A / B** | **6.393** | 902 / 1.617 | 373 / 524 | 5.118 / 4.252 | 36.8 / 68.6 từ |
| **Test (10%)** | **A / B** | **6.393** | 902 / 1.617 | 373 / 524 | 5.118 / 4.252 | 35.8 / 61.3 từ |

---

## 4. Cài đặt môi trường

Yêu cầu **Python >= 3.10**.

```bash
# 1. Clone repository
git clone https://github.com/bop0002/vi-cdsa.git
cd vi-cdsa

# 2. Tạo và kích hoạt môi trường ảo (khuyên dùng)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 3. Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

*(Tùy chọn)* Nếu muốn chạy lại script gán nhãn qua API (`scripts/run_relabel_api.py`), sao chép file `.env.example` thành `.env` và điền thông tin API key của bạn:
```bash
cp .env.example .env
```

---

## 5. Hướng dẫn sử dụng

### Bước 1: Chuẩn bị & Tiền xử lý dữ liệu (Tùy chọn)
Các file `.parquet` sạch đã được đóng gói sẵn trong `data/processed/` nên bạn có thể bỏ qua bước này để chạy mô hình ngay. Nếu muốn build lại từ dữ liệu thô:
```bash
python -m src.build_dataset
```

### Bước 2: Huấn luyện & Đánh giá PhoBERT (`vinai/phobert-base-v2`)

* **Cách A — Chạy trên Google Colab (Khuyên dùng, dùng GPU T4 miễn phí):**
  Mở trực tiếp notebook [`notebooks/03_phobert_colab.ipynb`](notebooks/03_phobert_colab.ipynb), chọn **Runtime $\to$ Change runtime type $\to$ T4 GPU** và chọn **Run all**. Notebook sẽ tự động kéo code/dữ liệu, huấn luyện cả Cross-Entropy và Focal Loss, đánh giá 4 kịch bản và nén kết quả tải về máy.

* **Cách B — Chạy qua dòng lệnh (CLI) trên máy có GPU:**
  ```bash
  python scripts/run_phobert.py --epochs 3 --batch_size 32 --max_length 128
  ```
  Để chạy thử nghiệm nhanh (dry-run) trên tập mẫu nhỏ:
  ```bash
  python scripts/run_phobert.py --epochs 1 --batch_size 16 --sample_limit 200
  ```

### Bước 3: Chạy kiểm thử (Unit Tests)
```bash
# Kiểm thử pipeline PhoBERT, Focal Loss, Error Analysis và Relabel API
python -m pytest tests/test_focal_loss.py tests/test_phobert_pipeline.py tests/test_error_analysis.py tests/test_run_relabel_api.py

# Hoặc chạy toàn bộ test suite (cần cài đủ requirements.txt)
python -m pytest tests/
```

*(Lưu ý: Mã nguồn và kết quả chi tiết của mô hình Baseline truyền thống TF-IDF + Logistic Regression / LinearSVC nằm ở nhánh `experiment/baseline-natural-data`, và đã được tổng hợp đối chiếu trực tiếp với PhoBERT tại [`results/FINAL_RESULTS_SUMMARY.md`](results/FINAL_RESULTS_SUMMARY.md)).*

---

## 6. Kết quả thực nghiệm tổng hợp (Test gốc, $n = 6.393$)

### So sánh nhanh Macro-F1: Baseline (TV2) vs PhoBERT (TV3)

| Kịch bản | Loại | TF-IDF + LR | TF-IDF + LinearSVC | PhoBERT (CE) | PhoBERT (Focal Loss) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **A $\to$ A** | In-domain | 0.6853 | 0.6881 | **0.7915** | 0.7769 |
| **B $\to$ B** | In-domain | 0.7580 | 0.7750 | 0.8493 | **0.8629** |
| **A $\to$ B** | Cross-domain | 0.6877 | 0.6811 | 0.7541 | **0.8260** |
| **B $\to$ A** | Cross-domain | 0.5735 | 0.5688 | **0.7425** | 0.7209 |

### Chi tiết kết quả PhoBERT (Cross-Entropy vs Focal Loss)

| Kịch bản | Loại | Hàm Loss | Macro-F1 | Accuracy | F1 (Negative) | F1 (Neutral) | F1 (Positive) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A $\to$ A** | In-domain | Cross-Entropy | **0.7915** | 92.60% | 0.8762 | **0.5349** | 0.9633 |
| **A $\to$ A** | In-domain | **Focal Loss** | 0.7769 | 89.88% | 0.8719 | 0.5124 | 0.9463 |
| **B $\to$ B** | In-domain | Cross-Entropy | 0.8493 | 93.16% | 0.9425 | 0.6412 | 0.9641 |
| **B $\to$ B** | In-domain | **Focal Loss** | **0.8629** | 93.09% | 0.9445 | **0.6817** | 0.9627 |
| **A $\to$ B** | Cross-domain | Cross-Entropy | 0.7541 | 89.69% | 0.8957 | 0.4239 | 0.9426 |
| **A $\to$ B** | Cross-domain | **Focal Loss** | **0.8260** | 91.30% | 0.9167 | **0.6069** | 0.9544 |
| **B $\to$ A** | Cross-domain | Cross-Entropy | **0.7425** | 89.36% | 0.8231 | **0.4596** | 0.9448 |
| **B $\to$ A** | Cross-domain | Focal Loss | 0.7209 | 85.81% | 0.8235 | 0.4179 | 0.9214 |

### Các phát hiện chính:
1. **PhoBERT vượt trội Baseline toàn diện:** Cao hơn mô hình TF-IDF tốt nhất từ **+8.79% đến +16.90% Macro-F1** ở cả 4 kịch bản, đồng thời giảm gần một nửa mức tụt hiệu năng ở $B \to A$ (Drop `0.1068` so với `0.1845–0.2062`).
2. **Hiệu quả của Focal Loss:** Cải thiện vượt bậc khả năng nhận diện lớp thiểu số **Neutral** ở kịch bản Cross-domain $A \to B$ (**+18.30%** F1-Neutral, từ `0.4239` $\to$ `0.6069`, kéo Macro-F1 từ `0.7541` lên `0.8260`) và $B \to B$ (`0.6412` $\to$ `0.6817`).
3. **Bất đối xứng chuyển miền (Domain Asymmetry):** Chiều $A \to B$ (Sách $\to$ Nhà hàng) chuyển giao cực tốt, trong khi chiều $B \to A$ (Nhà hàng $\to$ Sách) bị sụt giảm do chênh lệch độ dài câu (65 từ vs 36 từ) và từ vựng xuất bản/vận chuyển đặc thù (*màng co, cấn gáy, bookcare, shipper*).

Xem báo cáo tổng hợp thống nhất cả 3 thành viên tại [`results/FINAL_RESULTS_SUMMARY.md`](results/FINAL_RESULTS_SUMMARY.md), bảng CSV tại [`results/metrics/final_model_comparison.csv`](results/metrics/final_model_comparison.csv), biểu đồ so sánh tại [`results/figures/final_model_comparison.png`](results/figures/final_model_comparison.png), phân tích lỗi tại [`results/metrics/error_analysis.md`](results/metrics/error_analysis.md) và ma trận nhầm lẫn tại [`results/figures/phobert_confusion_matrices.png`](results/figures/phobert_confusion_matrices.png).

---

## 7. Tài liệu & Giấy phép

* **Báo cáo học thuật (Overleaf / PDF):** [`report/main.pdf`](report/main.pdf) và mã nguồn LaTeX [`report/main.tex`](report/main.tex)
* **Tổng hợp kết quả thực nghiệm:** [`results/FINAL_RESULTS_SUMMARY.md`](results/FINAL_RESULTS_SUMMARY.md)
* **Đặc tả hệ thống & Quy chuẩn gán nhãn:** [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md), [`docs/labeling_bible.md`](docs/labeling_bible.md)
* **Giấy phép:** Dự án được phân phối theo giấy phép MIT — xem chi tiết tại [`LICENSE`](LICENSE).
