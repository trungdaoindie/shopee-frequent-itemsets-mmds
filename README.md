# Thực Nghiệm Hệ Thuật Toán Frequent Itemsets (Chương 6 – *Mining of Massive Datasets*) trên Dữ Liệu Đánh Giá Shopee Tiếng Việt

Dự án thực nghiệm môn **Khai phá và Phân tích Dữ liệu**, cài đặt **100% bằng Python thuần** (không sử dụng `mlxtend`) bộ **3 thuật toán đại diện cốt lõi** của Chương 6 sách *Mining of Massive Datasets* (MMDS – Leskovec, Rajaraman, Ullman): **A-Priori**, **PCY (2-Pass)** và **Decaying Windows** trên toàn bộ không gian từ vựng mở của bộ dữ liệu đánh giá Shopee tiếng Việt.

---

## 1. Cấu Trúc Thư Mục Dự Án

```text
project_frequent_itemsets_n3/
├── data/                       # Dữ liệu đánh giá Shopee thật: train.csv, val.csv, v3_sentences_pseudo.csv
├── src/
│   ├── __init__.py
│   ├── preprocess.py           # Tiền xử lý tiếng Việt, full từ vựng, mã hóa item -> int (1..n)
│   ├── apriori_and_rules.py    # Triangular vs Triples (ngưỡng 1/3), A-Priori (k=1..3), Maximal, Rules (Interest)
│   ├── pcy.py                  # Thuật toán PCY (2-pass), benchmark theo số bucket & kiểm chứng quy tắc 2/3
│   └── stream_mining.py        # Decaying Windows (cập nhật suy giảm + mẹo A-Priori + Concept Drift)
├── run_experiments.py          # Chạy toàn bộ pipeline thực nghiệm, xuất 6 bảng CSV vào results/
├── plot_charts.py              # Vẽ 3 biểu đồ PNG (300 DPI, nhãn tiếng Việt) vào figures/
├── results/                    # 6 bảng số liệu kết quả thực nghiệm
│   ├── storage_comparison.csv
│   ├── apriori_summary.csv
│   ├── maximal_itemsets.csv
│   ├── association_rules_interest.csv
│   ├── pcy_benchmark.csv
│   └── stream_decay_history.csv
├── figures/                    # 3 biểu đồ PNG 300-DPI dùng cho báo cáo & thuyết trình
│   ├── 01_storage_triangular_vs_triples.png
│   ├── 02_pcy_vs_apriori_pruning.png
│   └── 03_decaying_windows_drift.png
├── requirements.txt
└── README.md
```

---

## 2. Hướng Dẫn Khởi Tạo & Chạy Thực Nghiệm

```powershell
cd project_frequent_itemsets_n3
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Chạy toàn bộ thực nghiệm và xuất 6 bảng CSV vào results/
.\.venv\Scripts\python.exe run_experiments.py `
    --data-dir data `
    --min-support 0.01 `
    --min-confidence 0.30 `
    --decay-c 0.002 `
    --min-token-freq 1

# 2. Vẽ 3 biểu đồ PNG (300 DPI) vào figures/
.\.venv\Scripts\python.exe plot_charts.py --results-dir results --figures-dir figures
```

**Các tham số CLI chính của `run_experiments.py`:**
- `--data-dir`: Thư mục chứa các file CSV có cột `text`, `label` (mặc định: `data`).
- `--min-support`: Ngưỡng support tối thiểu (`< 1.0` tính theo tỉ lệ tương đối, `>= 1` tính theo số đếm tuyệt đối; mặc định `0.01`).
- `--min-confidence`: Ngưỡng confidence tối thiểu để lọc luật kết hợp (mặc định `0.30`).
- `--decay-c`: Hệ số suy giảm hàm mũ $c$ cho Decaying Windows (mặc định `0.002`, tương đương cửa sổ nhớ hiệu dụng $1/c = 500$ giỏ).
- `--min-token-freq`: Tần suất xuất hiện tối thiểu để giữ từ vựng (mặc định `1` = giữ toàn bộ từ vựng hợp lệ; có thể đặt `2` để lọc từ nhiễu chỉ xuất hiện 1 lần).

---

## 3. Vì Sao Nhóm Chọn Lọc Đúng 3 Thuật Toán Đại Diện (`A-Priori`, `PCY`, `Decaying Windows`)?

Với quy mô bộ dữ liệu Shopee thực tế gồm **`12.600` dòng gốc $\to 5.628$ giỏ hàng duy nhất** và **`n = 3.461` từ vựng mở** ($\binom{n}{2} = 5.987.530$ cặp khả dĩ, trung bình `8,22` items/giỏ), việc chọn lọc đúng **3 thuật toán trụ cột** đại diện cho 3 bài toán cốt lõi của Chương 6 sách MMDS mang lại giá trị khoa học và thực tiễn rõ ràng hơn so với việc cài đặt dàn trải mọi biến thể (`Multistage`, `Multihash`, `Simple Sampling`, `Toivonen`, `Hybrid`):

1. **Đại diện bài toán Cấu trúc dữ liệu & Cắt tỉa Đơn điệu trong RAM $\rightarrow$ `A-Priori` (Mục 6.1 & 6.2):**
   - Toàn bộ từ vựng $n = 3.461$ tạo ra gần **6 triệu cặp** (`22,84 MB` nếu cấp phát Ma trận Tam giác ngây thơ) trong khi chỉ có `98.724` cặp thực sự đồng xuất hiện (`1,65%`). Đây là quy mô lý tưởng để chứng minh trực diện bài toán **Gánh nặng đếm cặp (*Tyranny of Counting Pairs*)**, kiểm chứng cả hai chiều của **ngưỡng mật độ $1/3$** (`Triangular-Matrix` vs `Triples`), trích xuất tập cực đại **Maximal** và vạch trần bẫy Confidence cao giả tạo bằng độ đo **$\text{Interest} = \text{Confidence} - P(j)$**.
2. **Đại diện bài toán Nén Băm ở Pass 1 $\rightarrow$ `PCY 2-Pass` thay vì `Multistage` / `Multihash` (Mục 6.3):**
   - Ngay với **PCY 2-pass** ở mức `10.000 – 20.000` buckets (chỉ tốn `1,2 – 2,4 KB` Bitmap!), PCY đã cắt bỏ tới **`86,4% – 92,9%`** cặp ứng viên thực đếm và vượt xa **ngưỡng quy tắc $2/3$ ($66,7\%$)** mà vẫn giữ nguyên 100% tập $L_2 = 353$ cặp của A-Priori.
   - Trên quy mô `~5.600` giỏ hàng văn bản ngắn, việc đọc đĩa thêm lượt thứ 3 của **Multistage** hay chia nhỏ bảng băm của **Multihash** không mang lại lợi ích thực tế đáng kể so với chi phí I/O tăng thêm (thậm chí Multihash còn dễ gây tràn bucket khi ngân sách bucket vừa phải). Do đó, tập trung phân tích sâu đường cong hội tụ và **điểm gãy quy tắc $2/3$ của PCY** giúp bài thuyết trình sắc gọn và đi thẳng vào bản chất bộ nhớ.
3. **Đại diện bài toán Dữ liệu động trực tuyến $\rightarrow$ `Decaying Windows` thay vì `Sampling` / `Toivonen` / `Hybrid` (Mục 6.4 & 6.5):**
   - Các thuật toán lấy mẫu tĩnh như **Simple Sampling** hay **Toivonen** được thiết kế cho tập dữ liệu hàng chục triệu giao dịch trên đĩa không thể quét hết; khi áp dụng trên tập `5.628` giỏ với ngưỡng $s = 57$ nhỏ, phương sai lấy mẫu nhị thức trên mẫu $20\%$ rất lớn khiến Sampling bị sót nhiều tập phổ biến (FN), còn Toivonen sinh Biên âm lớn và phải lấy mẫu lại nhiều lần — tốn thời gian hơn cả chạy trực tiếp PCY 2-pass (`< 0,1` giây).
   - Ngược lại, bình luận thương mại điện tử Shopee trong thực tế sinh ra liên tục theo thời gian và biến động mạnh theo các đợt khuyến mãi / sự cố vận chuyển. **Decaying Windows** (kết hợp **mẹo cắt tỉa A-Priori ngay trên luồng**) giải quyết trọn vẹn bài toán cập nhật xu hướng trực tuyến (*Concept Drift*) với chi phí bộ nhớ được kiểm soát chặt ở ngưỡng cắt `0.5`, tạo thành mảnh ghép thứ 3 hoàn chỉnh: **Tĩnh chuẩn xác (`A-Priori`) $\rightarrow$ Tĩnh tối ưu RAM (`PCY`) $\rightarrow$ Động theo luồng thời gian thực (`Decaying Windows`)**.
