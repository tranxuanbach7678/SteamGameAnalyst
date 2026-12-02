# Phân Tích Hệ Sinh Thái & Hiệu Quả Thương Mại Game Trên Steam
### CSC17104 – Lập Trình Cho Khoa Học Dữ Liệu | Đồ Án Cuối Kỳ
**Trường Đại học Khoa học Tự nhiên – ĐHQG TP.HCM (HCMUS)**  
**Khoa Công nghệ Thông tin**

---

## 1. Thành Viên Nhóm & Phân Công Công Việc

| MSSV         | Họ và Tên      | Vai Trò & Phụ Trách Câu Hỏi                                                                                                                                                                                  | Đóng Góp Chính                                                                                                                                                                                                             |
| :----------- | :------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **24122004** | Võ Lê Gia Huy  | **Kỹ thuật dữ liệu & Phân tích**<br>- Chủ nhiệm Câu hỏi 1 (Non-ML: Mô hình kiếm tiền, DLC & Mức độ gắn kết)<br>- Chủ nhiệm Câu hỏi 2 (Non-ML: Chế độ Multiplayer & Peak CCU)                                 | - Xử lý đọc dữ liệu thô & sửa lỗi lệch cột header (`src/data_loader.py`)<br>- Khám phá dữ liệu (EDA) & phân tích phân phối<br>- Triển khai Q1 (D2, D3, D4, D5) & Q2 (D2, D3, D4, D5)                                       |
| **24122021** | Lê Bảo Phúc    | **Phân tích dữ liệu & Thống kê**<br>- Chủ nhiệm Câu hỏi 3 (Non-ML: Mức độ tập trung người chơi & Hệ số Gini)<br>- Chủ nhiệm Câu hỏi 4 (Non-ML: Bản địa hóa văn bản & lồng tiếng)                             | - Xây dựng module tiền xử lý & thống kê (`src/preprocessing.py`, `src/research_analysis.py`)<br>- Triển khai Q3 (D2, D3, D4, D5, D6) & Q4 (D2, D3, D4, D5, D6)<br>- Xử lý ngoại lai & kiểm tra độ vững (robustness checks) |
| **24122028** | Trần Xuân Bách | **Kỹ sư Học máy (Machine Learning)**<br>- Chủ nhiệm Câu hỏi 5 (Non-ML: Mùa giảm giá Steam & Khả năng tiếp cận ban đầu)<br>- Chủ nhiệm Câu hỏi 6 (**ML Task**: Dự báo tiềm năng thành công trước ngày mở bán) | - Triển khai Q5 (D2, D3, D5, D6)<br>- Quy trình Machine Learning: Chống rò rỉ dữ liệu, chia tập theo thời gian, Pipeline, tinh chỉnh siêu tham số, đánh giá, phân tích lỗi & Permutation Importance                        |

---

## 2. Thông Tin Bộ Dữ Liệu

- **Tên bộ dữ liệu:** Steam Games Dataset (130,000+ PC Games)
- **Nguồn dữ liệu:** [Kaggle - Steam Games Dataset](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset) / Thu thập qua Steam Web API & SteamSpy.
- **Thời điểm cập nhật:** Duy trì liên tục (bản snapshot bao gồm các phát hành đến năm 2026; phạm vi phân tích lọc trong giai đoạn 2000–2024).
- **Quy mô:** `130,100` bản ghi thô và `40` cột có cấu trúc (sau khi khắc phục lỗi dính tên cột `'DiscountDLC count'` ở header gốc); giữ lại `97,452` bản ghi sau tiền xử lý và khử trùng lặp cho giai đoạn `2000–2024`.
- **Giấy phép:** MIT License — được phép sử dụng cho mục đích học tập và nghiên cứu học thuật.
- **Phương pháp thu thập:** Thu thập tự động thông qua các API công khai của Steam Storefront (Valve) và thống kê cộng đồng từ SteamSpy.
- **Hạn chế & Thiên lệch đã biết:**
  - Các game Free-to-Play và game quy mô siêu nhỏ chiếm tỷ trọng lớn ở tầng đáy với 0 đánh giá hoặc 0 giờ chơi.
  - Khoảng 79% game ít người chơi không được ghi nhận dữ liệu thời gian chơi (`Average playtime forever == 0`).
  - Số người sở hữu ước tính (`Estimated owners`) từ SteamSpy chỉ được báo cáo theo các khoảng rộng thay vì con số chính xác tuyệt đối.
- **Tuyên bố về công trình hiện có & Điểm khác biệt của nhóm:**
  - Các notebook công khai trên Kaggle chủ yếu dừng ở thống kê mô tả đơn biến (ví dụ: đếm thể loại phổ biến nhất hoặc giá bán trung bình).
  - **Điểm khác biệt của nhóm:** Phân tích đa biến có kiểm soát biến gây nhiễu (thể loại, phân khúc giá, năm phát hành), áp dụng kiểm định phi tham số và khoảng tin cậy Bootstrap 95%, loại bỏ triệt để biến rò rỉ hậu phát hành và xây dựng Pipeline Học máy đánh giá trên tập kiểm thử tách theo thời gian.

---

## 3. Danh Sách Câu Hỏi Nghiên Cứu

### Các câu hỏi Non-ML (Bao phủ các tiêu chí chiều sâu D2 đến D6)
- **Câu hỏi 1 (Võ Lê Gia Huy) [Tiêu chí D2, D3, D4, D5]:**  
  *Xu hướng lựa chọn mô hình kinh doanh (Free-to-Play, Paid không DLC, Paid có DLC) đã thay đổi thế nào trong giai đoạn 2010–2024; và việc phát hành kèm DLC tác động ra sao đến thời gian chơi trung vị cùng tỷ lệ đánh giá tích cực sau khi kiểm soát theo Thể loại game?*
- **Câu hỏi 2 (Võ Lê Gia Huy) [Tiêu chí D2, D3, D4, D5]:**  
  *Nghịch lý Game chơi mạng: Việc tích hợp chế độ chơi mạng (Multiplayer, PvP, Co-op) mang lại tiềm năng bứt phá người chơi đồng thời ở phân vị thứ 90 (`P90 Peak CCU`) hay tạo ra rủi ro thiếu người chơi (`Peak CCU < 10`) lớn hơn so với game chơi đơn trên từng Phân khúc giá?*
- **Câu hỏi 3 (Lê Bảo Phúc) [Tiêu chí D2, D3, D4, D5, D6]:**  
  *Khi lượng game phát hành hàng năm trên Steam tăng mạnh (2012–2024), sự chú ý của người chơi có ngày càng dồn vào nhóm nhỏ game dẫn đầu (`Gini`, thị phần `Top 1%` / `Top 10%`) hay không, và mức độ tập trung này khác nhau thế nào giữa các Phân khúc giá và Thể loại?*
- **Câu hỏi 4 (Lê Bảo Phúc) [Tiêu chí D2, D3, D4, D5, D6]:**  
  *Việc đầu tư dịch thuật văn bản (`Supported languages`) và lồng tiếng đầy đủ (`Full audio languages`) đi kèm mức chênh lệch nào về số người sở hữu ước tính và lượng đánh giá ở dòng game cốt truyện (`RPG/Adventure`) so với dòng hành động/giải trí (`Action/Casual`)?*
- **Câu hỏi 5 (Trần Xuân Bách) [Tiêu chí D2, D3, D5, D6]:**  
  *Các tựa game phát hành đúng vào mùa giảm giá cao điểm của Steam (`Summer Sale` T6–T7 và `Winter Sale` T11–T12) có bị giảm tỷ lệ tiếp cận người chơi ban đầu và thứ hạng đánh giá trong năm so với các tháng thường không, và quy luật này có giữ vững trước và sau năm 2020 không?*

### Câu hỏi Machine Learning
- **Câu hỏi 6 (Trần Xuân Bách) [Đáp ứng đầy đủ 6 yêu cầu ML Pipeline]:**  
  *Liệu một nhà phát hành game độc lập (Indie Publisher) có thể dự báo xác suất một dự án game mới công bố lọt vào Nhóm thành công cao (Top 20% lượt đề xuất trong nhóm game có tương tác) hay không, chỉ dựa trên thông tin cửa hàng và lịch sử quá khứ của hãng trước ngày mở bán?*
  - **Các cột bị loại trừ để tránh rò rỉ dữ liệu:** `Reviews`, `Positive`, `Negative`, `Total_Reviews`, `Positive_Review_Ratio`, `Recommendations`, `Estimated owners`, `Score rank`, `Peak CCU`, `Average playtime forever`, `Median playtime forever`, `User score`, `Metacritic score`, `DLC count`, `Discount`, `Movies`.
  - **Chiến lược chia tập dữ liệu:** Chia theo thời gian (**Temporal Split**: Train gồm game phát hành `<= 2021`; Test gồm game `2022–2024`), tính ngưỡng mục tiêu và danh sách thể loại hoàn toàn trên tập Train.
  - **Các mô hình đối sánh:** `DummyClassifier (most_frequent)`, `LogisticRegression` và `HistGradientBoostingClassifier` đóng gói trong `Pipeline` + `ColumnTransformer` của scikit-learn.
  - **Thước đo đánh giá:** `PR-AUC` (Average Precision), `ROC-AUC`, `F1-Macro`, tinh chỉnh siêu tham số bằng `5-Fold Stratified GridSearchCV` trên tập Train và đánh giá một lần duy nhất trên tập Test.
  - **Phân tích lỗi & Diễn giải mô hình:** Kiểm tra ma trận nhầm lẫn, tỷ lệ Báo ảo / Bỏ sót theo phân khúc giá kèm ví dụ thực tế, và tính `Permutation Feature Importance`.

---

## 4. Tóm Tắt Các Phát Hiện Chính

1. **Chiến lược kiếm tiền & Mức độ gắn kết (Q1):** Game trả phí đạt tỷ lệ hài lòng trung vị cao hơn game miễn phí (`+5.38` điểm %, $p < 0.001$), và các game trả phí có DLC đạt thời gian chơi trung vị `4.25` giờ so với `3.25` giờ của nhóm không DLC ($p < 0.001$) trên cả 4 thể loại chính.
2. **Nghịch lý Game chơi mạng (Q2):** Khoảng `49.6%` – `59.7%` game Multiplayer giá rẻ dừng ở mức `Peak CCU < 10`, nhưng ở nhóm dẫn đầu (phân vị 90), Multiplayer tạo lưu lượng cao gấp `11.5` đến `17.2` lần game Singleplayer.
3. **Mức độ tập trung "kẻ thắng lấy tất cả" (Q3):** Hệ số bất bình đẳng `Gini` tăng từ `0.879` (2014) lên `0.979` (2024), trong đó riêng `Top 1%` tựa game chiếm `82.1%` tổng lượt đánh giá; phân khúc `Mid-tier ($10–$30)` có mức phân bổ cân bằng nhất (`Top 1%` chiếm `59.6%`).
4. **Hiệu quả bản địa hóa ngôn ngữ (Q4):** Đa ngôn ngữ văn bản (`>= 2` ngôn ngữ) gắn với lượng đánh giá cao gấp `2.86x` ở dòng `RPG/Adventure` (so với `2.20x` ở `Action/Casual`), vượt trội về hiệu quả chi phí so với đầu tư đa lồng tiếng (`1.67x – 1.71x`).
5. **Thời điểm phát hành & Dự báo tiền phát hành (Q5, Q6):** Phát hành trùng `Winter Sale` (T11–T12) làm tỷ lệ đạt tối thiểu 10 đánh giá giảm xuống mức thấp nhất năm (`55.28%`, $p < 10^{-33}$). Mô hình `HistGradientBoosting` đạt **`PR-AUC = 0.444`** và **`ROC-AUC = 0.941`** trên tập Test `2022–2024` (cao gấp `~20.1` lần Baseline `0.022`), với `Pub_Past_Hits`, `Language_Count` và `Social_Feature_Score` là 3 đặc trưng quan trọng nhất.

---

## 5. Cấu Trúc Thư Mục

```text
SteamGameAnalyst/
├── README.md                              # Tài liệu mô tả tổng quan dự án
├── environment.yml                        # Cấu hình môi trường Conda
├── requirements.txt                       # Danh sách thư viện cài đặt qua pip
├── LLM_USAGE.md                           # Nhật ký minh bạch việc sử dụng công cụ AI/LLM
├── .gitignore                             # Cấu hình bỏ qua file dữ liệu nặng và file tạm
├── data/
│   ├── games.csv                          # Tập dữ liệu thô (130k+ dòng, ~400MB)
│   ├── raw/                               # Thư mục chứa dữ liệu gốc tải về (.gitkeep)
│   └── processed/                         # Thư mục lưu dữ liệu đã tiền xử lý (.gitkeep)
├── src/                                   # Các module Python tái sử dụng
│   ├── __init__.py                        # Khởi tạo package
│   ├── data_loader.py                     # Đọc dữ liệu thô & sửa lỗi lệch cột header
│   ├── preprocessing.py                   # Tiền xử lý, trích xuất đặc trưng & kiểm toán số dòng
│   ├── research_analysis.py               # Hàm đếm ngôn ngữ & tính Bootstrap CI phân tầng
│   └── visualization.py                   # Cấu hình giao diện biểu đồ & gán nhãn cột
└── notebooks/
    ├── 01_collection_exploration.ipynb    # Thu thập dữ liệu, EDA & xuất dữ liệu sạch
    ├── 02_analysis.ipynb                  # Phân tích các câu hỏi nghiên cứu Q1–Q5 (Non-ML)
    └── 03_ml_question.ipynb               # Quy trình Machine Learning (Q6), tổng kết & phản ánh
```

---

## 6. Hướng Dẫn Cài Đặt & Chạy Dự Án

### Bước 1: Truy cập thư mục dự án
```bash
cd SteamGameAnalyst
```

### Bước 2: Thiết lập môi trường Python
#### Cách A: Sử dụng Conda (Khuyên dùng)
```bash
conda env create -f environment.yml
conda activate csc17104_steam_env
```

#### Cách B: Sử dụng Python Virtual Environment (`venv` / `pip`)
```bash
python -m venv venv
# Trên Windows:
.\venv\Scripts\activate
# Trên Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### Bước 3: Kiểm tra dữ liệu đầu vào
Đảm bảo file `games.csv` được đặt trong thư mục `data/` hoặc `data/raw/`.

### Bước 4: Khởi chạy các Jupyter Notebook theo đúng thứ tự
Mở và chạy lần lượt 3 notebook từ trên xuống dưới:
```bash
jupyter notebook notebooks/01_collection_exploration.ipynb
```
1. `notebooks/01_collection_exploration.ipynb` — Nạp dữ liệu thô, khám phá dữ liệu (EDA), làm sạch và lưu ra file `data/processed/steam_processed.pkl`.
2. `notebooks/02_analysis.ipynb` — Thực thi phân tích thống kê cho 5 câu hỏi nghiên cứu Non-ML (Q1–Q5).
3. `notebooks/03_ml_question.ipynb` — Thực thi quy trình Machine Learning (Q6), tổng kết và phản ánh cá nhân.
