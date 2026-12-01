# Phân Tích Hệ Sinh Thái & Hiệu Quả Thương Mại Game Trên Steam
### CSC17104 – Lập Trình Cho Khoa Học Dữ Liệu | Đồ Án Cuối Kỳ
**Trường Đại học Khoa học Tự nhiên – ĐHQG TP.HCM (HCMUS)**  
**Khoa Công nghệ Thông tin**

---

## 1. Thành Viên Nhóm & Phân Công Công Việc

| MSSV         | Họ và Tên      | Vai Trò & Phụ Trách Câu Hỏi                                                                                                                                                                   | Đóng Góp Chính                                                                                                                                                                                                                    |
| :----------- | :------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **2112xxxx** | Võ Lê Gia Huy  | **Kỹ thuật dữ liệu & Phân tích**<br>• Chủ nhiệm Câu hỏi 1 (Non-ML: Mô hình kiếm tiền, DLC & Mức độ gắn kết)<br>• Chủ nhiệm Câu hỏi 2 (Non-ML: Chế độ Multiplayer & Peak CCU)                  | • Xử lý đọc dữ liệu thô & khắc phục lỗi lệch header (`src/data_loader.py`)<br>• Khám phá dữ liệu (EDA) & phân tích phân phối<br>• Triển khai Q1 (D2, D3, D4, D5) & Q2 (D1, D2, D3, D4, D5)                                        |
| **2112xxxx** | Lê Bảo Phúc    | **Phân tích dữ liệu & Mô hình hóa thống kê**<br>• Chủ nhiệm Câu hỏi 3 (Non-ML: Hỗ trợ Linux & Thiết bị Steam Deck)<br>• Chủ nhiệm Câu hỏi 4 (Non-ML: Bản địa hóa văn bản & lồng tiếng)        | • Xây dựng module trích xuất đặc trưng (`src/preprocessing.py`, `src/research_analysis.py`)<br>• Triển khai Q3 (D2, D3, D4, D5, D6) & Q4 (D2, D3, D4, D5, D6)<br>• Kiểm toán ngoại lai & kiểm tra độ bền vững (robustness checks) |
| **2112xxxx** | Trần Xuân Bách | **Kỹ sư Học máy (Machine Learning)**<br>• Chủ nhiệm Câu hỏi 5 (Non-ML: Mùa vụ phát hành & Khả năng tiếp cận)<br>• Chủ nhiệm Câu hỏi 6 (**ML Task**: Dự báo tiềm năng thành công của game mới) | • Triển khai Q5 (D2, D3, D5, D6)<br>• Quy trình Machine Learning: Chống rò rỉ dữ liệu, chia tập theo thời gian, Pipeline, tinh chỉnh siêu tham số, đánh giá, phân tích lỗi & Permutation Importance                               |

---

## 2. Thông Tin Bộ Dữ Liệu

- **Tên bộ dữ liệu:** Steam Games Dataset (130,000+ PC Games)
- **Nguồn dữ liệu:** [Kaggle - Steam Games Dataset](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset) / Thu thập qua Steam Web API & SteamSpy.
- **Thời điểm cập nhật:** Duy trì liên tục (bản snapshot bao gồm các phát hành đến năm 2026; phạm vi phân tích lọc trong giai đoạn 2000–2024).
- **Quy mô:** 125,855 bản ghi thô và 40 cột có cấu trúc (sau khi khắc phục lỗi lệch cột ở header gốc); giữ lại 97,452 bản ghi sau tiền xử lý cho giai đoạn 2000–2024.
- **Giấy phép:** MIT License — được phép sử dụng cho mục đích học tập và nghiên cứu học thuật.
- **Phương pháp thu thập:** Thu thập tự động thông qua các API chính thức của Steam Storefront (Valve) và thống kê cộng đồng từ SteamSpy.
- **Hạn chế & Thiên lệch đã biết:**
  * Các game Free-to-Play và game chất lượng thấp (shovelware) chiếm tỷ trọng lớn ở tầng đáy với 0 đánh giá hoặc 0 giờ chơi.
  * Các tựa game lịch sử phát hành trước năm 2010 bị khuyết thông tin thời gian chơi (do Steam triển khai hệ thống đo playtime muộn hơn).
  * Số người sở hữu ước tính (`Estimated owners`) từ SteamSpy được báo cáo theo các khoảng logarit thay vì con số chính xác tuyệt đối.
- **Tuyên bố về công trình hiện có & Điểm khác biệt của nhóm:**
  * Các notebook công khai trên Kaggle chủ yếu chỉ vẽ biểu đồ cột đơn biến đơn giản (ví dụ: "Top 10 game đắt nhất" hay "Thể loại phổ biến nhất").
  * **Điểm khác biệt của nhóm:** Thực hiện phân tích đa biến có kiểm soát biến gây nhiễu (quy mô nhà phát hành, thể loại, phân khúc giá), áp dụng kiểm định thống kê chặt chẽ (Bootstrap 95% CI, Mann-Whitney U test, Chi-square, Kruskal-Wallis), loại trừ triệt để rò rỉ dữ liệu và xây dựng pipeline Học máy hoàn chỉnh đánh giá trên tập kiểm thử tách theo thời gian.

---

## 3. Danh Sách Câu Hỏi Nghiên Cứu

Mỗi câu hỏi đều đáp ứng đầy đủ các tiêu chí chiều sâu được quy định tại Mục 3.3 và 4.3 của đề cương môn học.

### Các câu hỏi Non-ML (Bao phủ các tiêu chí chiều sâu D1 đến D6)
* **Câu hỏi 1 (Võ Lê Gia Huy) [Tiêu chí D2, D3, D4, D5]:**  
  *Xu hướng lựa chọn mô hình kinh doanh (Free-to-Play vs Trả phí truyền thống vs Trả phí có DLC) đã tiến hóa như thế nào trong giai đoạn 2010–2024; và giữa các mô hình này, việc áp dụng chiến lược bán kèm DLC tác động như thế nào đến sự gắn kết (thời gian chơi trung vị) lẫn mức độ hài lòng (tỷ lệ đánh giá tích cực) của người chơi sau khi kiểm soát theo Thể loại game?*
* **Câu hỏi 2 (Võ Lê Gia Huy) [Tiêu chí D1, D2, D3, D4, D5]:**  
  *Nghịch lý Game chơi mạng (The Multiplayer Dilemma): Việc tích hợp chế độ chơi mạng (Multiplayer, PvP, Co-op) mang lại tiềm năng bứt phá kỷ lục người chơi đồng thời (Peak CCU ở phân vị thứ 90) hay tạo ra rủi ro 'chết yểu' (Dead Game với Peak CCU < 10) lớn hơn so với Game chơi đơn (Singleplayer) trên từng Phân khúc giá của trò chơi?*
* **Câu hỏi 3 (Lê Bảo Phúc) [Tiêu chí D2, D3, D4, D5, D6]:**  
  *Sự ra mắt của thiết bị cầm tay Steam Deck (đầu năm 2022) có đi kèm với sự thay đổi về tỷ lệ hỗ trợ hệ điều hành Linux của các nhà phát triển và mức độ tương tác (thời gian chơi trung vị & tỷ lệ đánh giá tích cực) của nhóm game hỗ trợ Linux trước và sau năm 2022 như thế nào?*
* **Câu hỏi 4 (Lê Bảo Phúc) [Tiêu chí D2, D3, D4, D5, D6]:**  
  *Việc đầu tư dịch thuật văn bản (`Supported languages`) và lồng tiếng đầy đủ (`Full audio languages`) mang lại bước nhảy vọt nào về ước tính số lượng người sở hữu (`Estimated owners`) và lượng đánh giá ở các thể loại nặng cốt truyện (RPG, Adventure) so với thể loại hành động/giải trí (Action, Casual)?*
* **Câu hỏi 5 (Trần Xuân Bách) [Tiêu chí D2, D3, D5, D6]:**  
  *Các tựa game phát hành vào mùa giảm giá cao điểm (Summer/Winter Sales) có bị giảm mức độ tiếp cận ban đầu do cạnh tranh (discoverability cannibalization) so với các giai đoạn thấp điểm không, và xu hướng này thay đổi thế nào qua thập kỷ qua?*

### Câu hỏi Machine Learning
* **Câu hỏi 6 (Trần Xuân Bách) [Đáp ứng đầy đủ 6 yêu cầu ML Pipeline]:**  
  *Liệu một nhà phát hành game độc lập (Indie Publisher) có thể dự báo một tựa game mới công bố có trở thành 'Game thành công cao về mức độ đón nhận' (Top 20% lượt đề xuất / tương tác) hay không, chỉ bằng các thuộc tính tiền phát hành có sẵn trước ngày mở bán?*
  * **Các cột bị loại trừ để tránh rò rỉ dữ liệu:** `Reviews`, `Positive`, `Negative`, `Recommendations`, `Score rank`, `Peak CCU`, `Average playtime forever`, `Median playtime forever`, `User score`, `Metacritic score`.
  * **Chiến lược chia tập dữ liệu:** Chia nghiêm ngặt theo thời gian (**Time-based split**: Train gồm game phát hành $\le$ 2021; Test gồm game 2022–2024) để mô phỏng bài toán dự báo thực tế.
  * **Các mô hình đối sánh:** Baseline ngẫu nhiên (`DummyClassifier - most frequent`), Baseline tuyến tính (`LogisticRegression`) và Mô hình Ensemble phi tuyến (`HistGradientBoostingClassifier` / `RandomForestClassifier`) đóng gói trong `Pipeline` của scikit-learn.
  * **Thước đo đánh giá:** PR-AUC (Average Precision) và F1-macro (phù hợp với bài toán mất cân bằng lớp), tinh chỉnh qua 5-Fold Stratified Cross Validation và đánh giá duy nhất một lần trên tập kiểm thử thời gian.
  * **Phân tích lỗi & Diễn giải mô hình:** Kiểm tra ma trận nhầm lẫn theo nhóm con và đánh giá mức độ quan trọng đặc trưng bằng Permutation Feature Importance.

---

## 4. Tóm Tắt Các Phát Hiện Chính

1. **Chiến lược kiếm tiền & Mức độ gắn kết:** Game trả phí đạt tỷ lệ đánh giá tích cực trung vị cao hơn game miễn phí (+5.38 điểm %, $p < 0.001$), trong khi việc bổ sung DLC giúp tăng thời gian chơi trung vị từ 3.25 giờ lên 4.25 giờ (+30.8%, $p < 0.001$), đặc biệt rõ rệt ở thể loại RPG và Strategy.
2. **Nghịch lý Game chơi mạng:** Có tới 49.57% (Free) đến 59.70% (Budget <$10) game Multiplayer rơi vào ngưỡng "Dead Game" (Peak CCU < 10), nhưng ở nhóm dẫn đầu (phân vị thứ 90), game Multiplayer bứt phá gấp 11.5 lần (Free) đến 17.2 lần (Premium >$30) so với game Singleplayer.
3. **Hỗ trợ Linux & Steam Deck:** Tỷ lệ game có bản build Native Linux không bùng nổ sau năm 2022 nhờ lớp tương thích Proton trên Steam Deck, nhưng nhóm game hỗ trợ Linux luôn duy trì mức thiện cảm đánh giá cao hơn từ +4.39 đến +5.86 điểm % sau khi chuẩn hóa theo phân khúc giá.
4. **Khả năng dự báo thành công của game (Q6 - ML):** Pipeline Học máy gồm 15 đặc trưng tiền phát hành (đã loại bỏ `DLC count`, `Discount`, bổ sung lịch sử quá khứ `< Release_Year` của Publisher/Developer, tune bằng 5-Fold `GridSearchCV`) đạt **PR-AUC = 0.444** và **ROC-AUC = 0.941** trên tập Test `2022–2024` (gấp **~20.1 lần** Trivial Baseline `0.022`, Recall `85.2%`), với `Pub_Past_Hits`, `Language_Count` và `Social_Feature_Score` là 3 yếu tố dự báo mạnh nhất.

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
│   ├── research_analysis.py               # Hàm hỗ trợ phân tích thống kê & Bootstrap CI
│   └── visualization.py                   # Cấu hình style biểu đồ & gán nhãn dữ liệu
├── notebooks/
│   ├── 01_collection_exploration.ipynb    # Thu thập dữ liệu, EDA & xuất dữ liệu sạch
│   ├── 02_analysis.ipynb                  # Phân tích các câu hỏi nghiên cứu Q1–Q5 (Non-ML)
│   └── 03_ml_question.ipynb               # Quy trình Machine Learning (Q6), tổng kết & phản ánh
└── slides.pdf                             # Slide thuyết trình (bổ sung khi hoàn thiện)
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
Đảm bảo file `games.csv` đã được đặt trong thư mục `data/` hoặc `data/raw/`:
```bash
ls -lh data/raw/games.csv
```

### Bước 4: Khởi chạy các Jupyter Notebook theo đúng thứ tự
Mở và chạy lần lượt 3 notebook từ trên xuống dưới:
```bash
jupyter notebook notebooks/01_collection_exploration.ipynb
```
1. [`notebooks/01_collection_exploration.ipynb`](file:///d:/Study/HK5/Code4DataScience/SteamGameAnalyst/notebooks/01_collection_exploration.ipynb) — Nạp dữ liệu thô, khám phá dữ liệu (EDA), làm sạch và lưu ra file `data/processed/steam_processed.pkl`.
2. [`notebooks/02_analysis.ipynb`](file:///d:/Study/HK5/Code4DataScience/SteamGameAnalyst/notebooks/02_analysis.ipynb) — Thực thi phân tích thống kê cho 5 câu hỏi nghiên cứu Non-ML (Q1–Q5).
3. [`notebooks/03_ml_question.ipynb`](file:///d:/Study/HK5/Code4DataScience/SteamGameAnalyst/notebooks/03_ml_question.ipynb) — Thực thi quy trình Machine Learning (Q6), tổng kết và phản ánh cá nhân.
