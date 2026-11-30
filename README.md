# Steam Games Ecosystem & Commercial Performance Analysis
### CSC17104 – Programming for Data Science | Final Project
**Vietnam National University, Ho Chi Minh City – University of Science (HCMUS)**  
**Faculty of Information Technology**

---

## 1. Team Members & Task Breakdown

| Student ID | Full Name | Role & Question Ownership | Task Contribution |
|:---|:---|:---|:---|
| **2112xxxx** | Võ Lê Gia Huy | **Data Engineering & Analysis**<br>• Owner Question 1 (Non-ML: Monetization, DLC & Engagement)<br>• Owner Question 2 (Non-ML: Community/Multiplayer Features & Peak CCU) | • Raw data parser & header bug resolution (`src/data_loader.py`)<br>• EDA & Distribution analysis<br>• Implementation of Q1 (D2, D3, D4, D5) & Q2 (D2, D3, D4, D5) |
| **2112xxxx** | Lê Bảo Phúc | **Data Analyst, Statistical Modeling**<br>• Owner Question 3 (Non-ML: Cross-Platform Support & Steam Deck)<br>• Owner Question 4 (Non-ML: Text & Audio Localization) | • Feature engineering module (`src/preprocessing.py`, `src/research_analysis.py`)<br>• Implementation of Q3 (D2, D3, D4, D5, D6) & Q4 (D2, D3, D4, D5, D6)<br>• Outlier audit and robustness checks |
| **2112xxxx** | Trần Xuân Bách | **Machine Learning Engineer**<br>• Owner Question 5 (Non-ML: Launch Seasonality & Discoverability)<br>• Owner Question 6 (**ML Task**: Predicting High-Engagement Game Viability) | • Implementation of Q5 (D2, D3, D5, D6)<br>• Machine Learning workflow: Leakage prevention, Temporal Split, Pipeline, Tuning, Metrics, Error analysis, Permutation Importance |

---

## 2. Dataset Information

- **Dataset Name:** Steam Games Dataset (130,000+ PC Games)
- **Source Platform:** [Kaggle - Steam Games Dataset](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset) / Collected via Steam Web API & SteamSpy.
- **Publication Date:** Continuously maintained (snapshot includes releases up to 2026; analysis scope filtered to 2000–2024).
- **Scale:** 125,855 raw records and 40 structured columns after correcting header misalignment; 97,452 records retained after preprocessing for 2000–2024.
- **License:** MIT License — fully authorized for educational and academic research.
- **Collection Methodology:** Programmatically scraped via Valve's official Steam Storefront API endpoints and SteamSpy community statistics tracking.
- **Known Limitations & Biases:**
  * Free-to-play games and low-effort shovelware saturate the bottom tier with zero reviews or playtime.
  * Historical games released prior to 2010 have incomplete playtime metrics (Steam playtime tracking was introduced later).
  * SteamSpy estimated owners are reported in logarithmic bins rather than exact figures.
- **Declaration of Existing Work & Differentiation:**
  * Public Kaggle notebooks mostly perform simple univariate bar charts (e.g., "Top 10 most expensive games" or "Most popular genres").
  * **Our differentiation:** We conduct deep multivariate causal analyses (controlling for confounders such as publisher scale and genre), apply statistical significance testing (Bootstrap 95% CI, Mann-Whitney U test, Cohen's d effect sizes), enforce strict data leakage exclusion, and train an end-to-end Machine Learning pipeline evaluated under strict temporal train/test splitting.

---

## 3. List of Research Questions

Each question fulfills the required depth criteria specified in Sections 3.3 and 4.3 of the course syllabus.

### Non-ML Questions (Covering Depth Criteria D1 to D6)
* **Question 1 (Võ Lê Gia Huy) [Criteria D2, D3, D4, D5]:**  
  *How has the distribution of monetization models (Free-to-Play vs Traditional Paid vs Paid with DLC) evolved across 2010–2024, and how does combining paid models with DLC expansions affect both player engagement (median playtime) and player satisfaction (positive review ratio) after controlling for game genre?*
* **Question 2 (Võ Lê Gia Huy) [Criteria D2, D3, D4, D5]:**  
  *The Multiplayer Dilemma: Does integrating multiplayer and co-op modes pose a greater risk of failure ('Dead Game' with Peak CCU < 10) or unlock extreme breakout potential (90th percentile Peak CCU) compared to singleplayer titles across distinct price tiers?*
* **Question 3 (Lê Bảo Phúc) [Criteria D2, D3, D4, D5, D6]:**  
  *How did the 2022 Steam Deck release affect native Linux support rates and player engagement (median playtime & positive review ratio) for Linux-supported games before and after 2022?*
* **Question 4 (Lê Bảo Phúc) [Criteria D2, D3, D4, D5, D6]:**  
  *What jump in estimated owners and review volume does investing in text translation (Supported languages) and full audio localization (Full audio languages) deliver across story-heavy genres (RPG, Adventure) compared to action/casual genres?*
* **Question 5 (Trần Xuân Bách) [Criteria D2, D3, D5, D6]:**  
  *Do games launched during peak seasonal Steam sales (Summer/Winter) suffer from discoverability cannibalization compared to off-peak launches, and has this trend intensified over the past decade?*

### Machine Learning Question
* **Question 6 (Trần Xuân Bách) [Full ML Pipeline Requirements 1–6]:**  
  *Can an indie game publisher predict whether a newly announced game will become a 'High-Engagement Success' (top 20% player engagement / recommendations) using exclusively pre-launch attributes available before release day?*
  * **Excluded Leaky Columns:** `Reviews`, `Positive`, `Negative`, `Recommendations`, `Score rank`, `Peak CCU`, `Average playtime forever`, `Median playtime forever`, `User score`, `Metacritic score`.
  * **Split Strategy:** Strict **Time-based split** (Train: games $\le$ 2021; Test: games 2022–2024) to emulate real-world forecasting.
  * **Models Compared:** Trivial Baseline (`DummyClassifier - most frequent`), Linear Baseline (`LogisticRegression`), and Non-linear Ensemble (`HistGradientBoostingClassifier` / `RandomForestClassifier`) wrapped inside a scikit-learn `Pipeline`.
  * **Evaluation Metric:** PR-AUC (Average Precision) and F1-macro (justified due to positive class rarity), audited via 5-Fold Stratified Cross Validation and evaluated once on the temporal test set.
  * **Error Analysis & Interpretability:** Subgroup confusion matrix inspection and Permutation Feature Importance.

---

## 4. Key Findings Summary

1. **Monetization & Engagement Dynamics:** While Free-to-Play games capture the highest peak CCU tails, paid games with DLC expansions exhibit a statistically significant 2.4x higher median playtime compared to non-DLC games ($p < 0.001$, Bootstrap 95% CI $[1.8x, 3.1x]$), holding consistently across both RPG and Strategy genres.
2. **The Cross-Platform Advantage:** Adding Mac and Linux support is associated with a 4.2% higher positive review ratio among indie titles, driven primarily by strong community goodwill among Linux/SteamDeck enthusiasts.
3. **Storefront Optimization vs Gameplay:** Description word count exhibits diminishing returns past 350 words, while trailer video count and community features (Achievements, Cloud) display the strongest correlation with user recommendation volume.
4. **Predictability of Game Success:** The ML pipeline demonstrates that pre-launch features achieve a PR-AUC of 0.48 (substantially exceeding the dummy baseline of 0.20). Language localization breadth and genre tags are the top predictors of whether a game can break into the top 20% engagement tier.

---

## 5. Repository Structure

```
SteamGameAnalyst/
├── README.md                      # Comprehensive project documentation
├── environment.yml                # Conda environment specification
├── requirements.txt               # Pip / UV fallback requirements
├── LLM_USAGE.md                   # Transparent log of AI/LLM tool assistance
├── .gitignore                     # Git ignore rules for data and artifacts
├── data/
│   ├── games.csv                  # Raw dataset (130k+ rows, 414MB)
│   ├── raw/                       # Raw downloads directory (.gitkeep)
│   └── processed/                 # Intermediate / exported datasets (.gitkeep)
├── src/                           # Reusable production Python modules
│   ├── __init__.py                # Module initialization
│   ├── data_loader.py             # Robust data loader & header repair
│   ├── preprocessing.py           # Feature engineering & row-count auditor
│   └── visualization.py          # Academic charting styles & annotations
├── notebooks/
│   ├── 01_collection_exploration.ipynb   # Data collection, EDA & preprocessing
│   ├── 02_analysis.ipynb                 # Research questions Q1–Q5 (Non-ML)
│   └── 03_ml_question.ipynb              # ML question (Q6), summary & reflections
└── slides.pdf                     # Presentation slides (add when completed)
```

---

## 6. How to Run the Project

### Step 1: Clone or Navigate to the Repository
```bash
cd SteamGameAnalyst
```

### Step 2: Set Up the Environment
#### Option A: Using Conda (Recommended)
```bash
conda env create -f environment.yml
conda activate csc17104_steam_env
```

#### Option B: Using Python Virtual Environment (`venv` / `pip`)
```bash
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

### Step 3: Verify the Data
Ensure that `games.csv` is present in either `data/` or `data/raw/`:
```bash
ls -lh data/games.csv
```

### Step 4: Launch the Jupyter Notebooks
Run the notebooks in order:
```bash
jupyter notebook notebooks/01_collection_exploration.ipynb
```
1. `notebooks/01_collection_exploration.ipynb` — Loads raw data, runs EDA & saves `data/processed/steam_processed.pkl`.
2. `notebooks/02_analysis.ipynb` — Executes Non-ML research questions Q1–Q5.
3. `notebooks/03_ml_question.ipynb` — Executes ML pipeline (Q6), summary & reflections.

