# RoadSafe Insights — Complete Project Knowledge & Presentation Guide

This document explains every technical and user-facing part of the **Traffic Accident Analysis & Severity Risk Studio** project—where the data comes from, why nothing is saved to your laptop, how the data mining and machine learning algorithms work, and what every element in the web interface does—so you can confidently explain the entire project to your teacher.

---

## 1. Project Goal & Problem Statement

- **Objective:** Mine real-world road traffic accident records to discover which environmental, road, vehicle, driver, and crash factors are most strongly associated with **accident severity**, train a machine learning classifier to predict severity, and connect the trained model to a human-friendly web interface.
- **Target Variable (`Accident_severity`):** A 3-class classification problem:
  1. **Slight Injury** — Minor injury, no hospitalization required.
  2. **Serious Injury** — Significant injury requiring medical attention/hospitalization.
  3. **Fatal Injury** — Accident resulting in loss of life.

---

## 2. Where the Database Comes From & "No Local Dataset" Design

### Dataset Origin
- **Source:** Real-world police road traffic accident records originally compiled from the **Addis Ababa Sub-city Police Departments** (widely known as the **RTA Road Traffic Accidents Dataset**), accessed via a public GitHub mirror (`avikumart/Road-Traffic-Severity-Classification-Project/main/RTA%20Dataset.csv`).
- **Size:** **12,316 accident records** and **32 columns** covering time, location/area, weather, lighting, road geometry, surface condition, junction type, vehicle details, driver demographics/experience, collision type, pedestrian involvement, and reported cause.
- **Severe Class Imbalance (Real-World Property):**
  - **Slight Injury:** `10,415` records (`84.56%`)
  - **Serious Injury:** `1,743` records (`14.15%`)
  - **Fatal Injury:** `158` records (`1.28%`)
  - Combined **Serious or Fatal baseline rate:** **`15.44%`**.

### How We Train Without Downloading the Dataset onto the Laptop
- In [src/data_pipeline.py](file:///C:/Users/praka/OneDrive/Desktop/Data_Mining/src/data_pipeline.py), `load_dataset_in_memory()` uses `requests.get(DATASET_URL)` to fetch the CSV over HTTPS and wraps the response text in `io.StringIO(...)`, passing it directly into `pandas.read_csv(...)`.
- The dataset lives **only in RAM** during training and mining (`python -m src.train`) and is discarded when training finishes.
- Only lightweight outputs are saved in `artifacts/`:
  - `artifacts/model.joblib` (the trained scikit-learn pipeline)
  - `artifacts/insights.json` (aggregated statistics and mined factor tables)
  - `artifacts/metrics.json` (evaluation scores, confusion matrix, and 6 unseen test probes)
  - `artifacts/schema.json` (UI dropdown options, defaults, and scenario presets)
- Even our automated test suite ([tests/test_app.py](file:///C:/Users/praka/OneDrive/Desktop/Data_Mining/tests/test_app.py)) has `test_no_dataset_files_stored_locally()` to verify that zero `.csv`, `.zip`, `.tsv`, or `.parquet` dataset files exist anywhere in the project folder.

---

## 3. Data Cleaning & Feature Engineering (`src/data_pipeline.py`)

Before mining or training, `clean_accident_dataframe()` applies consistent preprocessing:

1. **Time Feature Engineering:**
   - Parses `Time` (`HH:MM:SS`) into numeric **`Hour`** (`0–23`).
   - Bins `Hour` into human-readable **`Time_of_day`** windows:
     - `Late Night (00-05)`
     - `Morning Rush (06-09)`
     - `Daytime (10-15)`
     - `Evening Rush (16-19)`
     - `Night (20-23)`
   - Creates **`Is_weekend`** (`Yes` for Saturday/Sunday, `No` otherwise).
   - Drops the raw `Time` string column so the model learns hourly patterns instead of memorizing exact minute strings.
2. **Data Leakage Prevention:**
   - Drops `Casualty_severity` because it is a post-outcome casualty rating recorded after the crash rather than a pre-crash/at-scene factor.
3. **Text & Missing-Value Normalization:**
   - Collapses extra whitespace and unifies `na`, `n/a`, `unknown`, `Unknown`, and `NaN` into `"Unknown"`.
   - Standardizes target label `"Fatal injury"` to `"Fatal Injury"`.
   - Fixes known source CSV artifacts (for example `"41?100Q"` -> `"41-100Q"`, `"NormalNormal"` -> `"Normal"`, and `"statioNot a Pedestrianry"` -> `"stationary"`).

---

## 4. Data Mining Algorithms (`src/mining.py`)

To answer *"Which factors are associated with accident severity?"* objectively, `mine_severity_factors()` combines **statistical association mining** with **model-based feature importance**:

1. **Bias-Corrected Cramér's V (`cramers_v_corrected`) + Chi-Square Test (`chi2_contingency`):**
   - Measures the strength of association between each factor (numeric fields like `Hour`, `Number_of_vehicles_involved`, `Number_of_casualties` are cleanly discretized first) and `Accident_severity` on a `0` to `1` scale, correcting for table-size bias.
   - Also computes the Chi-square `p-value` to test statistical significance.
2. **Mutual Information (`mutual_info_classif`):**
   - An information-theoretic metric measuring how much knowing a factor reduces uncertainty about `Accident_severity` (captures non-linear relationships).
3. **Permutation Feature Importance (`permutation_importance`):**
   - Computed on the held-out `20%` test set using **`f1_macro`** scoring: each feature column is randomly shuffled 5 times, and we measure how much the trained model's Macro F1 drops.
4. **Combined Association Score (`0–100`):**
   - Combines normalized signals so statistical correlation and predictive power are balanced:
     $$\text{Association Score} = 100 \times \left(0.40 \cdot \frac{V}{\max V} + 0.25 \cdot \frac{\text{MI}}{\max \text{MI}} + 0.35 \cdot \frac{\text{Imp}}{\max \text{Imp}}\right)$$
5. **Category Risk Lift & High-Risk Condition Combinations:**
   - For every category level (with `count >= 25`), computes **Severe/Fatal %**, **Fatal %**, and **Risk Lift** (`category severe rate / 15.44% baseline`).
   - Searches two-factor pairs (with `min_support >= 40` crashes and `risk_lift >= 1.25x`) to uncover dangerous compounding conditions.

### Key Findings Mined from the 12,316 Records
- **Vehicles Involved** (Score `84.6/100`): Single-vehicle crashes (`1` vehicle) have a **`28.16%`** serious/fatal rate (**`1.82x` baseline**), compared to `12.38%` for `4+` vehicle crashes (often lower-speed multi-car congestion fender-benders).
- **People Injured / Casualties** (Score `80.6/100`): `4+` casualties carry **`21.53%`** serious/fatal risk and **`6.94%`** fatal risk (over 5x the `1.28%` fatal baseline).
- **Hour / Time of Day** (Score `46.1/100`): `Late Night (00-05)` has **`20.15%`** serious/fatal risk (**`1.31x` baseline**, `2.52%` fatal) vs. `14.32%` during `Evening Rush (16-19)`.
- **Lighting Conditions:** `Darkness - no lighting` carries **`28.12%`** serious/fatal risk (**`1.82x` baseline**) vs. `14.88%` in `Daylight`.
- **Top High-Risk Combination:** `Primary Contributing Cause = Driving to the left` + `Vehicles Involved = 1` (`44` crashes) shows **`45.45%`** serious/fatal rate (**`2.94x` baseline**); `Collision with pedestrians` + `Vehicles Involved = 1` (`159` crashes) shows **`40.88%`** (**`2.65x` baseline**).

---

## 5. Machine Learning Algorithms & Model Selection (`src/train.py`)

### Train/Test Split & Preprocessing Pipeline
- **Stratified Split:** `80%` training (**`9,852`** records) and `20%` held-out test (**`2,464`** records), preserving the exact Slight/Serious/Fatal class proportions in both splits.
- **Preprocessing (`ColumnTransformer`):**
  - **Numeric features** (`Hour`, `Number_of_vehicles_involved`, `Number_of_casualties`): missing values filled via `SimpleImputer(strategy="median")` (and `StandardScaler` for Logistic Regression).
  - **Categorical features:** missing values filled with `"Unknown"` and converted via `OneHotEncoder(handle_unknown="ignore", min_frequency=5)`, grouping rare categories (`< 5` occurrences) to prevent overfitting.

### Handling Class Imbalance (`class_weight="balanced"`)
- Because `84.56%` of crashes are Slight Injury, an unweighted classifier achieves ~84.6% accuracy simply by predicting `"Slight Injury"` almost all the time—making it useless for detecting Serious or Fatal crashes.
- Setting **`class_weight="balanced"`** automatically weights minority classes inversely proportional to their frequency ($w_c = \frac{N}{K \cdot N_c}$), forcing the model to pay close attention to **Serious Injury** and **Fatal Injury** patterns.

### Three Candidate Algorithms Benchmarked
1. **Logistic Regression (Balanced)**
   - Linear multi-class classifier estimating log-odds per severity class. Fast baseline, but cannot easily capture complex non-linear interactions (e.g., *darkness + single vehicle + high speed*).
   - *Test scores:* Accuracy `51.42%`, Balanced Accuracy `39.95%`, Macro F1 `0.3161`, ROC-AUC `0.5994`.
2. **Random Forest Classifier (Balanced)**
   - Ensemble of `220` independent decision trees (`min_samples_leaf=3`) trained on bootstrap samples, averaging class probabilities across trees. Strong non-linear baseline.
   - *Test scores:* Accuracy `82.47%`, Balanced Accuracy `43.52%`, Macro F1 `0.4675`, ROC-AUC `0.7169`.
3. **Histogram-Based Gradient Boosting Classifier (`HistGradientBoostingClassifier`, Balanced)** — **SELECTED MODEL**
   - Modern gradient-boosted decision tree algorithm (similar in architecture to LightGBM). Instead of building trees independently like Random Forest, it builds trees **sequentially**, where each new tree corrects the residual gradient errors of previous trees, and bins continuous/encoded features into fast histograms.
   - *Hyperparameters:* `learning_rate=0.08`, `max_iter=250`, `max_leaf_nodes=31`, `l2_regularization=2.0`, `class_weight="balanced"`.
   - *Why it was selected:* Highest **Macro F1 (`0.4676`)**, highest **Balanced Accuracy (`44.67%`)**, and highest **Macro ROC-AUC OvR (`0.7397`)**, with **`41.7%` precision** on the rare `Fatal Injury` class (`1.28%` of data).
   - *Test scores:* Accuracy `78.33%`, Weighted F1 `0.7834`, Macro F1 `0.4676`, Balanced Accuracy `44.67%`, ROC-AUC OvR `0.7397`.

### Evaluation Metrics Explained
- **Accuracy:** Overall percentage of test crashes classified exactly right (`78.33%`).
- **Balanced Accuracy:** Average recall across all 3 severity classes equally (`44.67%`), preventing the majority class from hiding minority performance.
- **Macro F1:** Unweighted average of the F1-score (`2 * Precision * Recall / (Precision + Recall)`) across Slight, Serious, and Fatal classes (`0.4676`). Used as our primary model selection criterion.
- **ROC-AUC (One-vs-Rest):** Measures how well predicted probabilities separate each severity class from the others across all thresholds (`0.7397`).

---

## 6. How Live Prediction & Explanations Work (`src/predictor.py`)

When the user adjusts any setting in the UI, `SeverityPredictor.predict()` performs 4 steps:
1. **Normalization & Derived Sync:** Fills any omitted optional fields with typical dataset defaults and automatically keeps `Time_of_day` (from `Hour`) and `Is_weekend` (from `Day_of_week`) synchronized.
2. **Probability Inference:** Runs `model.predict()` and `model.predict_proba()` to obtain probabilities for `Slight Injury`, `Serious Injury`, and `Fatal Injury`.
3. **Combined Risk & Risk Tier:** Computes `severe_or_fatal_risk_pct = P(Serious) + P(Fatal)` and maps it to a plain-English tier:
   - **Low Risk** (`< 14%` severe/fatal)
   - **Moderate Risk** (`14% – 24.9%`)
   - **Elevated Risk** (`25% – 44.9%` or Fatal `>= 3%`)
   - **High Risk** (`>= 45%` or Fatal `>= 8%`)
4. **Live Local Explanations ("Why the model predicted this"):**
   - Uses **single-feature baseline perturbation** (`_explain_scenario`): for every input condition that differs from the typical dataset baseline, it creates a counterfactual row where just that one factor is reset to its baseline value, evaluates all counterfactuals in one fast batch `predict_proba()` call, and calculates `delta_severe_pct = P_current - P_baseline_feature`.
   - Factors with `+` delta increase severe/fatal risk; factors with `-` delta reduce it.

---

## 7. Complete Guide to the Web Interface (`static/index.html` & `static/app.js`)

The frontend is a single-page application served by **FastAPI** (`app.py`) at `http://127.0.0.1:8000`. Here is every single part you see on screen and what it means:

### A. Top Navigation Bar & Hero Banner
- **Brand Header (`RoadSafe Insights`):** Identifies the application and subtitle.
- **Live Model Status Pill (top right):** Calls `/api/health` on load and displays a green dot with `Model Ready · HistGradientBoosting (Balanced)`.
- **Hero Banner & 4 Summary KPI Cards:**
  1. **Accident Records Mined:** `12,316` (total police records analyzed).
  2. **Baseline Serious/Fatal Rate:** `15.44%` (historical average across all records).
  3. **Model Macro ROC-AUC:** `74.0%` (`0.7397` One-vs-Rest ROC-AUC on unseen test data).
  4. **Dataset Saved on Laptop:** `0 MB` (confirming pure in-memory training).
- **Three Main Workspace Tabs:**
  1. `1. Scenario Risk Checker`
  2. `2. Mined Severity Factors`
  3. `3. Check Model Accuracy`

---

### B. Tab 1 — Scenario Risk Checker (Left: Controls, Right: Live Assessment)

#### 1. Quick Preset Strip ("Try a Real-World Scenario")
Four one-click scenario buttons let you or your teacher test contrasting conditions immediately:
- **Clear Daytime Commute:** 2 PM Wednesday, Daylight, Dry road, 2 automobiles (`Slight Injury` / lower risk).
- **Late-Night Unlit Road:** 2 AM Saturday, `Darkness - no lighting`, Raining, Wet road, Rollover, 1 vehicle, High speed (`Elevated/High Risk`).
- **Evening Rush Pedestrian Impact:** 6 PM Friday, `Darkness - lights lit`, Crossing, `Collision with pedestrians`, Public bus (`> 45 seats`), `No priority to pedestrian`.
- **Rainy Morning Junction:** 8 AM Monday, Raining, Wet road, T-Shape junction, Lorry (`41-100Q`), 3 vehicles, 3 casualties.
- **Reset to Typical Baseline button:** Resets every field to the dataset's median/most-common baseline values.

#### 2. Plain-English Input Groups (Left Column)
Controls are organized into 4 readable cards + 1 optional collapsible section:
- **When & Where:**
  - `Hour of Crash (0-23)`: Interactive slider with a live pill badge showing clock time and window (e.g., `2:00 AM · Late Night`).
  - `Day of Week` and `Area Type` (Residential, Office, Market, Rural, etc.).
- **Road & Weather:**
  - `Lighting Conditions`, `Weather`, `Road Surface Condition`, `Junction Type`.
- **Crash Dynamics:**
  - `Collision Type`, `Primary Contributing Cause`, `Vehicles Involved`, `People Injured / Casualties`.
- **Driver & Vehicle:**
  - `Vehicle Type`, `Driver Age Band`, `Driving Experience`.
- **Additional Road, Vehicle & Casualty Details (Optional Accordion):**
  - Collapsed by default so the UI stays clean and human-friendly; expands to let advanced users change `Road Surface Type`, `Road Alignment`, `Lanes & Median`, `Vehicle Movement`, `Pedestrian Movement`, `Driver Sex`, `Driver Education Level`, `Driver-Vehicle Relation`, `Vehicle Ownership`, `Vehicle Age`, `Vehicle Mechanical Defect`, and casualty details.

#### 3. Sticky Live Model Assessment Panel (Right Column)
Updates automatically whenever any control changes (`POST /api/predict`):
- **Predicted Severity Heading & Risk Tier Badge:** Displays the top predicted class (`Slight Injury`, `Serious Injury`, or `Fatal Injury`) alongside a color-coded badge (`Low Risk`, `Moderate Risk`, `Elevated Risk`, or `High Risk`) and a plain-English risk summary.
- **Combined Serious / Fatal Risk Gauge:** Shows `P(Serious) + P(Fatal)` as a percentage bar with a **vertical black baseline marker** at `15.44%`, plus text telling you the exact multiplier (e.g., *"this scenario is 2.45x baseline"*).
- **Severity Probability Breakdown:** Three horizontal bars showing the exact predicted percentages for **Slight Injury**, **Serious Injury**, and **Fatal Injury**.
- **"Why the model predicted this" (Local Risk Drivers):** Lists the top factors in your current scenario that push severe/fatal risk **up** (red-bordered cards, e.g., `+14.2%`) or **down** (green-bordered cards, e.g., `-5.1%`) compared to typical crashes.
- **Side-by-Side Scenario Comparison (`Pin as Scenario A` / `Compare Current vs Pinned`):**
  - Click **Pin as Scenario A** to lock your current scenario, change one or more factors (for example switching Lighting from *Daylight* to *Darkness - no lighting*), and click **Compare Current vs Pinned** (`POST /api/compare`). A comparison box displays both predictions, the exact net percentage-point risk shift, and a list of what changed.

---

### C. Tab 2 — Mined Severity Factors (Data Mining Insights)

Powered by `GET /api/insights`:
- **Key Findings Mined from Accident Records:** Bullet-point summary of the strongest statistical takeaways discovered across all `12,316` records.
- **Top Factors Associated with Severity (Left Card):** Scrollable ranked list of all factors sorted by their `0–100` Association Score, showing each factor's `Cramér's V`, `Mutual Info`, and `Model Importance`. Clicking any factor updates the table on the right.
- **Factor Risk Breakdown Table (Right Card):** For the clicked factor, shows every category value, crash count & share %, `Serious/Fatal %`, `Fatal %`, and color-coded **Risk Lift** pill (`red` for `>= 1.3x`, `amber` for `>= 1.0x`, `green` for `< 1.0x`).
- **High-Risk Condition Combinations (Bottom Grid):** Cards showing pairs of conditions (with `>= 40` recorded crashes) that compound severity risk—such as `Driving to the left + 1 vehicle` (`2.94x` baseline) or `Darkness - no lighting + Normal weather` (`2.37x` baseline).

---

### D. Tab 3 — Check Model Accuracy (Model Evaluation & Live Verification)

Powered by `GET /api/metrics` and `GET /api/sample-checks`:
- **Model Comparison Table:** Side-by-side comparison of Logistic Regression, Random Forest, and HistGradientBoosting across Accuracy, Balanced Accuracy, Macro F1, Weighted F1, and ROC-AUC (OvR), highlighting the selected model.
- **Per-Class Performance Table:** Shows Precision, Recall, F1-Score, and Test Support (`2,084` Slight, `349` Serious, `31` Fatal) for `HistGradientBoosting (Balanced)`.
- **Confusion Matrix:** `3 x 3` table showing Actual vs. Predicted counts so you can inspect true positives and misclassifications transparently.
- **Live Model Check on Unseen Test Cases:** Clicking **Run Live Check** runs the live connected model on 6 real held-out test records (`2` per class). Each card shows the actual recorded outcome, the model's live prediction, and an **Inspect in Scenario Studio** button that loads that case straight into Tab 1 so you can examine its probability breakdown and risk drivers.

---

## 8. File & API Architecture Summary

### Project Files
- [app.py](file:///C:/Users/praka/OneDrive/Desktop/Data_Mining/app.py) — FastAPI server & API routes (`/`, `/api/health`, `/api/schema`, `/api/insights`, `/api/metrics`, `/api/predict`, `/api/compare`, `/api/sample-checks`).
- [src/data_pipeline.py](file:///C:/Users/praka/OneDrive/Desktop/Data_Mining/src/data_pipeline.py) — In-memory HTTPS dataset streaming, cleaning, feature engineering, and UI metadata.
- [src/mining.py](file:///C:/Users/praka/OneDrive/Desktop/Data_Mining/src/mining.py) — Cramér's V, Chi-square, Mutual Information, Risk Lift, and 2-factor combination mining.
- [src/train.py](file:///C:/Users/praka/OneDrive/Desktop/Data_Mining/src/train.py) — Stratified split, preprocessing, 3-model benchmarking, permutation importance, artifact export.
- [src/predictor.py](file:///C:/Users/praka/OneDrive/Desktop/Data_Mining/src/predictor.py) — Model loading, probability inference, risk tiering, counterfactual local explanations, and scenario comparison.
- [static/index.html](file:///C:/Users/praka/OneDrive/Desktop/Data_Mining/static/index.html), [static/styles.css](file:///C:/Users/praka/OneDrive/Desktop/Data_Mining/static/styles.css), [static/app.js](file:///C:/Users/praka/OneDrive/Desktop/Data_Mining/static/app.js) — Responsive, human-friendly single-page UI.
- [tests/test_app.py](file:///C:/Users/praka/OneDrive/Desktop/Data_Mining/tests/test_app.py) — Automated tests verifying zero local CSV storage, data cleaning, inference, and API endpoints.
- [run_app.bat](file:///C:/Users/praka/OneDrive/Desktop/Data_Mining/run_app.bat) — One-click Windows launcher.

---

## 9. Quick Q&A for Explaining to Your Teacher

1. **Q: How did you train the model without downloading the dataset to your laptop?**
   - **A:** During training (`src/data_pipeline.py`), Python fetches the raw CSV over HTTPS using `requests.get()` and reads it directly from RAM via `io.StringIO` into a Pandas DataFrame. Nothing is ever written to disk, and only the trained model (`model.joblib`) and aggregated JSON summaries are saved in `artifacts/`.
2. **Q: Why didn't you just pick the model with the highest raw Accuracy (`Random Forest` 82.47% vs `HistGradientBoosting` 78.33%)?**
   - **A:** Because `84.56%` of the dataset is `Slight Injury`. Raw accuracy is dominated by the majority class. We selected `HistGradientBoosting (Balanced)` based on **Macro F1 (`0.4676`)**, **Balanced Accuracy (`44.67%`)**, and **ROC-AUC (`0.7397`)**, because it detects rare `Serious` and `Fatal` injuries better without collapsing into predicting only `Slight Injury`.
3. **Q: How do you prove which factors actually drive accident severity?**
   - **A:** We combine three independent measures in `src/mining.py`: **bias-corrected Cramér's V** (categorical association), **Mutual Information** (information gain), and **Permutation Importance** (impact on the trained model's Macro F1), plus **Risk Lift** per category and 2-factor combinations.
4. **Q: How does the interface explain individual predictions to a non-technical user?**
   - **A:** Beyond showing class probabilities and a risk tier, `SeverityPredictor` runs **single-feature baseline perturbation**—changing each user-selected condition back to the typical crash baseline one at a time—to display exactly which factors increased or reduced severe/fatal risk and by how many percentage points.
5. **Q: Why did you drop `Casualty_severity` and raw `Time`?**
   - **A:** `Casualty_severity` is recorded after an accident outcome is already known (leakage/circular input for a human user), while raw `HH:MM:SS` `Time` has over 1,000 unique strings; replacing it with `Hour` and `Time_of_day` gives cleaner generalization and interpretable time-of-day patterns.
