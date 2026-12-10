# Traffic Accident Analysis & Severity Risk Studio

Data mining and machine learning project that identifies factors associated with road traffic accident severity and connects the trained model to a human-friendly interactive web interface.

## Key Design Highlights

- **No Dataset Downloaded to Laptop:** `src/data_pipeline.py` streams the public Road Traffic Accidents (RTA) police dataset (`12,316` records, `32` columns) directly over HTTPS into RAM (`io.StringIO`) and never writes any `.csv` or dataset archive to disk.
- **Data Mining (`src/mining.py`):** Quantifies factor associations with `Accident_severity` using bias-corrected Cramér's V, Mutual Information, and Model Permutation Importance, computes per-category Severe/Fatal risk lift vs. the 15.44% baseline, and mines high-risk two-factor combinations.
- **Imbalance-Aware Modeling (`src/train.py`):** Benchmarks `LogisticRegression (Balanced)`, `RandomForestClassifier (Balanced)`, and `HistGradientBoostingClassifier (Balanced)`, selecting the best model by Macro F1 and saving only the model bundle + lightweight JSON summaries to `artifacts/`.
- **Human-Friendly Interface (`app.py` + `static/`):**
  1. **Scenario Risk Checker:** Realistic presets, plain-English controls, live severity probability breakdown, local risk-driver explanations, and side-by-side scenario comparison.
  2. **Mined Severity Factors:** Key findings, factor rankings, interactive category risk breakdowns, and high-risk condition combinations.
  3. **Check Model Accuracy:** Model comparison table, confusion matrix, per-class metrics, and live predictions on unseen validation cases.

## Running the Project

### 1. Launch the Web Interface
```powershell
python app.py
```
*(If multiple Python versions are installed, use the Python environment where packages are installed, e.g. `C:\Users\praka\AppData\Local\Programs\Python\Python314\python.exe app.py`.)*

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

### 2. Re-Train & Re-Mine in Memory (Optional)
The trained model and mined summaries are already saved in `artifacts/`. To re-stream the dataset in memory and re-train:
```powershell
python -m src.train
```

### 3. Run Automated Tests
```powershell
pytest -v
```
