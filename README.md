# Single-Share Deep Analyzer & Predictor

Interactive Streamlit application that continuously monitors a single target share (NSE/BSE or global), analyzes live news and corporate events, computes technical & fundamental indicators, and runs a walk-forward ensemble ML model (`HistGradientBoosting`, `RandomForest`, `Ridge`/`LogisticRegression`) with confidence intervals.

## One-Click Launch (Windows)

Double-click **`Launch Dashboard.bat`** in this folder. It will start the local Streamlit server (if not already running) and open `http://localhost:8501` in your default browser.

> Tip: Right-click `Launch Dashboard.bat` → **Send to → Desktop (create shortcut)** for a one-click Desktop icon.

## Run Manually

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
