# SIGNALX — Streamlit Demo

A local Streamlit dashboard that loads the trained SIGNALX Random Forest and Isolation Forest models, analyzes uploaded network-flow CSV files, and exports a detection report.

## Project contents

- `app.py` — Streamlit dashboard and prediction pipeline
- `requirements.txt` — pinned Python dependencies (including scikit-learn 1.6.1 for model compatibility)
- `SIGNALX_Artifacts/` — trained models, preprocessing objects, feature list, label encoder, and training metrics

## Run on Windows

1. Extract `SIGNALX_Streamlit_Project.zip`.
2. Open Command Prompt in the extracted project folder.
3. Create and activate a virtual environment:

   ```bat
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   ```

4. Install dependencies:

   ```bat
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

5. Start the dashboard:

   ```bat
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal (usually `http://localhost:8501`).

Python 3.10 or 3.11 is recommended. Use the pinned scikit-learn version because the model files were serialized with scikit-learn 1.6.1. If your environment has a different version, create a fresh virtual environment rather than reusing it.

## Input CSV requirements

The uploaded CSV must contain all 70 numeric feature columns saved in `SIGNALX_Artifacts/feature_columns.pkl`. The app selects them in the exact training order. Extra columns, including an optional `Label`, are ignored. Missing required columns cause a clear validation error.

For best results, use the same CIC-IDS2017 flow-feature extraction schema used to train the models. The app cannot convert arbitrary firewall or packet logs into CIC flow features automatically.

## What the dashboard does

- Random Forest multiclass traffic prediction
- Per-row prediction confidence
- Isolation Forest anomaly screening and anomaly score
- Class and anomaly charts
- Full CSV report download

## Important limitations

This is an offline CSV demo, not live network monitoring. A predicted attack class or anomaly is a triage signal, not confirmation of compromise. External threat-feed ingestion, IOC correlation, graph relationships, asset exposure analysis, and automated remediation are not implemented in this build.
