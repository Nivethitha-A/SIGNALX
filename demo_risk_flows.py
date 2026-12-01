
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "SIGNALX_Artifacts"

features = joblib.load(MODEL_DIR / "feature_columns.pkl")

# Start with your existing synthetic flow generator
rng = np.random.default_rng(42)
data = {}

for feature in features:
    name = feature.lower()

    if "port" in name:
        data[feature] = rng.integers(1, 65536, 4)
    elif "flag" in name:
        data[feature] = rng.integers(0, 2, 4)
    elif "protocol" in name:
        data[feature] = rng.choice([0, 6, 17], 4)
    elif any(x in name for x in ["length", "bytes", "packet"]):
        data[feature] = rng.integers(1, 1500, 4)
    elif "rate" in name or "ratio" in name:
        data[feature] = rng.uniform(1, 100, 4)
    else:
        data[feature] = rng.uniform(1, 100, 4)

df = pd.DataFrame(data)

# Controlled IP scenarios
df["Source IP"] = [
    "10.0.0.20",
    "203.0.113.10",
    "198.51.100.25",
    "192.0.2.50"
]

df["Destination IP"] = [
    "10.0.0.1",
    "10.0.0.3",
    "10.0.0.5",
    "10.0.0.11"
]

output = BASE_DIR / "demo_risk_flows.csv"
df.to_csv(output, index=False)

print("Created:", output)
print(df[["Source IP", "Destination IP"]])
