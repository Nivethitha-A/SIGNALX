
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "SIGNALX_Artifacts"

# Load exact training feature names
features = joblib.load(MODEL_DIR / "feature_columns.pkl")

rng = np.random.default_rng(42)

# Generate synthetic numeric network-flow records
data = {}

for feature in features:
    name = feature.lower()

    if "port" in name:
        data[feature] = rng.integers(1, 65536, 10)

    elif "flag" in name:
        data[feature] = rng.integers(0, 2, 10)

    elif "protocol" in name:
        data[feature] = rng.choice([0, 6, 17], 10)

    elif "length" in name or "bytes" in name or "packet" in name:
        data[feature] = rng.integers(0, 1500, 10)

    elif "rate" in name or "ratio" in name:
        data[feature] = rng.uniform(0, 100, 10)

    else:
        data[feature] = rng.uniform(0, 100, 10)

df = pd.DataFrame(data)

output = BASE_DIR / "test_network_flows.csv"
df["Source IP"] = [
    "203.0.113.10",
    "10.0.0.2",
    "198.51.100.25",
    "10.0.0.4",
    "192.0.2.50",
    "10.0.0.6",
    "10.0.0.7",
    "10.0.0.8",
    "10.0.0.9",
    "10.0.0.10"
]

df["Destination IP"] = [
    "10.0.0.1",
    "10.0.0.3",
    "10.0.0.5",
    "10.0.0.11",
    "10.0.0.12",
    "10.0.0.13",
    "10.0.0.14",
    "10.0.0.15",
    "10.0.0.16",
    "10.0.0.17"
]
df.to_csv(output, index=False)

print("Test CSV created successfully!")
print("Rows:", len(df))
print("Features:", len(features))
print("File:", output)
