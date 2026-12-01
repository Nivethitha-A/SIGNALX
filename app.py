import networkx as nx
import plotly.graph_objects as go
from pathlib import Path
import json
import warnings
import ipaddress

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

warnings.filterwarnings("ignore", category=UserWarning)

# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "SIGNALX_Artifacts"

st.set_page_config(
    page_title="SIGNALX | Threat Intelligence",
    page_icon="🛡️",
    layout="wide"
)

# =====================================================
# MODEL LOADING
# =====================================================

@st.cache_resource
def load_artifacts():

    required = [
        "random_forest.pkl",
        "isolation_forest.pkl",
        "imputer.pkl",
        "scaler.pkl",
        "label_encoder.pkl",
        "feature_columns.pkl"
    ]

    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Artifact folder not found: {MODEL_DIR}"
        )

    missing = [
        name for name in required
        if not (MODEL_DIR / name).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing model files: " + ", ".join(missing)
        )

    objects = {}

    for name in required:
        try:
            objects[name] = joblib.load(MODEL_DIR / name)

        except Exception as exc:
            raise RuntimeError(
                f"Failed to load {name}: {exc}"
            ) from exc

    metrics_path = MODEL_DIR / "metrics.json"

    if metrics_path.exists():
        objects["metrics"] = json.loads(
            metrics_path.read_text(encoding="utf-8")
        )
    else:
        objects["metrics"] = {}

    return objects


# =====================================================
# IOC CORRELATION FUNCTIONS
# =====================================================

def normalize_ip(value):

    try:
        return str(
            ipaddress.ip_address(str(value).strip())
        )
    except Exception:
        return None


def find_ip_columns(df):

    normalized = {
        str(col).strip().lower()
        .replace(" ", "")
        .replace("_", "")
        .replace("-", ""): col
        for col in df.columns
    }

    source_candidates = [
        "sourceip",
        "srcip",
        "sourceaddress",
        "srcaddress"
    ]

    destination_candidates = [
        "destinationip",
        "destip",
        "dstip",
        "destinationaddress",
        "dstaddress"
    ]

    src_col = next(
        (normalized[x] for x in source_candidates
         if x in normalized),
        None
    )

    dst_col = next(
        (normalized[x] for x in destination_candidates
         if x in normalized),
        None
    )

    return src_col, dst_col


def load_ioc_database(file):

    iocs = pd.read_csv(file)

    iocs.columns = [
        str(col).strip().lower()
        for col in iocs.columns
    ]

    required = {"indicator", "type"}

    if not required.issubset(iocs.columns):
        raise ValueError(
            "IOC CSV must contain 'indicator' and 'type' columns."
        )

    for col in ["threat", "confidence", "source"]:
        if col not in iocs.columns:
            iocs[col] = "Unknown"

    iocs["indicator"] = (
        iocs["indicator"].astype(str).str.strip()
    )

    iocs["type"] = (
        iocs["type"].astype(str).str.lower().str.strip()
    )

    return iocs


def correlate_iocs(flows, iocs):

    results = flows.copy()

    src_col, dst_col = find_ip_columns(results)

    if src_col is None and dst_col is None:
        raise ValueError(
            "No Source IP or Destination IP column found. "
            f"Available columns: {list(results.columns)}"
        )

    # Build IP indicator lookup
    ioc_lookup = {}

    for _, row in iocs.iterrows():

        ioc_type = str(row["type"]).lower().strip()

        if ioc_type not in ["ip", "ipv4", "ipv6"]:
            continue

        indicator = normalize_ip(row["indicator"])

        if indicator:
            ioc_lookup[indicator] = row

    matched_status = []
    matched_indicators = []
    matched_threats = []
    matched_sources = []

    for _, flow in results.iterrows():

        flow_matches = []

        for col in [src_col, dst_col]:

            if col is None:
                continue

            ip_value = normalize_ip(flow[col])

            if ip_value and ip_value in ioc_lookup:
                flow_matches.append(
                    ioc_lookup[ip_value]
                )

        matched_status.append(
            "Match Found" if flow_matches else "No Match"
        )

        matched_indicators.append(
            "; ".join(
                str(x["indicator"]) for x in flow_matches
            )
        )

        matched_threats.append(
            "; ".join(
                str(x["threat"]) for x in flow_matches
            )
        )

        matched_sources.append(
            "; ".join(
                str(x["source"]) for x in flow_matches
            )
        )

    results["IOC_Match"] = matched_status
    results["Matched_IOCs"] = matched_indicators
    results["IOC_Threat"] = matched_threats
    results["IOC_Source"] = matched_sources

    return results


# =====================================================
# APPLICATION HEADER
# =====================================================

st.title("🛡️ SIGNALX")

st.caption(
    "From Cyber Threat Noise to Actionable Intelligence"
)

st.markdown(
    "Upload a CIC-IDS2017-compatible network-flow CSV "
    "to classify known traffic patterns and flag anomalies."
)

# =====================================================
# LOAD MODELS
# =====================================================

try:

    artifacts = load_artifacts()

except Exception as exc:

    st.error(f"Could not load SIGNALX models: {exc}")

    st.info(
        "Ensure all original model artifacts are inside "
        "SIGNALX_Artifacts beside app.py."
    )

    st.stop()


rf = artifacts["random_forest.pkl"]
iso = artifacts["isolation_forest.pkl"]
imputer = artifacts["imputer.pkl"]
scaler = artifacts["scaler.pkl"]
encoder = artifacts["label_encoder.pkl"]

feature_cols = list(
    artifacts["feature_columns.pkl"]
)

metrics = artifacts["metrics"]

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🛡️ SIGNALX")

    st.subheader("Model Performance")

    st.metric(
        "Random Forest Accuracy",
        f"{metrics.get('accuracy', 0):.2%}"
        if metrics else "N/A"
    )

    st.metric(
        "Weighted F1 Score",
        f"{metrics.get('f1_weighted', 0):.2%}"
        if metrics else "N/A"
    )

    st.metric(
        "False Positive Rate",
        f"{metrics.get('false_positive_rate', 0):.2%}"
        if metrics else "N/A"
    )

    st.divider()

    st.caption(
        "Metrics are from the saved training evaluation. "
        "Results on new network data may differ."
    )

# =====================================================
# NETWORK FLOW UPLOAD
# =====================================================

st.header("📂 Network Flow Detection")

uploaded = st.file_uploader(
    "Upload Network Flow CSV",
    type=["csv"],
    help="CSV must contain all required CIC-IDS2017 training features."
)

if uploaded is None:

    st.info(
        "Upload a network-flow CSV to start threat detection."
    )

    st.markdown("""
    ### How to use SIGNALX

    1. Prepare a CIC-IDS2017-compatible network-flow CSV.
    2. Upload the CSV.
    3. Run detection and inspect predicted classes.
    4. Review anomalous flows.
    5. Upload IOC indicators for threat correlation.
    6. Download the detection report.
    """)

    st.warning(
        "This version performs offline CSV analysis. "
        "It does not monitor live network traffic."
    )

    st.stop()

# =====================================================
# READ CSV
# =====================================================

try:

    raw = pd.read_csv(
        uploaded,
        low_memory=False
    )

except Exception as exc:

    st.error(f"Could not read CSV: {exc}")
    st.stop()


raw.columns = [
    str(col).replace("\ufeff", "").strip()
    for col in raw.columns
]

raw = raw.loc[
    :, ~raw.columns.duplicated()
].copy()

# =====================================================
# INSPECT CSV
# =====================================================

with st.expander("🔍 Inspect Uploaded CSV"):

    st.write("Available columns:")

    st.write(list(raw.columns))

    st.dataframe(
        raw.head(5),
        use_container_width=True
    )

    src_col, dst_col = find_ip_columns(raw)

    st.write("Detected Source IP column:", src_col)
    st.write("Detected Destination IP column:", dst_col)

# =====================================================
# VALIDATE MODEL FEATURES
# =====================================================

missing_cols = [
    col for col in feature_cols
    if col not in raw.columns
]

if missing_cols:

    st.error(
        f"Uploaded CSV is missing {len(missing_cols)} "
        "required model features."
    )

    with st.expander("Show missing feature names"):

        st.write(missing_cols)

    st.stop()


if len(raw) == 0:

    st.warning("CSV contains no data rows.")
    st.stop()

# =====================================================
# PREPROCESSING
# =====================================================

X_df = raw[feature_cols].copy()

for col in feature_cols:

    X_df[col] = pd.to_numeric(
        X_df[col],
        errors="coerce"
    )

X_df = X_df.replace(
    [np.inf, -np.inf],
    np.nan
)

# =====================================================
# MACHINE LEARNING DETECTION
# =====================================================

try:

    with st.spinner("Analyzing network flows..."):

        X = imputer.transform(X_df)

        # Random Forest classification
        pred_ids = rf.predict(X)

        pred_labels = encoder.inverse_transform(
            np.asarray(pred_ids, dtype=int)
        )

        # Prediction confidence
        if hasattr(rf, "predict_proba"):

            probabilities = rf.predict_proba(X)

            confidence = probabilities.max(axis=1)

        else:

            confidence = np.full(
                len(X),
                np.nan
            )

        # Isolation Forest
        X_scaled = scaler.transform(X)

        anomaly_raw = iso.predict(X_scaled)

        anomaly_scores = iso.decision_function(
            X_scaled
        )

except Exception as exc:

    st.error(f"Detection failed: {exc}")

    st.info(
        "Check that the uploaded features and preprocessing "
        "artifacts match the original training pipeline."
    )

    st.stop()

# =====================================================
# RESULTS
# =====================================================

results = raw.copy()

results["SIGNALX_Prediction"] = pred_labels

results["Prediction_Confidence"] = np.round(
    confidence,
    4
)

results["Anomaly_Status"] = np.where(
    anomaly_raw == -1,
    "Anomalous - Review",
    "Normal pattern"
)

results["Anomaly_Score"] = np.round(
    anomaly_scores,
    6
)

n_rows = len(results)

n_anom = int(
    np.sum(anomaly_raw == -1)
)

n_attack = int(
    pd.Series(pred_labels)
    .astype(str)
    .str.upper()
    .ne("BENIGN")
    .sum()
)

# =====================================================
# DASHBOARD METRICS
# =====================================================

st.divider()

st.header("📊 Detection Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Flows Analyzed",
    f"{n_rows:,}"
)

c2.metric(
    "Attack-Class Predictions",
    f"{n_attack:,}"
)

c3.metric(
    "Anomalies Flagged",
    f"{n_anom:,}"
)

c4.metric(
    "Anomaly Rate",
    f"{n_anom / n_rows:.1%}"
)

# =====================================================
# VISUALIZATIONS
# =====================================================

st.divider()

left, right = st.columns(2)

with left:

    st.subheader("Predicted Traffic Classes")

    class_counts = (
        results["SIGNALX_Prediction"]
        .value_counts()
        .rename_axis("Class")
        .reset_index(name="Flows")
    )

    fig = px.bar(
        class_counts,
        x="Class",
        y="Flows",
        color="Class",
        title="Random Forest Classification"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


with right:

    st.subheader("Anomaly Screening")

    anomaly_counts = (
        results["Anomaly_Status"]
        .value_counts()
        .rename_axis("Status")
        .reset_index(name="Flows")
    )

    fig = px.pie(
        anomaly_counts,
        names="Status",
        values="Flows",
        hole=0.45,
        title="Isolation Forest Screening"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# =====================================================
# DETECTION RESULTS
# =====================================================

st.divider()

st.subheader("🔎 Detection Results")

show_cols = [
    "SIGNALX_Prediction",
    "Prediction_Confidence",
    "Anomaly_Status",
    "Anomaly_Score"
]

for col in ["Source IP", "Destination IP"]:
    if col in results.columns:
        show_cols.insert(0, col)

st.dataframe(
    results[show_cols].head(1000),
    use_container_width=True,
    height=360
)

if n_rows > 1000:

    st.caption(
        "Showing first 1,000 records. "
        "The downloadable report contains all records."
    )

# =====================================================
# IOC THREAT CORRELATION
# =====================================================

st.divider()

st.header("🌐 IOC Threat Correlation")

st.markdown(
    "Compare source and destination IP addresses "
    "against an uploaded threat indicator database."
)

ioc_file = st.file_uploader(
    "Upload IOC Database CSV",
    type=["csv"],
    key="ioc_uploader"
)

if ioc_file is not None:

    try:

        ioc_database = load_ioc_database(ioc_file)

        results = correlate_iocs(
            results,
            ioc_database
        )

        matched_count = int(
            (results["IOC_Match"] == "Match Found").sum()
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "IOC Indicators Loaded",
            len(ioc_database)
        )

        col2.metric(
            "IOC Matches Found",
            matched_count
        )

        col3.metric(
            "Unmatched Flows",
            n_rows - matched_count
        )

        st.subheader("IOC Correlation Results")

        matched_results = results[
            results["IOC_Match"] == "Match Found"
        ]

        if not matched_results.empty:

            st.success(
                f"{matched_count} network flows matched "
                "uploaded IOC indicators."
            )

            st.dataframe(
                matched_results[
                    [
                        "SIGNALX_Prediction",
                        "IOC_Match",
                        "Matched_IOCs",
                        "IOC_Threat",
                        "IOC_Source"
                    ]
                ],
                use_container_width=True
            )

        else:

            st.info(
                "No uploaded IOC indicators matched the network flows."
            )

    except Exception as exc:

        st.error(f"IOC correlation failed: {exc}")

else:

    st.info(
        "Upload an IOC database to perform threat correlation."
    )


# =====================================================
# ASSET EXPOSURE MAPPING
# =====================================================

st.divider()
st.header("🏢 Asset Exposure Mapping")

st.write(
    "Identify organizational assets involved in "
    "the analyzed network flows."
)

asset_file = st.file_uploader(
    "Upload Asset Inventory CSV",
    type=["csv"],
    key="asset_uploader"
)

if asset_file is not None:

    try:
        assets = pd.read_csv(asset_file)

        assets.columns = [
            str(c).strip().lower() for c in assets.columns
        ]

        required = {
            "ip", "asset_name", "owner", "criticality"
        }

        if not required.issubset(assets.columns):
            raise ValueError(
                "Asset CSV must contain: "
                "ip, asset_name, owner, criticality"
            )

        assets["ip"] = assets["ip"].astype(str).str.strip()

        asset_lookup = {
            normalize_ip(row["ip"]): row
            for _, row in assets.iterrows()
            if normalize_ip(row["ip"])
        }

        src_col, dst_col = find_ip_columns(results)

        if src_col is None and dst_col is None:
            raise ValueError(
                "Flow CSV does not contain IP address columns."
            )

        exposure = []

        for _, flow in results.iterrows():

            matched_assets = []

            for col in [src_col, dst_col]:

                if col is None:
                    continue

                ip = normalize_ip(flow[col])

                if ip and ip in asset_lookup:
                    asset = asset_lookup[ip]

                    matched_assets.append(
                        f"{asset['asset_name']} ({ip})"
                    )

            exposure.append("; ".join(matched_assets))

        results["Asset_Exposure"] = exposure

        results["Asset_Mapped"] = np.where(
            results["Asset_Exposure"] != "",
            "Mapped",
            "Unmapped"
        )

        mapped_count = int(
            (results["Asset_Mapped"] == "Mapped").sum()
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Assets in Inventory",
            len(asset_lookup)
        )

        col2.metric(
            "Flows Involving Known Assets",
            mapped_count
        )

        st.subheader("Asset Exposure Results")

        exposed = results[
            results["Asset_Mapped"] == "Mapped"
        ]

        st.dataframe(
            exposed[
                [
                    "Asset_Exposure",
                    "SIGNALX_Prediction",
                    "Anomaly_Status",
                    "IOC_Match"
                ]
            ] if "IOC_Match" in exposed.columns
            else exposed[
                [
                    "Asset_Exposure",
                    "SIGNALX_Prediction",
                    "Anomaly_Status"
                ]
            ],
            use_container_width=True
        )

    except Exception as exc:
        st.error(f"Asset mapping failed: {exc}")

else:
    st.info("Upload an asset inventory CSV to map affected assets.")


# ============================================================
# RISK PRIORITIZATION ENGINE
# ============================================================

st.markdown("---")
st.header("🎯 Risk Prioritization Engine")

def calculate_risk(row):
    score = 0
    reasons = []

    # 1. ML attack prediction
    prediction = str(row.get("SIGNALX_Prediction", "Benign")).lower()

    if "benign" not in prediction and prediction not in ["normal", "0"]:
        score += 35
        reasons.append("Attack predicted")

    # 2. Anomaly detection
    anomaly = str(row.get("Anomaly_Status", "")).lower()

    if anomaly in ["anomaly", "suspicious", "1", "true"]:
        score += 25
        reasons.append("Anomalous traffic")

    # 3. IOC correlation
    ioc_match = str(row.get("IOC_Match", "")).lower()

    if ioc_match in ["yes", "true", "matched", "1"]:
        score += 25
        reasons.append("IOC match")

    # 4. Asset criticality
    criticality = str(row.get("Asset_Exposure", "")).lower()

    criticality_scores = {
        "critical": 15,
        "high": 11,
        "medium": 7,
        "low": 3
    }

    asset_score = 0
    for level, value in criticality_scores.items():
        if level in criticality:
            asset_score = value
            reasons.append(f"{level.title()} criticality")
            break

    score += asset_score
    score = min(score, 100)

    if score >= 75:
        priority = "CRITICAL"
    elif score >= 50:
        priority = "HIGH"
    elif score >= 25:
        priority = "MEDIUM"
    else:
        priority = "LOW"

    return pd.Series([score, priority, ", ".join(reasons) if reasons else "No major risk signals"])


# Calculate risk for every flow
risk_results = results.apply(calculate_risk, axis=1)

results["Risk_Score"] = risk_results[0]
results["Risk_Priority"] = risk_results[1]
results["Risk_Reasons"] = risk_results[2]

# Risk dashboard
st.subheader("Risk Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Critical", int((results["Risk_Priority"] == "CRITICAL").sum()))
c2.metric("High", int((results["Risk_Priority"] == "HIGH").sum()))
c3.metric("Medium", int((results["Risk_Priority"] == "MEDIUM").sum()))
c4.metric("Low", int((results["Risk_Priority"] == "LOW").sum()))

# Prioritized incidents
st.subheader("Prioritized Security Events")

priority_order = {
    "CRITICAL": 0,
    "HIGH": 1,
    "MEDIUM": 2,
    "LOW": 3
}

risk_view = results.copy()
risk_view["_order"] = risk_view["Risk_Priority"].map(priority_order)

risk_view = risk_view.sort_values(
    by=["_order", "Risk_Score"],
    ascending=[True, False]
).drop(columns=["_order"])

display_columns = [
    col for col in [
        "Source IP",
        "Destination IP",
        "SIGNALX_Prediction",
        "Anomaly_Status",
        "IOC_Match",
        "Asset_Exposure",
        "Risk_Score",
        "Risk_Priority",
        "Risk_Reasons"
    ]
    if col in risk_view.columns
]

st.dataframe(
    risk_view[display_columns],
    use_container_width=True
)

# Risk score distribution
st.subheader("Risk Score Distribution")

st.bar_chart(
    results["Risk_Priority"].value_counts()
)

st.caption(
    "Risk scores are heuristic prioritization indicators, "
    "not calibrated probabilities or proof of compromise."
)

st.subheader("Risk Engine Debug")

debug_cols = [
    "SIGNALX_Prediction",
    "Anomaly_Status",
    "IOC_Match",
    "Asset_Exposure",
    "Risk_Score",
    "Risk_Priority"
]

st.dataframe(
    results[[c for c in debug_cols if c in results.columns]],
    use_container_width=True
)
# ============================================================
# THREAT RELATIONSHIP GRAPH
# ============================================================

st.markdown("---")
st.header("🕸️ Threat Relationship Graph")

st.write(
    "Visualize communication between network endpoints "
    "and identify connections associated with suspicious flows."
)

source_col, destination_col = find_ip_columns(results)

if source_col and destination_col:

    graph_data = results.copy()

    # Limit graph size for better performance
    graph_data = graph_data.head(100)

    G = nx.DiGraph()

    for _, row in graph_data.iterrows():

        source = str(row[source_col]).strip()
        destination = str(row[destination_col]).strip()

        if not source or not destination:
            continue

        risk_priority = str(row.get("Risk_Priority", "LOW"))
        risk_score = row.get("Risk_Score", 0)
        prediction = str(row.get("SIGNALX_Prediction", "Unknown"))

        G.add_node(source, node_type="Source")
        G.add_node(destination, node_type="Destination")

        G.add_edge(
            source,
            destination,
            risk=risk_score,
            priority=risk_priority,
            prediction=prediction
        )

    if G.number_of_nodes() > 0:

        positions = nx.spring_layout(
            G,
            seed=42,
            k=0.8
        )

        # Draw connections
        edge_x = []
        edge_y = []
        edge_colors = []

        priority_colors = {
            "CRITICAL": "red",
            "HIGH": "orange",
            "MEDIUM": "gold",
            "LOW": "gray"
        }

        for source, destination, data in G.edges(data=True):

            x0, y0 = positions[source]
            x1, y1 = positions[destination]

            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

            edge_colors.append(
                priority_colors.get(data["priority"], "gray")
            )

        edge_trace = go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1, color="rgba(150,150,150,0.5)"),
            hoverinfo="none"
        )

        # Draw IP nodes
        node_x = []
        node_y = []
        node_text = []
        node_colors = []

        for node in G.nodes():

            x, y = positions[node]

            node_x.append(x)
            node_y.append(y)

            node_text.append(
                f"IP: {node}<br>Connections: {G.degree(node)}"
            )

            # Highlight IPs involved in high-risk flows
            connected_priorities = [
                data.get("priority", "LOW")
                for _, _, data in G.edges(node, data=True)
            ]

            if "CRITICAL" in connected_priorities:
                node_colors.append("red")
            elif "HIGH" in connected_priorities:
                node_colors.append("orange")
            else:
                node_colors.append("deepskyblue")

        node_trace = go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=list(G.nodes()),
            textposition="top center",
            hovertext=node_text,
            hoverinfo="text",
            marker=dict(
                size=18,
                color=node_colors,
                line=dict(width=1, color="white")
            )
        )

        fig = go.Figure(
            data=[edge_trace, node_trace]
        )

        fig.update_layout(
            title="Network Communication Relationship Map",
            showlegend=False,
            hovermode="closest",
            height=650,
            template="plotly_dark",
            margin=dict(l=10, r=10, t=50, b=10),
            xaxis=dict(showgrid=False, zeroline=False, visible=False),
            yaxis=dict(showgrid=False, zeroline=False, visible=False)
        )

        st.plotly_chart(fig, use_container_width=True)

        st.metric("Unique IP Nodes", G.number_of_nodes())
        st.metric("Communication Links", G.number_of_edges())

        st.caption(
            "Red nodes indicate connections to critical-risk flows; "
            "orange indicates high-risk flows. This graph is based "
            "only on the uploaded CSV."
        )

    else:
        st.warning("No valid IP relationships found in the uploaded data.")

else:
    st.warning(
        "Source IP and Destination IP columns are required "
        "to generate the relationship graph."
    )

# =====================================================
# DOWNLOAD REPORT
# =====================================================

st.divider()

st.header("📥 Incident Report")

csv_bytes = results.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="⬇️ Download Full SIGNALX Report",
    data=csv_bytes,
    file_name="SIGNALX_detection_report.csv",
    mime="text/csv"
)

# =====================================================
# LIMITATIONS
# =====================================================

with st.expander("Interpretation and Limitations"):

    st.markdown("""
    - Random Forest classifies traffic using patterns learned during training.
    - Isolation Forest identifies flows that differ from the benign training distribution.
    - IOC correlation compares uploaded IP indicators with flow IP addresses.
    - An IOC match is a review signal, not proof of compromise.
    - An anomaly is not automatically malicious.
    - Risk scores and model confidence should not be treated as calibrated probabilities.
    - This version supports uploaded CSV analysis only.
    - It does not perform live network monitoring or vulnerability scanning.
    - Training metrics do not guarantee performance on other networks.
    """)