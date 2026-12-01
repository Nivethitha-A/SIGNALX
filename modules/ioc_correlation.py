
import pandas as pd
import ipaddress
import re
from urllib.parse import urlparse


def normalize_ip(value):
    try:
        return str(ipaddress.ip_address(str(value).strip()))
    except Exception:
        return None


def find_ip_columns(df):
    normalized = {
        str(col).strip().lower().replace(" ", "").replace("_", "").replace("-", ""): col
        for col in df.columns
    }

    source_candidates = [
        "sourceip", "srcip", "sourceaddress", "srcaddress"
    ]
    destination_candidates = [
        "destinationip", "destip", "dstip",
        "destinationaddress", "dstaddress"
    ]

    src = next((normalized[x] for x in source_candidates if x in normalized), None)
    dst = next((normalized[x] for x in destination_candidates if x in normalized), None)

    return src, dst


def load_ioc_database(file):
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip().str.lower()

    if not {"indicator", "type"}.issubset(df.columns):
        raise ValueError("IOC CSV must contain indicator and type columns.")

    for col in ["threat", "confidence", "source"]:
        if col not in df.columns:
            df[col] = "Unknown"

    df["indicator"] = df["indicator"].astype(str).str.strip()
    df["type"] = df["type"].astype(str).str.lower().str.strip()

    return df


def correlate_iocs(flows, iocs):
    results = flows.copy()

    src_col, dst_col = find_ip_columns(results)

    if src_col is None and dst_col is None:
        raise ValueError(
            "No IP columns found. Available columns: "
            + ", ".join(map(str, results.columns))
        )

    ioc_lookup = {}

    for _, row in iocs.iterrows():
        indicator = str(row["indicator"]).strip()
        ioc_type = str(row["type"]).lower().strip()

        if ioc_type in ["ip", "ipv4", "ipv6"]:
            indicator = normalize_ip(indicator)

        elif ioc_type in ["domain", "hostname"]:
            indicator = indicator.lower().strip(".")

        if indicator:
            ioc_lookup[(ioc_type, indicator)] = row

    matches = []

    for _, flow in results.iterrows():
        flow_matches = []

        for col in [src_col, dst_col]:
            if col is None:
                continue

            ip_value = normalize_ip(flow[col])

            if ip_value and ("ip", ip_value) in ioc_lookup:
                flow_matches.append(ioc_lookup[("ip", ip_value)])

        matches.append(flow_matches)

    results["IOC_Match"] = [
        "Match Found" if m else "No Match" for m in matches
    ]

    results["Matched_IOCs"] = [
        "; ".join(str(x["indicator"]) for x in m) for m in matches
    ]

    results["IOC_Threat"] = [
        "; ".join(str(x["threat"]) for x in m) for m in matches
    ]

    results["IOC_Source"] = [
        "; ".join(str(x["source"]) for x in m) for m in matches
    ]

    return results
