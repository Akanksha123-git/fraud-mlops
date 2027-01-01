import html as html_lib
import io
import json
import os
import sys
import threading
import time
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
for _cand in (_APP_DIR, os.path.dirname(_APP_DIR)):
    if os.path.exists(os.path.join(_cand, "fraud_features.py")) and _cand not in sys.path:
        sys.path.insert(0, _cand)

import fraud_features as ff
from fraud_features import (
    ALL_49_FEATURES,
    AUTH_METHODS,
    DEFAULT_RULE_CONFIG,
    ENTITY_ID_FEATURES,
    FEATURE_COLUMNS,
    FRAUD_PROB_THRESHOLD,
    MCC_CATEGORIES,
    STATES,
    SUSPICIOUS_PROB_THRESHOLD,
    TRANSACTION_TYPES,
    TXN_STATUSES,
    VALID_CHANNELS,
    classify_probability,
    combine_ml_and_rule_decision,
    combine_transaction_with_lakebase_profile,
    evaluate_fraud_rules,
    parse_endpoint_prediction,
    standardize_transaction_df,
)

try:
    from zoneinfo import ZoneInfo
    IST_TZ = ZoneInfo("Asia/Kolkata")
except Exception:
    IST_TZ = timezone(timedelta(hours=5, minutes=30))


def now_ist() -> datetime:
    return datetime.now(timezone.utc).astimezone(IST_TZ)


import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    import altair as alt
except Exception:
    alt = None

try:
    from databricks.sdk import WorkspaceClient
except Exception:
    WorkspaceClient = None

# ---------------------------------------------------------------------------
# Page Config & Dark Navy FinTech SOC Theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Fraud Detection SOC | 49-Feature + FR001–FR015 + Lakebase",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --fd-card: #0f2142;
        --fd-border: rgba(96, 165, 250, 0.20);
        --fd-border-strong: rgba(96, 165, 250, 0.42);
        --fd-accent: #3b82f6;
        --fd-text: #e6edf7;
        --fd-muted: #9fb0c8;
    }
    .stApp {
        background: radial-gradient(1100px 520px at 8% -8%, rgba(59, 130, 246, 0.14), transparent 60%),
                    linear-gradient(180deg, #071225 0%, #050d1c 100%);
        color: var(--fd-text);
        font-family: "Inter", "Segoe UI", system-ui, sans-serif;
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1640px; }
    h1, h2, h3, h4 { color: #f1f5fb !important; }
    section[data-testid="stSidebar"] > div { background: linear-gradient(180deg, #0a1830 0%, #071225 100%); }
    section[data-testid="stSidebar"] { border-right: 1px solid var(--fd-border); }
    .fd-header {
        background: linear-gradient(135deg, #0d1f3f 0%, #0b1a35 55%, #102a5c 100%);
        border: 1px solid var(--fd-border-strong); border-radius: 16px;
        padding: 18px 22px; margin-bottom: 14px; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .fd-header-top { display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap; }
    .fd-title { font-size: 1.55rem; font-weight: 750; color: #f8fafc; }
    .fd-tagline { font-size: 0.84rem; color: var(--fd-muted); margin-top: 3px; }
    .fd-pill {
        display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; border-radius: 999px;
        font-size: 0.74rem; font-weight: 600; background: rgba(59, 130, 246, 0.14); color: #cfe0f7;
        border: 1px solid var(--fd-border-strong); margin-left: 6px;
    }
    .fd-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
    .fd-dot.live { background: #22c55e; }
    .fd-dot.demo { background: #f59e0b; }
    .fd-kpi {
        position: relative; overflow: hidden; height: 112px;
        background: linear-gradient(160deg, #10244c 0%, #0b1a35 100%);
        border: 1px solid var(--fd-border); border-radius: 14px; padding: 13px 16px 12px 19px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
    }
    .fd-kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--kpi-color, #3b82f6); }
    .fd-kpi-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--fd-muted); font-weight: 650; }
    .fd-kpi-value { font-size: 1.95rem; font-weight: 750; color: var(--kpi-val-color, #f8fafc); line-height: 1.15; margin-top: 4px; }
    .fd-kpi-sub { font-size: 0.74rem; color: var(--fd-muted); margin-top: 3px; }
    .fd-panel {
        background: linear-gradient(160deg, #0f2142 0%, #0b1a35 100%);
        border: 1px solid var(--fd-border); border-radius: 14px; padding: 15px 18px;
        margin-bottom: 12px; box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
    }
    .fd-kv-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px; margin-top: 10px; }
    .fd-kv { background: rgba(5, 13, 28, 0.58); border: 1px solid rgba(96, 165, 250, 0.14); border-radius: 10px; padding: 8px 11px; }
    .fd-kv-label { font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.07em; color: var(--fd-muted); font-weight: 650; }
    .fd-kv-value { font-size: 0.90rem; font-weight: 650; color: #f1f5fb; margin-top: 2px; word-break: break-word; }
    .fd-badge { display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px; font-size: 0.73rem; font-weight: 750; letter-spacing: 0.04em; white-space: nowrap; }
    .fd-badge-critical, .fd-badge-fraud { background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.55); }
    .fd-badge-high, .fd-badge-suspicious { background: rgba(245, 158, 11, 0.18); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.55); }
    .fd-badge-medium { background: rgba(56, 189, 248, 0.18); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.55); }
    .fd-badge-low, .fd-badge-legit { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.55); }
    .fd-badge-error { background: rgba(148, 163, 184, 0.18); color: #e2e8f0; border: 1px solid rgba(148, 163, 184, 0.5); }
    .fd-rule-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 8px; margin-top: 8px; }
    .fd-rule-card { border-radius: 11px; padding: 10px 12px; border: 1px solid rgba(148, 163, 184, 0.2); background: rgba(5, 13, 28, 0.55); }
    .fd-rule-card.on { border-color: rgba(239, 68, 68, 0.55); background: rgba(239, 68, 68, 0.09); }
    .fd-rule-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
    .fd-rule-id { font-size: 0.74rem; font-weight: 800; color: #f8fafc; }
    .fd-rule-pts { font-size: 0.68rem; font-weight: 750; padding: 2px 7px; border-radius: 6px; }
    .fd-rule-pts.on { background: rgba(239, 68, 68, 0.25); color: #fca5a5; }
    .fd-rule-pts.off { background: rgba(16, 185, 129, 0.16); color: #6ee7b7; }
    .fd-rule-name { font-size: 0.80rem; font-weight: 650; color: #dbe7f7; margin-top: 3px; }
    .fd-rule-desc { font-size: 0.71rem; color: var(--fd-muted); margin-top: 3px; line-height: 1.3; }
    .fd-meter { height: 8px; border-radius: 999px; background: rgba(148, 163, 184, 0.20); overflow: hidden; margin-top: 6px; }
    .fd-meter-fill { height: 100%; border-radius: 999px; }
    .fd-chip { display: inline-flex; gap: 5px; align-items: center; padding: 4px 10px; border-radius: 8px; background: rgba(59, 130, 246, 0.12); border: 1px solid rgba(96, 165, 250, 0.25); font-size: 0.75rem; color: #b6c4d9; margin: 0 6px 6px 0; }
    .fd-chip b { color: #f1f5fb; }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; background: rgba(11, 26, 53, 0.85); padding: 5px; border-radius: 12px; border: 1px solid var(--fd-border); }
    .stTabs [data-baseweb="tab"] { padding: 7px 14px; border-radius: 9px; color: #b6c4d9 !important; }
    .stTabs [aria-selected="true"] { background: linear-gradient(135deg, #3b82f6, #1d4ed8) !important; color: #fff !important; }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


def esc(v: Any) -> str:
    return html_lib.escape("" if v is None else str(v))


def badge_html(label: str) -> str:
    u = str(label or "").upper()
    if u in ("CRITICAL", "FRAUD", "HOLD_FOR_VERIFICATION", "HOLD_OR_BLOCK", "REVIEW_BLOCK"):
        cls = "fd-badge-critical"
    elif u in ("HIGH", "SUSPICIOUS", "STEP_UP_OR_REVIEW"):
        cls = "fd-badge-high"
    elif u in ("MEDIUM", "MONITOR"):
        cls = "fd-badge-medium"
    elif u in ("ENDPOINT_ERROR", "ERROR"):
        cls = "fd-badge-error"
    else:
        cls = "fd-badge-low"
    return f'<span class="fd-badge {cls}">{esc(label)}</span>'


def kpi_html(label: str, val: str, sub: str, color: str, val_color: str = "#f8fafc") -> str:
    return (
        f'<div class="fd-kpi" style="--kpi-color:{color}; --kpi-val-color:{val_color};">'
        f'<div class="fd-kpi-label">{esc(label)}</div>'
        f'<div class="fd-kpi-value">{val}</div>'
        f'<div class="fd-kpi-sub">{esc(sub)}</div></div>'
    )


def kv_html(label: str, val_html: str) -> str:
    return f'<div class="fd-kv"><div class="fd-kv-label">{esc(label)}</div><div class="fd-kv-value">{val_html}</div></div>'


# ---------------------------------------------------------------------------
# Demo Scenario Presets (1-click banking fraud demonstrations)
# ---------------------------------------------------------------------------
SCENARIO_PRESETS: Dict[str, Dict[str, Any]] = {
    "Custom": {},
    "Genuine Payment": {
        "transaction_amount": 3500, "transaction_type": "UPI", "merchant_category_code": "GROCERY",
        "transaction_status": "APPROVED", "beneficiary_new_flag": 0, "beneficiary_age_days": 220,
        "beneficiary_risk_score": 0.05, "beneficiary_fraud_report_flag": 0,
        "new_device_flag": 0, "device_age_days": 650, "sim_change_last_7d_flag": 0, "device_rooted_flag": 0,
        "ip_reputation_risk_score": 0.05, "vpn_proxy_flag": 0, "geo_distance_km": 0.0, "geo_velocity_kmph": 0.0,
        "failed_login_attempts_1h": 0, "failed_otp_attempts_1h": 0, "failed_pin_attempts_1h": 0,
        "mfa_success_flag": 1, "password_reset_last_24h_flag": 0, "account_access_change_flag": 0,
        "txn_count_5m": 1, "txn_count_1h": 1, "unique_beneficiaries_1h": 1, "declined_txn_count_1h": 0,
    },
    "SIM Swap + New Beneficiary": {
        "transaction_amount": 250000, "transaction_type": "IMPS", "merchant_category_code": "P2P_TRANSFER",
        "transaction_status": "APPROVED", "beneficiary_new_flag": 1, "beneficiary_age_days": 0,
        "beneficiary_risk_score": 0.65, "beneficiary_fraud_report_flag": 0,
        "new_device_flag": 1, "device_age_days": 1, "sim_change_last_7d_flag": 1, "device_rooted_flag": 0,
        "ip_reputation_risk_score": 0.72, "vpn_proxy_flag": 1, "geo_distance_km": 1410.0, "geo_velocity_kmph": 1200.0,
        "failed_login_attempts_1h": 1, "failed_otp_attempts_1h": 2, "failed_pin_attempts_1h": 0,
        "mfa_success_flag": 1, "password_reset_last_24h_flag": 1, "account_access_change_flag": 1,
        "txn_count_5m": 6, "txn_count_1h": 8, "unique_beneficiaries_1h": 4, "declined_txn_count_1h": 0,
    },
    "Account Takeover": {
        "transaction_amount": 195000, "transaction_type": "NEFT", "merchant_category_code": "WIRE_TRANSFER",
        "transaction_status": "APPROVED", "beneficiary_new_flag": 1, "beneficiary_age_days": 1,
        "beneficiary_risk_score": 0.55, "beneficiary_fraud_report_flag": 0,
        "new_device_flag": 1, "device_age_days": 0, "sim_change_last_7d_flag": 0, "device_rooted_flag": 1,
        "ip_reputation_risk_score": 0.91, "vpn_proxy_flag": 1, "geo_distance_km": 1750.0, "geo_velocity_kmph": 1500.0,
        "failed_login_attempts_1h": 3, "failed_otp_attempts_1h": 1, "failed_pin_attempts_1h": 0,
        "mfa_success_flag": 1, "password_reset_last_24h_flag": 1, "account_access_change_flag": 1,
        "txn_count_5m": 2, "txn_count_1h": 3, "unique_beneficiaries_1h": 2, "declined_txn_count_1h": 1,
    },
    "Mule Account Beneficiary": {
        "transaction_amount": 48000, "transaction_type": "IMPS", "merchant_category_code": "P2P_TRANSFER",
        "transaction_status": "APPROVED", "beneficiary_new_flag": 1, "beneficiary_age_days": 2,
        "beneficiary_risk_score": 0.94, "beneficiary_fraud_report_flag": 1,
        "beneficiary_unique_customer_count": 9, "beneficiary_txn_count_24h": 12, "beneficiary_amount_sum_24h": 480000.0,
        "new_device_flag": 0, "device_age_days": 400, "sim_change_last_7d_flag": 0, "device_rooted_flag": 0,
        "ip_reputation_risk_score": 0.15, "vpn_proxy_flag": 0, "geo_distance_km": 0.0, "geo_velocity_kmph": 0.0,
        "failed_login_attempts_1h": 0, "failed_otp_attempts_1h": 0, "failed_pin_attempts_1h": 0,
        "mfa_success_flag": 1, "password_reset_last_24h_flag": 0, "account_access_change_flag": 0,
        "txn_count_5m": 2, "txn_count_1h": 3, "unique_beneficiaries_1h": 1, "declined_txn_count_1h": 0,
    },
    "Velocity Burst + Structuring": {
        "transaction_amount": 47500, "transaction_type": "UPI", "merchant_category_code": "CRYPTO_EXCHANGE",
        "transaction_status": "APPROVED", "beneficiary_new_flag": 1, "beneficiary_age_days": 3,
        "beneficiary_risk_score": 0.40, "beneficiary_fraud_report_flag": 0,
        "new_device_flag": 0, "device_age_days": 300, "sim_change_last_7d_flag": 0, "device_rooted_flag": 0,
        "ip_reputation_risk_score": 0.30, "vpn_proxy_flag": 0, "geo_distance_km": 0.0, "geo_velocity_kmph": 0.0,
        "failed_login_attempts_1h": 0, "failed_otp_attempts_1h": 0, "failed_pin_attempts_1h": 0,
        "mfa_success_flag": 1, "password_reset_last_24h_flag": 0, "account_access_change_flag": 0,
        "txn_count_5m": 6, "txn_count_1h": 11, "unique_beneficiaries_1h": 5, "declined_txn_count_1h": 0,
    },
    "Credential Attack / Decline-to-Success": {
        "transaction_amount": 85000, "transaction_type": "CARD", "merchant_category_code": "JEWELLERY",
        "transaction_status": "APPROVED", "beneficiary_new_flag": 1, "beneficiary_age_days": 5,
        "beneficiary_risk_score": 0.35, "beneficiary_fraud_report_flag": 0,
        "new_device_flag": 1, "device_age_days": 2, "sim_change_last_7d_flag": 0, "device_rooted_flag": 0,
        "ip_reputation_risk_score": 0.78, "vpn_proxy_flag": 1, "geo_distance_km": 850.0, "geo_velocity_kmph": 950.0,
        "failed_login_attempts_1h": 2, "failed_otp_attempts_1h": 4, "failed_pin_attempts_1h": 1,
        "mfa_success_flag": 1, "password_reset_last_24h_flag": 0, "account_access_change_flag": 0,
        "txn_count_5m": 3, "txn_count_1h": 5, "unique_beneficiaries_1h": 2, "declined_txn_count_1h": 3,
    },
    "Dormant Account Activation": {
        "transaction_amount": 120000, "transaction_type": "RTGS", "merchant_category_code": "WIRE_TRANSFER",
        "transaction_status": "APPROVED", "account_dormant_days": 90.0,
        "beneficiary_new_flag": 1, "beneficiary_age_days": 1, "beneficiary_risk_score": 0.45,
        "new_device_flag": 1, "device_age_days": 1, "sim_change_last_7d_flag": 0, "device_rooted_flag": 0,
        "ip_reputation_risk_score": 0.45, "vpn_proxy_flag": 0, "geo_distance_km": 600.0, "geo_velocity_kmph": 50.0,
        "failed_login_attempts_1h": 0, "failed_otp_attempts_1h": 0, "failed_pin_attempts_1h": 0,
        "mfa_success_flag": 1, "password_reset_last_24h_flag": 0, "account_access_change_flag": 0,
        "txn_count_5m": 1, "txn_count_1h": 1, "unique_beneficiaries_1h": 1, "declined_txn_count_1h": 0,
    },
}


# ---------------------------------------------------------------------------
# Local Demo ML Scorer (used ONLY when not connected to Databricks Serving)
# ---------------------------------------------------------------------------
def local_ml_risk_score(f: Dict[str, Any]) -> float:
    amt_ratio = float(f.get("amount_to_avg_ratio", 1.0))
    ben_risk = float(f.get("beneficiary_risk_score", 0.0))
    ip_risk = float(f.get("ip_reputation_risk_score", 0.0))
    new_dev = float(f.get("new_device_flag", 0))
    sim_chg = float(f.get("sim_change_last_7d_flag", 0))
    pw_rst = float(f.get("password_reset_last_24h_flag", 0))
    auth_fail = float(f.get("failed_login_attempts_1h", 0)) + float(f.get("failed_otp_attempts_1h", 0)) + float(f.get("failed_pin_attempts_1h", 0))
    cnt_5m = float(f.get("txn_count_5m", 1))
    geo_vel = float(f.get("geo_velocity_kmph", 0))
    dormant = float(f.get("account_dormant_days", 0))
    ben_rep = float(f.get("beneficiary_fraud_report_flag", 0))
    decl_1h = float(f.get("declined_txn_count_1h", 0))

    logit = (
        -3.9
        + 0.75 * np.log1p(max(0.0, amt_ratio - 1.0))
        + 2.40 * ben_risk
        + 2.20 * ben_rep
        + 1.90 * ip_risk
        + 1.05 * new_dev
        + 1.25 * sim_chg
        + 1.00 * pw_rst
        + 0.55 * min(auth_fail, 5.0)
        + 0.40 * max(0.0, cnt_5m - 2.0)
        + 0.90 * (1.0 if geo_vel >= 800 else 0.0)
        + 0.85 * (1.0 if dormant >= 30 else 0.0)
        + 0.55 * min(decl_1h, 4.0)
    )
    return float(1.0 / (1.0 + np.exp(-logit)))


# ---------------------------------------------------------------------------
# Databricks Client, SQL & Serving Endpoint Helpers
# ---------------------------------------------------------------------------
def get_workspace_client(host: str = "", token: str = ""):
    if WorkspaceClient is None:
        return None
    try:
        from databricks.sdk.core import Config
        if host and token:
            return WorkspaceClient(config=Config(host=host, token=token, http_timeout_seconds=300))
        return WorkspaceClient(config=Config(http_timeout_seconds=300))
    except Exception:
        return None


def _read_table_via_sql(table_name: str, limit: int = 5000, host: str = "", token: str = "", warehouse_id: str = "") -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    if not warehouse_id:
        return None, "DATABRICKS_WAREHOUSE_ID is not configured."
    w = get_workspace_client(host, token)
    if w is None:
        return None, "WorkspaceClient unavailable."
    try:
        from databricks.sdk.service.sql import StatementParameterListItem, StatementState
        res = w.statement_execution.execute_statement(
            warehouse_id=warehouse_id,
            statement=f"SELECT * FROM IDENTIFIER(:tbl) LIMIT {int(limit)}",
            parameters=[StatementParameterListItem(name="tbl", value=str(table_name))],
            wait_timeout="30s",
        )
        deadline = time.time() + 60
        while res.status and res.status.state in (StatementState.PENDING, StatementState.RUNNING) and time.time() < deadline:
            time.sleep(1.0)
            res = w.statement_execution.get_statement(res.statement_id)
        if not res.status or res.status.state != StatementState.SUCCEEDED:
            return None, getattr(getattr(res.status, "error", None), "message", "SQL read failed")
        cols = [c.name for c in res.manifest.schema.columns] if (res.manifest and res.manifest.schema) else []
        rows = (res.result.data_array if res.result and res.result.data_array else []) or []
        return pd.DataFrame(rows, columns=cols), None
    except Exception as e:
        return None, str(e)[:260]


def call_serving_endpoint(host: str, token: str, endpoint_name: str, payload: Dict[str, Any]) -> Tuple[Optional[float], str, float, Optional[str]]:
    t0 = time.perf_counter()
    w = get_workspace_client(host, token)
    if w is not None:
        try:
            resp = w.serving_endpoints.query(name=endpoint_name, dataframe_records=[payload])
            lat = (time.perf_counter() - t0) * 1000.0
            preds = getattr(resp, "predictions", None)
            if not preds and hasattr(resp, "as_dict"):
                preds = resp.as_dict().get("predictions")
            if not preds:
                return None, "ERROR", lat, "Endpoint returned empty predictions."
            verdict, prob = parse_endpoint_prediction(preds[0])
            return prob, verdict, lat, None
        except Exception as e:
            if not (host and token):
                return None, "ERROR", (time.perf_counter() - t0) * 1000.0, str(e)[:260]
    if host and token:
        url = f"{host.rstrip('/')}/serving-endpoints/{endpoint_name}/invocations"
        try:
            r = requests.post(url, headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                              json={"dataframe_records": [payload]}, timeout=300)
            lat = (time.perf_counter() - t0) * 1000.0
            if r.status_code != 200:
                return None, "ERROR", lat, f"HTTP {r.status_code}: {r.text[:220]}"
            verdict, prob = parse_endpoint_prediction(r.json()["predictions"][0])
            return prob, verdict, lat, None
        except Exception as e:
            return None, "ERROR", (time.perf_counter() - t0) * 1000.0, str(e)[:260]
    return None, "ERROR", (time.perf_counter() - t0) * 1000.0, "Missing Databricks credentials."


@st.cache_data(ttl=120)
def load_data(strict_live: bool, allow_csv_fallback: bool, host: str, token: str, warehouse_id: str):
    online_tbl = os.getenv("ONLINE_TABLE", "workspace.default.transactions_fraud_detection_online_features")
    offline_tbl = os.getenv("OFFLINE_TABLE", "workspace.default.transactions_fraud_detection_offline_features")
    rule_cfg_tbl = os.getenv("RULE_CONFIG_TABLE", "workspace.default.fraud_rule_config")

    rule_config = list(DEFAULT_RULE_CONFIG)
    if strict_live:
        on_df, on_err = _read_table_via_sql(online_tbl, 2000, host, token, warehouse_id)
        off_df, _ = _read_table_via_sql(offline_tbl, 5000, host, token, warehouse_id)
        rc_df, _ = _read_table_via_sql(rule_cfg_tbl, 100, host, token, warehouse_id)
        if rc_df is not None and not rc_df.empty:
            rc_df["enabled"] = rc_df["enabled"].astype(str).str.lower().isin(["true", "1", "yes"])
            rule_config = rc_df.to_dict(orient="records")
        if on_df is not None and not on_df.empty:
            if "customer_name" not in on_df.columns:
                on_df["customer_name"] = on_df["customer_id"]
            if off_df is None or off_df.empty:
                off_df = on_df.copy()
            return off_df, on_df.sort_values("customer_id").reset_index(drop=True), rule_config, f"Lakebase Online Store ({online_tbl})", None
        if not allow_csv_fallback:
            return pd.DataFrame(), pd.DataFrame(), rule_config, f"Lakebase Unreachable ({online_tbl})", on_err

    # Local CSV fallback (`india_banking_fraud_realistic_5000.csv`)
    candidates = [
        os.path.join(_APP_DIR, "india_banking_fraud_realistic_5000.csv"),
        os.path.join(os.path.dirname(_APP_DIR), "india_banking_fraud_realistic_5000.csv"),
    ]
    csv_path = next((p for p in candidates if os.path.exists(p)), "")
    if csv_path:
        raw = pd.read_csv(csv_path)
        off_df = standardize_transaction_df(raw)
        if "customer_name" not in off_df.columns:
            off_df["customer_name"] = off_df["customer_id"]
        on_df = off_df.sort_values("transaction_timestamp").drop_duplicates("customer_id", keep="last").sort_values("customer_id").reset_index(drop=True)
        return off_df, on_df, rule_config, f"Local CSV ({os.path.basename(csv_path)})", None

    # Minimal seed fallback so UI renders even without CSV
    seed = pd.DataFrame([{
        "transaction_id": "TXN0000001", "customer_id": "CUST00061", "customer_name": "CUST00061",
        "transaction_timestamp": "2026-12-19T12:00:00", "transaction_amount": 5000.0,
        "transaction_type": "UPI", "transaction_channel": "Mobile", "merchant_category_code": "GROCERY",
        "transaction_status": "APPROVED", "account_age_days": 1200, "customer_avg_amount_30d": 5000.0,
        "customer_max_amount_30d": 15000.0, "customer_txn_count_30d": 12, "customer_avg_balance": 120000.0,
        "account_dormant_days": 1.0, "customer_risk_score": 0.1, "beneficiary_id": "BEN00001",
        "beneficiary_new_flag": 0, "beneficiary_age_days": 180, "beneficiary_txn_count_24h": 0,
        "beneficiary_amount_sum_24h": 0.0, "beneficiary_unique_customer_count": 1,
        "beneficiary_risk_score": 0.05, "beneficiary_fraud_report_flag": 0,
        "device_id": "DEV_CUST00061_01", "device_age_days": 600, "new_device_flag": 0,
        "device_customer_count": 1, "sim_change_last_7d_flag": 0, "device_rooted_flag": 0,
        "device_behavior_deviation": 0.1, "ip_address": "198.51.100.1", "ip_reputation_risk_score": 0.05,
        "vpn_proxy_flag": 0, "transaction_origin_state": "Maharashtra", "customer_home_state": "Maharashtra",
        "geo_distance_km": 0.0, "geo_velocity_kmph": 0.0, "failed_login_attempts_1h": 0,
        "failed_otp_attempts_1h": 0, "failed_pin_attempts_1h": 0, "authentication_method": "MPIN",
        "mfa_success_flag": 1, "password_reset_last_24h_flag": 0, "account_access_change_flag": 0,
        "txn_count_5m": 1, "txn_count_1h": 1, "amount_sum_5m": 5000.0, "amount_sum_1h": 5000.0,
        "amount_to_avg_ratio": 1.0, "unique_beneficiaries_1h": 1, "declined_txn_count_1h": 0,
    }])
    return seed, seed, rule_config, "Built-in Seed (Demo Only)", None


def persist_audit_to_delta(event: Dict[str, Any], host: str, token: str, warehouse_id: str) -> None:
    if not warehouse_id or event["final_verdict"] == "ENDPOINT_ERROR":
        return
    w = get_workspace_client(host, token)
    if w is None:
        return
    try:
        from databricks.sdk.service.sql import StatementParameterListItem
        pred_tbl = os.getenv("PREDICTIONS_TABLE", "workspace.default.real_time_fraud_predictions")
        rules_tbl = os.getenv("RULE_RESULTS_TABLE", "workspace.default.fraud_rule_results")
        prob_val = event["ml_fraud_prob"] if event["ml_fraud_prob"] is not None else 0.0
        reval = event["rule_details"]
        params = [
            StatementParameterListItem(name="tbl", value=pred_tbl),
            StatementParameterListItem(name="tid", value=event["txn_id"]),
            StatementParameterListItem(name="cid", value=event["customer_id"]),
            StatementParameterListItem(name="cname", value=event["customer_name"]),
            StatementParameterListItem(name="ts", value=event["ts_str"]),
            StatementParameterListItem(name="amt", value=str(float(event["transaction_amount"])), type="DOUBLE"),
            StatementParameterListItem(name="ttype", value=event["transaction_type"]),
            StatementParameterListItem(name="ch", value=event["transaction_channel"]),
            StatementParameterListItem(name="mcc", value=event["features_49"]["merchant_category_code"]),
            StatementParameterListItem(name="orig", value=event["features_49"]["transaction_origin_state"]),
            StatementParameterListItem(name="home", value=event["features_49"]["customer_home_state"]),
            StatementParameterListItem(name="ml_p", value=str(float(prob_val)), type="DOUBLE"),
            StatementParameterListItem(name="rscore", value=str(int(reval["rule_risk_score"])), type="INT"),
            StatementParameterListItem(name="rband", value=reval["rule_risk_band"]),
            StatementParameterListItem(name="rids", value=reval["triggered_rule_summary"]),
            StatementParameterListItem(name="mldec", value=event["ml_verdict"]),
            StatementParameterListItem(name="rdec", value=reval["rule_decision"]),
            StatementParameterListItem(name="fdec", value=event["final_decision"]),
            StatementParameterListItem(name="plabel", value=event["final_verdict"]),
            StatementParameterListItem(name="rlvl", value=reval["rule_risk_band"]),
            StatementParameterListItem(name="mname", value=str(event.get("model_name", ""))),
            StatementParameterListItem(name="malias", value=str(event.get("model_alias", "champion"))),
            StatementParameterListItem(name="dts", value=now_ist().isoformat()),
        ]
        w.statement_execution.execute_statement(
            warehouse_id=warehouse_id,
            statement=(
                "INSERT INTO IDENTIFIER(:tbl) "
                "(transaction_id, customer_id, customer_name, transaction_timestamp, transaction_amount, "
                "transaction_type, transaction_channel, merchant_category_code, transaction_origin_state, "
                "customer_home_state, ml_fraud_probability, rule_risk_score, rule_risk_band, triggered_rule_ids, "
                "ml_decision, rule_decision, final_decision, prediction_label, risk_level, model_name, model_alias, decision_timestamp) "
                "VALUES (:tid, :cid, :cname, :ts, :amt, :ttype, :ch, :mcc, :orig, :home, :ml_p, :rscore, "
                ":rband, :rids, :mldec, :rdec, :fdec, :plabel, :rlvl, :mname, :malias, :dts)"
            ),
            parameters=params,
            wait_timeout="5s",
        )
        for r in reval["rule_results"]:
            if not r["triggered"]:
                continue
            w.statement_execution.execute_statement(
                warehouse_id=warehouse_id,
                statement=(
                    "INSERT INTO IDENTIFIER(:tbl) "
                    "(transaction_id, customer_id, rule_id, rule_name, category, points, suggested_action, reason, decision_timestamp) "
                    "VALUES (:tid, :cid, :rid, :rname, :cat, :pts, :act, :reason, :dts)"
                ),
                parameters=[
                    StatementParameterListItem(name="tbl", value=rules_tbl),
                    StatementParameterListItem(name="tid", value=event["txn_id"]),
                    StatementParameterListItem(name="cid", value=event["customer_id"]),
                    StatementParameterListItem(name="rid", value=r["rule_id"]),
                    StatementParameterListItem(name="rname", value=r["rule_name"]),
                    StatementParameterListItem(name="cat", value=r["category"]),
                    StatementParameterListItem(name="pts", value=str(int(r["points"])), type="INT"),
                    StatementParameterListItem(name="act", value=r["suggested_action"]),
                    StatementParameterListItem(name="reason", value=r["reason"][:400]),
                    StatementParameterListItem(name="dts", value=now_ist().isoformat()),
                ],
                wait_timeout="5s",
            )
    except Exception as e:
        print(f"[audit] write error: {e}", file=sys.stderr)


def run_shadow_ab_async(
    event: Dict[str, Any],
    shadow_endpoint: str,
    champion_endpoint: str,
    host: str,
    token: str,
    warehouse_id: str,
) -> None:
    """Zero-impact Shadow A/B: invokes Challenger silently in a background thread and logs paired comparison."""
    if not shadow_endpoint or not warehouse_id or event["final_verdict"] == "ENDPOINT_ERROR":
        return

    def _worker():
        try:
            sh_prob, sh_verdict, sh_lat, sh_err = call_serving_endpoint(host, token, shadow_endpoint, event["endpoint_request"])
            w = get_workspace_client(host, token)
            if w is None:
                return
            from databricks.sdk.service.sql import StatementParameterListItem
            sh_tbl = os.getenv("SHADOW_AB_TABLE", "workspace.default.ab_test_realtime_logs")
            w.statement_execution.execute_statement(
                warehouse_id=warehouse_id,
                statement=(
                    f"CREATE TABLE IF NOT EXISTS {sh_tbl} ("
                    "transaction_id STRING, ts_ist STRING, customer_id STRING, "
                    "champion_endpoint STRING, champion_prob DOUBLE, champion_decision STRING, champion_latency_ms DOUBLE, "
                    "shadow_endpoint STRING, challenger_prob DOUBLE, challenger_decision STRING, challenger_latency_ms DOUBLE, "
                    "agreement INT, shadow_error STRING) USING DELTA"
                ),
                wait_timeout="10s",
            )
            agree = 1 if (sh_err is None and sh_verdict == event["ml_verdict"]) else 0
            w.statement_execution.execute_statement(
                warehouse_id=warehouse_id,
                statement=(
                    "INSERT INTO IDENTIFIER(:tbl) "
                    "(transaction_id, ts_ist, customer_id, champion_endpoint, champion_prob, champion_decision, "
                    "champion_latency_ms, shadow_endpoint, challenger_prob, challenger_decision, challenger_latency_ms, "
                    "agreement, shadow_error) "
                    "VALUES (:tid, :ts, :cid, :cep, :cp, :cdec, :clat, :sep, :sp, :sdec, :slat, :agree, :serr)"
                ),
                parameters=[
                    StatementParameterListItem(name="tbl", value=sh_tbl),
                    StatementParameterListItem(name="tid", value=str(event["txn_id"])),
                    StatementParameterListItem(name="ts", value=str(event["timestamp"])),
                    StatementParameterListItem(name="cid", value=str(event["customer_id"])),
                    StatementParameterListItem(name="cep", value=str(champion_endpoint)),
                    StatementParameterListItem(name="cp", value=str(float(event["ml_fraud_prob"])) if event["ml_fraud_prob"] is not None else "0.0", type="DOUBLE"),
                    StatementParameterListItem(name="cdec", value=str(event["ml_verdict"])),
                    StatementParameterListItem(name="clat", value=str(float(event["latency_ms"])), type="DOUBLE"),
                    StatementParameterListItem(name="sep", value=str(shadow_endpoint)),
                    StatementParameterListItem(name="sp", value=str(float(sh_prob)) if sh_prob is not None else None, type="DOUBLE"),
                    StatementParameterListItem(name="sdec", value=str(sh_verdict)),
                    StatementParameterListItem(name="slat", value=str(float(round(sh_lat, 2))), type="DOUBLE"),
                    StatementParameterListItem(name="agree", value=str(int(agree)), type="INT"),
                    StatementParameterListItem(name="serr", value=str(sh_err or "")[:300]),
                ],
                wait_timeout="5s",
            )
        except Exception as e:
            print(f"[shadow_ab] background error: {e}", file=sys.stderr)

    threading.Thread(target=_worker, daemon=True).start()


# ---------------------------------------------------------------------------
# Analyst Case Disposition (Human-in-the-Loop Feedback Loop)
# ---------------------------------------------------------------------------
CASE_DISPOSITIONS: Dict[str, Optional[int]] = {
    "UNDER_INVESTIGATION": None,
    "CONFIRMED_FRAUD": 1,
    "FALSE_POSITIVE": 0,
    "GENUINE_AFTER_STEP_UP": 0,
    "ESCALATED_STR": 1,
}


def persist_case_disposition(record: Dict[str, Any], host: str, token: str, warehouse_id: str) -> Optional[str]:
    """Persist an analyst disposition record to workspace.default.fraud_case_dispositions (parameterized SQL)."""
    if not warehouse_id:
        return None
    w = get_workspace_client(host, token)
    if w is None:
        return "WorkspaceClient unavailable"
    try:
        from databricks.sdk.service.sql import StatementParameterListItem
        case_tbl = os.getenv("CASE_DISPOSITIONS_TABLE", "workspace.default.fraud_case_dispositions")
        fb = record.get("feedback_label")
        params = [
            StatementParameterListItem(name="tbl", value=case_tbl),
            StatementParameterListItem(name="case_id", value=str(record["case_id"])),
            StatementParameterListItem(name="tid", value=str(record["transaction_id"])),
            StatementParameterListItem(name="cid", value=str(record["customer_id"])),
            StatementParameterListItem(name="ml_p", value=str(float(record["ml_fraud_probability"])) if record.get("ml_fraud_probability") is not None else None, type="DOUBLE"),
            StatementParameterListItem(name="rscore", value=str(int(record["rule_risk_score"])), type="INT"),
            StatementParameterListItem(name="rids", value=str(record["triggered_rule_ids"])),
            StatementParameterListItem(name="sdec", value=str(record["system_decision"])),
            StatementParameterListItem(name="disp", value=str(record["analyst_disposition"])),
            StatementParameterListItem(name="aid", value=str(record["analyst_id"])),
            StatementParameterListItem(name="notes", value=str(record.get("analyst_notes", ""))[:1000]),
            StatementParameterListItem(name="fb", value=str(int(fb)) if fb is not None else None, type="INT"),
            StatementParameterListItem(name="cts", value=str(record["created_at"])),
            StatementParameterListItem(name="uts", value=str(record["updated_at"])),
        ]
        res = w.statement_execution.execute_statement(
            warehouse_id=warehouse_id,
            statement=(
                "INSERT INTO IDENTIFIER(:tbl) "
                "(case_id, transaction_id, customer_id, ml_fraud_probability, rule_risk_score, "
                "triggered_rule_ids, system_decision, analyst_disposition, analyst_id, analyst_notes, "
                "feedback_label, created_at, updated_at) "
                "VALUES (:case_id, :tid, :cid, :ml_p, :rscore, :rids, :sdec, :disp, :aid, :notes, :fb, :cts, :uts)"
            ),
            parameters=params,
            wait_timeout="10s",
        )
        state = str(getattr(getattr(res, "status", None), "state", ""))
        if state.endswith("FAILED"):
            return str(getattr(getattr(res.status, "error", None), "message", "INSERT failed"))[:220]
        return None
    except Exception as e:
        return str(e)[:220]


# ---------------------------------------------------------------------------
# Session State & Core Scoring Pipeline
# ---------------------------------------------------------------------------
st.session_state.setdefault("feed", [])
st.session_state.setdefault("case_dispositions", [])
st.session_state.setdefault("streaming_active", False)


def score_transaction_event(
    incoming_txn: Dict[str, Any],
    profile: pd.Series,
    mode: str,
    rule_config: List[Dict[str, Any]],
    host: str,
    token: str,
    endpoint_name: str,
    warehouse_id: str,
    allow_local_fallback: bool = False,
) -> Dict[str, Any]:
    now_dt = now_ist()
    ts_str = now_dt.strftime("%Y-%m-%dT%H:%M:%S")
    txn_id = f"TXN-{now_dt.strftime('%H%M%S')}-{uuid.uuid4().hex[:4].upper()}"
    inc = {**incoming_txn, "transaction_id": txn_id, "customer_id": str(profile["customer_id"]), "transaction_timestamp": ts_str}

    f49 = combine_transaction_with_lakebase_profile(incoming_txn=inc, lakebase_profile=profile.to_dict())
    rule_eval = evaluate_fraud_rules(f49, rule_config=rule_config)

    endpoint_err = None
    _lookup_exclude = set(ENTITY_ID_FEATURES) | set(ff.ROLLING_FEATURE_COLUMNS) | {
        "account_age_days", "customer_avg_balance", "customer_risk_score", "customer_home_state"
    }
    endpoint_req = {"customer_id": inc["customer_id"], "transaction_timestamp": ts_str, **{k: v for k, v in f49.items() if k not in _lookup_exclude}}
    if mode == "Databricks Live Serving Endpoint":
        ml_prob, ml_verdict, lat_ms, endpoint_err = call_serving_endpoint(host, token, endpoint_name, endpoint_req)
        if endpoint_err is None:
            scored_via = f"Endpoint ({endpoint_name})"
            comb = combine_ml_and_rule_decision(ml_prob, ml_verdict, rule_eval)
        elif allow_local_fallback:
            ml_prob = local_ml_risk_score(f49)
            ml_verdict = classify_probability(ml_prob)
            scored_via = "Local Fallback (Endpoint Error)"
            comb = combine_ml_and_rule_decision(ml_prob, ml_verdict, rule_eval)
        else:
            ml_prob, ml_verdict = None, "ENDPOINT_ERROR"
            scored_via = f"Endpoint Offline ({endpoint_name})"
            comb = {"ml_decision": "ENDPOINT_ERROR", "rule_decision": rule_eval["rule_decision"],
                    "rule_risk_band": rule_eval["rule_risk_band"], "rule_risk_score": rule_eval["rule_risk_score"],
                    "final_verdict": "ENDPOINT_ERROR", "final_decision": "ENDPOINT_ERROR"}
    else:
        t0 = time.perf_counter()
        ml_prob = local_ml_risk_score(f49)
        ml_verdict = classify_probability(ml_prob)
        lat_ms = (time.perf_counter() - t0) * 1000.0 + float(np.random.uniform(14.0, 28.0))
        scored_via = "Local Demo Scorer + FR001–FR015"
        comb = combine_ml_and_rule_decision(ml_prob, ml_verdict, rule_eval)

    ev = {
        "txn_id": txn_id,
        "timestamp": now_dt.strftime("%Y-%m-%d %H:%M:%S IST"),
        "ts_str": ts_str,
        "customer_id": inc["customer_id"],
        "customer_name": str(profile.get("customer_name", inc["customer_id"])),
        "transaction_amount": f49["transaction_amount"],
        "transaction_type": f49["transaction_type"],
        "transaction_channel": f49["transaction_channel"],
        "ml_fraud_prob": round(float(ml_prob), 4) if ml_prob is not None else None,
        "ml_verdict": ml_verdict,
        "rule_risk_score": rule_eval["rule_risk_score"],
        "rule_risk_band": rule_eval["rule_risk_band"],
        "rule_decision": rule_eval["rule_decision"],
        "triggered_rule_ids": rule_eval["triggered_rule_ids"],
        "triggered_rule_summary": rule_eval["triggered_rule_summary"],
        "rules_triggered": rule_eval["rules_triggered"],
        "final_decision": comb["final_decision"],
        "final_verdict": comb["final_verdict"],
        "scored_via": scored_via,
        "latency_ms": round(lat_ms, 1),
        "endpoint_error": endpoint_err,
        "endpoint_request": endpoint_req,
        "model_name": endpoint_name,
        "model_alias": os.getenv("ACTIVE_MODEL_ALIAS", "champion"),
        "features_49": f49,
        "rule_details": rule_eval,
        "online_snapshot": profile.to_dict(),
    }
    st.session_state.feed.insert(0, ev)
    st.session_state.feed = st.session_state.feed[:100]

    if mode == "Databricks Live Serving Endpoint":
        persist_audit_to_delta(ev, host, token, warehouse_id)
        if shadow_endpoint_name:
            run_shadow_ab_async(ev, shadow_endpoint_name, endpoint_name, host, token, warehouse_id)
    return ev


def render_decision_card(ev: Dict[str, Any], title: str = "Fraud Investigation Result") -> None:
    rd = ev["rule_details"]
    score = int(rd["rule_risk_score"])
    bar_col = "#ef4444" if score >= 75 else "#f59e0b" if score >= 50 else "#38bdf8" if score >= 25 else "#10b981"
    prob_txt = f"{ev['ml_fraud_prob']:.1%}" if ev["ml_fraud_prob"] is not None else "Offline"
    trig_txt = ", ".join(ev["triggered_rule_ids"]) if ev["triggered_rule_ids"] else "NONE"
    cells = "".join([
        kv_html("Transaction ID", esc(ev["txn_id"])),
        kv_html("Amount", esc(f"₹{ev['transaction_amount']:,.0f}")),
        kv_html("ML Probability", f"{esc(prob_txt)} ({esc(ev['ml_verdict'])})"),
        kv_html("Rule Risk Score", f'{score} / 100 · {badge_html(rd["rule_risk_band"])}'
                f'<div class="fd-meter"><div class="fd-meter-fill" style="width:{score}%;background:{bar_col};"></div></div>'),
        kv_html("Triggered Rules", esc(trig_txt)),
        kv_html("Final Decision", badge_html(ev["final_decision"])),
        kv_html("Channel / MCC", esc(f"{ev['transaction_type']}/{ev['transaction_channel']} · {ev['features_49']['merchant_category_code']}")),
        kv_html("Latency", esc(f"{ev['latency_ms']} ms")),
    ])
    st.markdown(
        f'<div class="fd-panel" style="border-left:4px solid {bar_col};">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">'
        f'<div><div style="font-size:.7rem;text-transform:uppercase;color:#93c5fd;font-weight:700;">{esc(title)}</div>'
        f'<div style="font-size:1.05rem;font-weight:750;color:#f8fafc;">{esc(ev["customer_name"])} ({esc(ev["customer_id"])}) · {esc(ev["timestamp"])}</div></div>'
        f'<div>{badge_html(ev["final_decision"])}</div></div>'
        f'<div class="fd-kv-grid">{cells}</div>'
        f'<div style="margin-top:8px;font-size:.78rem;color:#cfe0f7;"><b>Action guidance:</b> {esc(rd["rule_action"])}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_rule_grid(rd: Dict[str, Any]) -> str:
    cards = []
    for r in rd["rule_results"]:
        cls = "on" if r["triggered"] else "off"
        pts_lbl = f"+{r['points']} pts" if r["triggered"] else f"OK ({r['weight']}w)"
        cards.append(
            f'<div class="fd-rule-card {cls}"><div class="fd-rule-top">'
            f'<span class="fd-rule-id">{esc(r["rule_id"])} · {esc(r["category"])}</span>'
            f'<span class="fd-rule-pts {cls}">{esc(pts_lbl)}</span></div>'
            f'<div class="fd-rule-name">{esc(r["rule_name"])}</div>'
            f'<div class="fd-rule-desc">{esc(r["reason"])}</div></div>'
        )
    return '<div class="fd-rule-grid">' + "".join(cards) + "</div>"


# ---------------------------------------------------------------------------
# Sidebar Control Center
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Control Center")
    running_in_apps = bool(os.getenv("DATABRICKS_APP_NAME") or os.getenv("DATABRICKS_HOST"))
    mode = st.radio(
        "Execution Mode",
        ["Local Demo Mode (CSV + FR001–FR015)", "Databricks Live Serving Endpoint"],
        index=1 if running_in_apps else 0,
    )
    db_host = os.getenv("DATABRICKS_HOST", "")
    db_token = os.getenv("DATABRICKS_TOKEN", "")
    endpoint_name = os.getenv("SERVING_ENDPOINT_NAME", "fraud_detection_endpoint_pit")
    shadow_endpoint_name = os.getenv("SHADOW_ENDPOINT_NAME", "")
    sql_warehouse_id = os.getenv("DATABRICKS_WAREHOUSE_ID", "")
    allow_local_fallback = False
    allow_csv_fallback = False

    if mode == "Databricks Live Serving Endpoint":
        endpoint_name = st.text_input("Serving Endpoint (Champion)", value=endpoint_name)
        shadow_endpoint_name = st.text_input("Shadow Endpoint (Challenger, 0-impact)", value=shadow_endpoint_name, help="Optional: silently mirrors requests to Challenger and logs to ab_test_realtime_logs. Users always receive Champion.")
        allow_local_fallback = st.checkbox("Fallback to local scorer if endpoint fails", value=False)
        allow_csv_fallback = st.checkbox("Fallback to CSV if Lakebase unreachable", value=False)
        with st.expander("Optional Auth / Warehouse", expanded=False):
            db_host = st.text_input("Workspace URL", value=db_host)
            db_token = st.text_input("PAT Token", value=db_token, type="password")
            sql_warehouse_id = st.text_input("SQL Warehouse ID", value=sql_warehouse_id)

    strict_live = mode == "Databricks Live Serving Endpoint"
    offline_df, online_df, rule_config, data_src_desc, load_err = load_data(
        strict_live, allow_csv_fallback, db_host, db_token, sql_warehouse_id
    )
    st.caption(f"Source: `{data_src_desc}` ({len(online_df):,} customers)")
    st.caption(f"Active Rules: `{sum(1 for r in rule_config if r.get('enabled', True))}/15` (FR001–FR015)")

    st.divider()
    st.subheader("🎯 Demo Scenario Batch")
    if st.button("🚀 Simulate All 7 Fraud Scenarios", use_container_width=True, type="primary", disabled=online_df.empty):
        with st.spinner("Scoring 7 banking fraud scenarios..."):
            for sname, overrides in SCENARIO_PRESETS.items():
                if sname == "Custom":
                    continue
                prof_row = online_df.sample(1).iloc[0]
                home = str(prof_row.get("customer_home_state", "Maharashtra"))
                alt_st = "Delhi" if home != "Delhi" else "Karnataka"
                tt = overrides.get("transaction_type", "UPI")
                inc = {
                    **overrides,
                    "transaction_channel": VALID_CHANNELS.get(tt, ["Mobile"])[0],
                    "transaction_origin_state": alt_st if overrides.get("geo_distance_km", 0) > 0 else home,
                }
                score_transaction_event(inc, prof_row, mode, rule_config, db_host, db_token, endpoint_name, sql_warehouse_id, allow_local_fallback)

    c_s1, c_s2 = st.columns(2)
    if c_s1.button("Clear Feed", use_container_width=True):
        st.session_state.feed = []
        st.session_state.streaming_active = False
    if c_s2.button("Refresh Cache", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

# ---------------------------------------------------------------------------
# Header & Error Handling
# ---------------------------------------------------------------------------
dot_cls = "live" if strict_live else "demo"
st.markdown(
    f'<div class="fd-header"><div class="fd-header-top"><div>'
    f'<div class="fd-title">🛡️ Real-Time Banking Fraud Detection SOC</div>'
    f'<div class="fd-tagline">49-Feature Schema · Weighted FR001–FR015 Rule Engine (0–100) · ML Model Serving · Lakebase · AI Fraud Copilot</div></div>'
    f'<div><span class="fd-pill"><span class="fd-dot {dot_cls}"></span>{esc("Live Databricks" if strict_live else "Local Demo")}</span>'
    f'<span class="fd-pill">{len(online_df):,} customers</span>'
    f'<span class="fd-pill">15 combined rules</span></div></div></div>',
    unsafe_allow_html=True,
)

if load_err:
    st.error(f"🚫 Lakebase unreachable in strict live mode: `{load_err}`")
    st.stop()

if not strict_live:
    st.info("ℹ️ **Local Demo Mode**: Scoring uses the local demo formula + full **FR001–FR015 rule engine** on `india_banking_fraud_realistic_5000.csv`.")

kpi_slot = st.container()

# ---------------------------------------------------------------------------
# Real-Time 49-Feature Transaction Simulator
# ---------------------------------------------------------------------------
with st.expander("🧪 Send Real-Time Transaction (49-Feature Simulator + Scenario Presets)", expanded=len(st.session_state.feed) == 0):
    top_c1, top_c2, top_c3 = st.columns([1.2, 1.3, 2.2])
    cust_ids = online_df["customer_id"].tolist()
    def_idx = cust_ids.index("CUST00061") if "CUST00061" in cust_ids else 0
    selected_cid = top_c1.selectbox("Customer ID (Lakebase Key)", cust_ids, index=def_idx)
    preset_name = top_c2.selectbox("Load Fraud Scenario Preset", list(SCENARIO_PRESETS.keys()))
    preset = SCENARIO_PRESETS[preset_name]
    prof = online_df[online_df["customer_id"] == selected_cid].iloc[0]

    chips = [
        ("Account Age", f"{int(float(prof.get('account_age_days', 0))):,}d"),
        ("30d Avg", f"₹{float(prof.get('customer_avg_amount_30d', 0)):,.0f}"),
        ("Balance", f"₹{float(prof.get('customer_avg_balance', 0)):,.0f}"),
        ("Home State", str(prof.get("customer_home_state", "Maharashtra"))),
        ("Cust Risk", f"{float(prof.get('customer_risk_score', 0)):.2f}"),
    ]
    top_c3.markdown(
        '<div style="padding-top:20px;">' + "".join(f'<span class="fd-chip">{esc(k)} <b>{esc(v)}</b></span>' for k, v in chips) + "</div>",
        unsafe_allow_html=True,
    )

    sim_t1, sim_t2, sim_t3, sim_t4 = st.tabs(["A. Payment", "C. Beneficiary", "D. Device & SIM", "E/F/G. IP, Auth & Velocity"])
    home_st = str(prof.get("customer_home_state", "Maharashtra"))
    default_orig = ("Delhi" if home_st != "Delhi" else "Karnataka") if preset.get("geo_distance_km", 0) > 0 else home_st

    with sim_t1:
        p1, p2, p3, p4, p5, p6 = st.columns(6)
        txn_amt = p1.number_input("Amount (₹)", 50.0, 5000000.0, float(preset.get("transaction_amount", 25000.0)), 1000.0)
        tt_def = preset.get("transaction_type", "IMPS")
        txn_type = p2.selectbox("Payment Rail", TRANSACTION_TYPES, index=TRANSACTION_TYPES.index(tt_def) if tt_def in TRANSACTION_TYPES else 0)
        txn_channel = p3.selectbox("Channel", VALID_CHANNELS.get(txn_type, ["Mobile"]))
        mcc_def = preset.get("merchant_category_code", "P2P_TRANSFER")
        mcc = p4.selectbox("MCC", MCC_CATEGORIES, index=MCC_CATEGORIES.index(mcc_def) if mcc_def in MCC_CATEGORIES else 0)
        st_def = preset.get("transaction_status", "APPROVED")
        txn_status = p5.selectbox("Status", TXN_STATUSES, index=TXN_STATUSES.index(st_def) if st_def in TXN_STATUSES else 0)
        dormant_days = p6.number_input("Dormant Days", 0.0, 1000.0, float(preset.get("account_dormant_days", 0.0)), 10.0)

    with sim_t2:
        b1, b2, b3, b4, b5 = st.columns(5)
        ben_new = int(b1.checkbox("New Beneficiary", value=bool(preset.get("beneficiary_new_flag", 0))))
        ben_age = b2.number_input("Beneficiary Age (d)", 0, 3000, int(preset.get("beneficiary_age_days", 120)))
        ben_risk = b3.slider("Beneficiary Risk Score", 0.0, 1.0, float(preset.get("beneficiary_risk_score", 0.05)), 0.05)
        ben_uniq = b4.number_input("Unique Senders", 1, 50, int(preset.get("beneficiary_unique_customer_count", 1)))
        ben_fraud = int(b5.checkbox("Confirmed Fraud Report", value=bool(preset.get("beneficiary_fraud_report_flag", 0))))

    with sim_t3:
        d1, d2, d3, d4, d5 = st.columns(5)
        new_dev = int(d1.checkbox("New Device", value=bool(preset.get("new_device_flag", 0))))
        dev_age = d2.number_input("Device Age (d)", 0, 2000, int(preset.get("device_age_days", 400)))
        sim_chg = int(d3.checkbox("SIM Changed (7d)", value=bool(preset.get("sim_change_last_7d_flag", 0))))
        dev_rooted = int(d4.checkbox("Rooted / Compromised", value=bool(preset.get("device_rooted_flag", 0))))
        dev_cust_cnt = d5.number_input("Customers on Device", 1, 20, int(preset.get("device_customer_count", 1)))

    with sim_t4:
        e1, e2, e3, e4, e5, e6 = st.columns(6)
        orig_state = e1.selectbox("Origin State", STATES, index=STATES.index(default_orig) if default_orig in STATES else 0)
        ip_risk = e2.slider("IP Risk Score", 0.0, 1.0, float(preset.get("ip_reputation_risk_score", 0.05)), 0.05)
        vpn = int(e3.checkbox("VPN / Proxy", value=bool(preset.get("vpn_proxy_flag", 0))))
        geo_vel = e4.number_input("Geo Velocity (km/h)", 0.0, 5000.0, float(preset.get("geo_velocity_kmph", 0.0)), 100.0)
        pw_reset = int(e5.checkbox("Password Reset (24h)", value=bool(preset.get("password_reset_last_24h_flag", 0))))
        acct_chg = int(e6.checkbox("Access Change Flag", value=bool(preset.get("account_access_change_flag", sim_chg))))
        f1, f2, f3, f4, f5, f6 = st.columns(6)
        fail_login = f1.number_input("Failed Login (1h)", 0, 20, int(preset.get("failed_login_attempts_1h", 0)))
        fail_otp = f2.number_input("Failed OTP (1h)", 0, 20, int(preset.get("failed_otp_attempts_1h", 0)))
        fail_pin = f3.number_input("Failed PIN (1h)", 0, 20, int(preset.get("failed_pin_attempts_1h", 0)))
        cnt_5m = f4.number_input("Txns in 5m", 1, 50, int(preset.get("txn_count_5m", 1)))
        uniq_ben_1h = f5.number_input("Unique Benef. (1h)", 1, 30, int(preset.get("unique_beneficiaries_1h", 1)))
        decl_1h = f6.number_input("Declined Txns (1h)", 0, 20, int(preset.get("declined_txn_count_1h", 0)))

    if st.button("🚀 Score Transaction (ML + FR001–FR015 Rules)", type="primary"):
        incoming = {
            "transaction_amount": txn_amt, "transaction_type": txn_type, "transaction_channel": txn_channel,
            "merchant_category_code": mcc, "transaction_status": txn_status, "account_dormant_days": dormant_days,
            "beneficiary_new_flag": ben_new, "beneficiary_age_days": ben_age, "beneficiary_risk_score": ben_risk,
            "beneficiary_unique_customer_count": ben_uniq, "beneficiary_fraud_report_flag": ben_fraud,
            "beneficiary_txn_count_24h": int(preset.get("beneficiary_txn_count_24h", 0)),
            "beneficiary_amount_sum_24h": float(preset.get("beneficiary_amount_sum_24h", 0.0)),
            "new_device_flag": new_dev, "device_age_days": dev_age, "device_customer_count": dev_cust_cnt,
            "sim_change_last_7d_flag": sim_chg, "device_rooted_flag": dev_rooted,
            "transaction_origin_state": orig_state, "ip_reputation_risk_score": ip_risk, "vpn_proxy_flag": vpn,
            "geo_distance_km": float(preset.get("geo_distance_km", ff.distance_between_states_km(home_st, orig_state))),
            "geo_velocity_kmph": geo_vel, "password_reset_last_24h_flag": pw_reset, "account_access_change_flag": acct_chg,
            "failed_login_attempts_1h": fail_login, "failed_otp_attempts_1h": fail_otp, "failed_pin_attempts_1h": fail_pin,
            "mfa_success_flag": int(preset.get("mfa_success_flag", 1)),
            "txn_count_5m": cnt_5m, "txn_count_1h": max(cnt_5m, int(preset.get("txn_count_1h", cnt_5m))),
            "amount_sum_5m": txn_amt * (cnt_5m if cnt_5m >= 3 else 1), "amount_sum_1h": txn_amt * max(cnt_5m, 1),
            "unique_beneficiaries_1h": uniq_ben_1h, "declined_txn_count_1h": decl_1h,
        }
        ev = score_transaction_event(incoming, prof, mode, rule_config, db_host, db_token, endpoint_name, sql_warehouse_id, allow_local_fallback)
        render_decision_card(ev, title="Latest Decision")

# ---------------------------------------------------------------------------
# KPI Summary Row
# ---------------------------------------------------------------------------
feed = st.session_state.feed
n_total = len(feed)
n_crit = sum(1 for e in feed if e["rule_risk_band"] == "CRITICAL" or e["final_verdict"] == "FRAUD")
n_high_med = sum(1 for e in feed if e["rule_risk_band"] in ("HIGH", "MEDIUM") and e["final_verdict"] != "FRAUD")
n_low = sum(1 for e in feed if e["final_verdict"] == "LEGITIMATE")
avg_rule = round(float(np.mean([e["rule_risk_score"] for e in feed])), 1) if feed else 0.0
avg_lat = round(float(np.mean([e["latency_ms"] for e in feed])), 1) if feed else 0.0

with kpi_slot:
    k1, k2, k3, k4, k5 = st.columns(5, gap="small")
    k1.markdown(kpi_html("Total Scored", f"{n_total:,}", f"{len({e['customer_id'] for e in feed})} customers", "#60a5fa"), unsafe_allow_html=True)
    k2.markdown(kpi_html("Critical / Fraud", f"{n_crit:,}", "Hold or block", "#ef4444", "#f87171"), unsafe_allow_html=True)
    k3.markdown(kpi_html("Review / Monitor", f"{n_high_med:,}", "Step-up auth", "#f59e0b", "#fbbf24"), unsafe_allow_html=True)
    k4.markdown(kpi_html("Avg Rule Score", f"{avg_rule} / 100", "Capped FR001–FR015", "#38bdf8"), unsafe_allow_html=True)
    k5.markdown(kpi_html("Avg Latency", f"{avg_lat} ms", "ML + rule engine", "#10b981", "#34d399"), unsafe_allow_html=True)

st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Feed, Charts & FR001-FR015 Inspector
# ---------------------------------------------------------------------------
if not feed:
    st.info("Click **🚀 Simulate All 7 Fraud Scenarios** in the sidebar or **🚀 Score Transaction** above to see live ML + FR001–FR015 investigations.")
else:
    if alt is not None:
        ch1, ch2 = st.columns(2, gap="medium")
        with ch1:
            cdf = pd.DataFrame([{"txn": e["txn_id"][-4:], "ML Prob %": round((e["ml_fraud_prob"] or 0.0) * 100, 1),
                                 "Rule Score": e["rule_risk_score"], "Decision": e["final_verdict"]} for e in reversed(feed)])
            chart_pts = alt.Chart(cdf).mark_circle(size=90).encode(
                x=alt.X("Rule Score:Q", scale=alt.Scale(domain=[0, 100]), title="Rule Risk Score (0–100)"),
                y=alt.Y("ML Prob %:Q", scale=alt.Scale(domain=[0, 100]), title="ML Fraud Probability (%)"),
                color=alt.Color("Decision:N", scale=alt.Scale(domain=["FRAUD", "SUSPICIOUS", "LEGITIMATE"], range=["#ef4444", "#f59e0b", "#10b981"])),
                tooltip=["txn", "Rule Score", "ML Prob %", "Decision"],
            ).properties(height=220, title="ML Probability vs FR001–FR015 Rule Score")
            st.altair_chart(chart_pts, use_container_width=True)
        with ch2:
            cnt = Counter(rid for e in feed for rid in e["triggered_rule_ids"])
            if cnt:
                rdf = pd.DataFrame([{"Rule": k, "Hits": v} for k, v in cnt.most_common(12)])
                chart_r = alt.Chart(rdf).mark_bar(color="#3b82f6", cornerRadiusEnd=4).encode(
                    x="Hits:Q", y=alt.Y("Rule:N", sort="-x"), tooltip=["Rule", "Hits"]
                ).properties(height=220, title="Top Triggered Fraud Rules")
                st.altair_chart(chart_r, use_container_width=True)
            else:
                st.caption("No FR rules triggered yet in this session.")

    left, right = st.columns([1.25, 1.05], gap="large")
    with left:
        st.subheader("📡 Live Transaction Stream")
        feed_df = pd.DataFrame([{
            "Time (IST)": e["timestamp"],
            "Txn ID": e["txn_id"],
            "Customer": e["customer_id"],
            "Amount (₹)": f"{e['transaction_amount']:,.0f}",
            "ML Prob": f"{e['ml_fraud_prob']:.1%}" if e["ml_fraud_prob"] is not None else "Offline",
            "Rule Score": f"{e['rule_risk_score']}/100 ({e['rule_risk_band']})",
            "Triggered Rules": ", ".join(e["triggered_rule_ids"]) or "NONE",
            "Final Decision": e["final_decision"],
        } for e in feed])
        st.dataframe(feed_df, use_container_width=True, height=480, hide_index=True)

    with right:
        st.subheader("🔍 Latest Investigation Breakdown")
        latest = feed[0]
        render_decision_card(latest, title="Selected Transaction")
        t_rules, t_prof, t_hist, t_case, t_json = st.tabs([
            "📏 FR001–FR015 Rules",
            "⚡ Risk & Profile",
            "📦 Offline History",
            "🗂️ Case Disposition",
            "🧾 49-Feature Payload",
        ])
        with t_rules:
            st.markdown(render_rule_grid(latest["rule_details"]), unsafe_allow_html=True)
        with t_prof:
            f49 = latest["features_49"]
            st.markdown(
                '<div class="fd-kv-grid">' + "".join([
                    kv_html("Customer Risk", f"{f49['customer_risk_score']:.2f}"),
                    kv_html("Beneficiary Risk", f"{f49['beneficiary_risk_score']:.2f} (report={f49['beneficiary_fraud_report_flag']})"),
                    kv_html("Unique Senders", str(f49["beneficiary_unique_customer_count"])),
                    kv_html("Device Age / New", f"{f49['device_age_days']}d / {f49['new_device_flag']}"),
                    kv_html("SIM Changed (7d)", str(f49["sim_change_last_7d_flag"])),
                    kv_html("IP Risk / VPN", f"{f49['ip_reputation_risk_score']:.2f} / {f49['vpn_proxy_flag']}"),
                    kv_html("Geo Dist / Speed", f"{f49['geo_distance_km']:,.0f} km / {f49['geo_velocity_kmph']:,.0f} km/h"),
                    kv_html("Auth Fails (1h)", f"L:{f49['failed_login_attempts_1h']} O:{f49['failed_otp_attempts_1h']} P:{f49['failed_pin_attempts_1h']}"),
                ]) + "</div>",
                unsafe_allow_html=True,
            )
        with t_hist:
            cust_h = offline_df[offline_df["customer_id"] == latest["customer_id"]].sort_values("transaction_timestamp", ascending=False)
            show_cols = [c for c in ["transaction_timestamp", "transaction_amount", "transaction_type", "merchant_category_code", "transaction_origin_state", "beneficiary_risk_score", "new_device_flag", "is_fraud"] if c in cust_h.columns]
            st.dataframe(cust_h[show_cols].head(10), use_container_width=True, hide_index=True)
        with t_case:
            st.caption("Human-in-the-loop analyst review (saved to `fraud_case_dispositions` in Live Mode; `feedback_label` is used only for future retraining/calibration).")
            default_analyst = "analyst@bank.demo"
            try:
                hdrs = st.context.headers
                default_analyst = hdrs.get("X-Forwarded-Email") or hdrs.get("X-Forwarded-User") or default_analyst
            except Exception:
                pass
            c_disp = st.selectbox(
                "Analyst Disposition",
                list(CASE_DISPOSITIONS.keys()),
                key=f"disp_sel_{latest['txn_id']}",
            )
            c_analyst = st.text_input("Analyst ID / Email", value=str(default_analyst), key=f"disp_aid_{latest['txn_id']}")
            c_notes = st.text_area(
                "Investigation Notes",
                placeholder="e.g., Called customer — confirmed SIM swap phishing attempt / verified genuine travel purchase.",
                key=f"disp_notes_{latest['txn_id']}",
                height=90,
            )
            if st.button("💾 Save Case Disposition", type="primary", key=f"disp_save_{latest['txn_id']}"):
                ts_now = now_ist().isoformat()
                case_rec = {
                    "case_id": f"CASE-{uuid.uuid4().hex[:8].upper()}",
                    "transaction_id": latest["txn_id"],
                    "customer_id": latest["customer_id"],
                    "ml_fraud_probability": latest["ml_fraud_prob"],
                    "rule_risk_score": int(latest["rule_risk_score"]),
                    "triggered_rule_ids": latest["triggered_rule_summary"],
                    "system_decision": latest["final_decision"],
                    "analyst_disposition": c_disp,
                    "analyst_id": c_analyst.strip() or default_analyst,
                    "analyst_notes": c_notes.strip(),
                    "feedback_label": CASE_DISPOSITIONS[c_disp],
                    "created_at": ts_now,
                    "updated_at": ts_now,
                }
                st.session_state.case_dispositions.insert(0, case_rec)
                if strict_live:
                    err = persist_case_disposition(case_rec, db_host, db_token, sql_warehouse_id)
                    if err:
                        st.warning(f"Saved locally, but Delta write returned: `{err}`")
                    else:
                        st.success(f"Saved `{case_rec['case_id']}` → `fraud_case_dispositions` (feedback_label={case_rec['feedback_label']}).")
                else:
                    st.success(f"Saved `{case_rec['case_id']}` locally (Local Demo Mode; feedback_label={case_rec['feedback_label']}).")

        with t_json:
            st.code(json.dumps(latest["features_49"], indent=2, default=str), language="json")

    if st.session_state.case_dispositions:
        st.divider()
        st.subheader("🗂️ Analyst Case Disposition Log (Feedback Loop for Retraining)")
        disp_df = pd.DataFrame(st.session_state.case_dispositions)
        dc1, dc2, dc3, dc4 = st.columns(4)
        dc1.metric("Total Dispositions", len(disp_df))
        dc2.metric("Confirmed Fraud / STR", int(disp_df["analyst_disposition"].isin(["CONFIRMED_FRAUD", "ESCALATED_STR"]).sum()))
        dc3.metric("False Positives / Genuine", int(disp_df["analyst_disposition"].isin(["FALSE_POSITIVE", "GENUINE_AFTER_STEP_UP"]).sum()))
        dc4.metric("Under Investigation", int((disp_df["analyst_disposition"] == "UNDER_INVESTIGATION").sum()))
        st.dataframe(
            disp_df[["case_id", "transaction_id", "customer_id", "rule_risk_score", "system_decision", "analyst_disposition", "feedback_label", "analyst_id", "analyst_notes", "updated_at"]],
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# MLOps Showcase Dashboard: Data Drift, Model Drift, Shadow A/B & Promotions
# ---------------------------------------------------------------------------
def _demo_mlops_frames() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sample showcase frames used ONLY when previewing before live NB17-NB20 tables exist."""
    ts_now = now_ist().strftime("%Y-%m-%d %H:%M:%S")
    ddf = pd.DataFrame([
        {"run_id": "DDRIFT-PREVIEW", "run_ts": ts_now, "feature_name": "transaction_amount", "feature_type": "numerical", "primary_metric_name": "PSI", "primary_metric_value": 0.24, "secondary_stat_name": "KS", "secondary_stat_value": 0.19, "baseline_mean": 18500.0, "current_mean": 29400.0, "null_rate_delta": 0.0, "drift_status": "CRITICAL"},
        {"run_id": "DDRIFT-PREVIEW", "run_ts": ts_now, "feature_name": "beneficiary_risk_score", "feature_type": "numerical", "primary_metric_name": "PSI", "primary_metric_value": 0.22, "secondary_stat_name": "KS", "secondary_stat_value": 0.17, "baseline_mean": 0.18, "current_mean": 0.31, "null_rate_delta": 0.0, "drift_status": "CRITICAL"},
        {"run_id": "DDRIFT-PREVIEW", "run_ts": ts_now, "feature_name": "ip_reputation_risk_score", "feature_type": "numerical", "primary_metric_name": "PSI", "primary_metric_value": 0.21, "secondary_stat_name": "KS", "secondary_stat_value": 0.15, "baseline_mean": 0.14, "current_mean": 0.25, "null_rate_delta": 0.002, "drift_status": "CRITICAL"},
        {"run_id": "DDRIFT-PREVIEW", "run_ts": ts_now, "feature_name": "txn_count_5m", "feature_type": "numerical", "primary_metric_name": "PSI", "primary_metric_value": 0.16, "secondary_stat_name": "KS", "secondary_stat_value": 0.12, "baseline_mean": 1.3, "current_mean": 2.1, "null_rate_delta": 0.0, "drift_status": "WARNING"},
        {"run_id": "DDRIFT-PREVIEW", "run_ts": ts_now, "feature_name": "merchant_category_code", "feature_type": "categorical", "primary_metric_name": "JS_DIVERGENCE", "primary_metric_value": 0.14, "secondary_stat_name": "CHI2", "secondary_stat_value": 28.4, "baseline_mean": None, "current_mean": None, "null_rate_delta": 0.0, "drift_status": "WARNING"},
        {"run_id": "DDRIFT-PREVIEW", "run_ts": ts_now, "feature_name": "device_behavior_deviation", "feature_type": "numerical", "primary_metric_name": "PSI", "primary_metric_value": 0.11, "secondary_stat_name": "KS", "secondary_stat_value": 0.09, "baseline_mean": 0.22, "current_mean": 0.29, "null_rate_delta": 0.0, "drift_status": "WARNING"},
        {"run_id": "DDRIFT-PREVIEW", "run_ts": ts_now, "feature_name": "geo_distance_km", "feature_type": "numerical", "primary_metric_name": "PSI", "primary_metric_value": 0.08, "secondary_stat_name": "KS", "secondary_stat_value": 0.06, "baseline_mean": 110.0, "current_mean": 135.0, "null_rate_delta": 0.0, "drift_status": "STABLE"},
        {"run_id": "DDRIFT-PREVIEW", "run_ts": ts_now, "feature_name": "transaction_type", "feature_type": "categorical", "primary_metric_name": "JS_DIVERGENCE", "primary_metric_value": 0.05, "secondary_stat_name": "CHI2", "secondary_stat_value": 7.2, "baseline_mean": None, "current_mean": None, "null_rate_delta": 0.0, "drift_status": "STABLE"},
        {"run_id": "DDRIFT-PREVIEW", "run_ts": ts_now, "feature_name": "account_age_days", "feature_type": "numerical", "primary_metric_name": "PSI", "primary_metric_value": 0.03, "secondary_stat_name": "KS", "secondary_stat_value": 0.02, "baseline_mean": 820.0, "current_mean": 810.0, "null_rate_delta": 0.0, "drift_status": "STABLE"},
    ])
    mdf = pd.DataFrame([
        {"run_id": "MDRIFT-PREVIEW", "run_ts": ts_now, "scope": "batch_oot", "metric_name": "pr_auc", "baseline_value": 0.88, "metric_value": 0.81, "delta_value": -0.07, "drift_status": "CRITICAL"},
        {"run_id": "MDRIFT-PREVIEW", "run_ts": ts_now, "scope": "batch_oot", "metric_name": "roc_auc", "baseline_value": 0.96, "metric_value": 0.92, "delta_value": -0.04, "drift_status": "WARNING"},
        {"run_id": "MDRIFT-PREVIEW", "run_ts": ts_now, "scope": "batch_oot", "metric_name": "recall", "baseline_value": 0.84, "metric_value": 0.77, "delta_value": -0.07, "drift_status": "CRITICAL"},
        {"run_id": "MDRIFT-PREVIEW", "run_ts": ts_now, "scope": "batch_oot", "metric_name": "precision", "baseline_value": 0.79, "metric_value": 0.75, "delta_value": -0.04, "drift_status": "WARNING"},
        {"run_id": "MDRIFT-PREVIEW", "run_ts": ts_now, "scope": "batch_oot", "metric_name": "f1", "baseline_value": 0.81, "metric_value": 0.76, "delta_value": -0.05, "drift_status": "WARNING"},
        {"run_id": "MDRIFT-PREVIEW", "run_ts": ts_now, "scope": "batch_oot", "metric_name": "score_psi", "baseline_value": 0.0, "metric_value": 0.23, "delta_value": 0.23, "drift_status": "CRITICAL"},
        {"run_id": "MDRIFT-PREVIEW", "run_ts": ts_now, "scope": "realtime", "metric_name": "score_psi", "baseline_value": 0.0, "metric_value": 0.18, "delta_value": 0.18, "drift_status": "WARNING"},
    ])
    abdf = pd.DataFrame([{
        "ab_run_id": "AB-PREVIEW", "eval_ts": ts_now,
        "champion_version": "2", "challenger_version": "3", "oot_rows": 1000,
        "champ_pr_auc": 0.812, "chall_pr_auc": 0.869, "delta_pr_auc": 0.057,
        "delta_pr_auc_ci95_lo": 0.024, "delta_pr_auc_ci95_hi": 0.091,
        "champ_roc_auc": 0.924, "chall_roc_auc": 0.958,
        "champ_recall": 0.771, "chall_recall": 0.842,
        "champ_precision": 0.754, "chall_precision": 0.789,
        "champ_f1": 0.762, "chall_f1": 0.815,
        "mcnemar_p_value": 0.0042, "shadow_samples": 140,
        "shadow_error_rate": 0.0, "shadow_latency_ratio": 1.04,
        "shadow_agreement_rate": 0.935, "challenger_wins": True,
        "verdict_reason": "ALL_GATES_PASSED",
    }])
    rng = np.random.default_rng(7)
    base_p = np.clip(rng.beta(1.2, 6.0, 60), 0.01, 0.99)
    chall_p = np.clip(base_p + rng.normal(0.02, 0.06, 60), 0.01, 0.99)
    shdf = pd.DataFrame({
        "transaction_id": [f"SH-{i:04d}" for i in range(1, 61)],
        "ts_ist": [ts_now] * 60,
        "customer_id": [f"CUST{100 + i:05d}" for i in range(60)],
        "champion_prob": np.round(base_p, 4),
        "challenger_prob": np.round(chall_p, 4),
        "champion_latency_ms": np.round(rng.uniform(42, 78, 60), 1),
        "challenger_latency_ms": np.round(rng.uniform(44, 82, 60), 1),
        "agreement": (np.abs(base_p - chall_p) < 0.15).astype(int),
        "shadow_error": [""] * 60,
    })
    pdf = pd.DataFrame([
        {"promo_id": "PROMO-PREVIEW2", "promo_ts": ts_now, "source_challenger_version": "3", "previous_champion_version": "2", "new_champion_version": "3", "ab_run_id": "AB-PREVIEW", "approved_by": "manual-run-now-approval", "deploy_status": "SUCCESS", "rollback_performed": False, "smoke_test_latency_ms": 58.4},
        {"promo_id": "PROMO-PREVIEW1", "promo_ts": "2026-12-10 09:15:00", "source_challenger_version": "2", "previous_champion_version": "1", "new_champion_version": "2", "ab_run_id": "AB-001", "approved_by": "manual-run-now-approval", "deploy_status": "SUCCESS", "rollback_performed": False, "smoke_test_latency_ms": 61.2},
    ])
    return ddf, mdf, abdf, shdf, pdf


st.markdown('<div style="height:12px;"></div>', unsafe_allow_html=True)
with st.expander("📊 MLOps Showcase Dashboard — Data Drift, Model Drift, Shadow A/B & CI/CD Promotions", expanded=False):
    hdr_l, hdr_r = st.columns([3.0, 1.4])
    use_preview = hdr_r.toggle(
        "Show sample preview if tables empty",
        value=not strict_live,
        key="mlops_preview_toggle",
        help="Lets you showcase all Drift, Shadow A/B, and Promotion charts immediately in Demo Mode before NB17–NB20 run.",
    )

    ddf = mdf = abdf = shdf = pdf = None
    if strict_live:
        ddf, _ = _read_table_via_sql(os.getenv("DATA_DRIFT_TABLE", "workspace.default.data_drift_metrics"), 300, db_host, db_token, sql_warehouse_id)
        mdf, _ = _read_table_via_sql(os.getenv("MODEL_DRIFT_TABLE", "workspace.default.model_drift_metrics"), 300, db_host, db_token, sql_warehouse_id)
        abdf, _ = _read_table_via_sql(os.getenv("AB_SUMMARY_TABLE", "workspace.default.ab_test_summary"), 50, db_host, db_token, sql_warehouse_id)
        shdf, _ = _read_table_via_sql(os.getenv("SHADOW_AB_TABLE", "workspace.default.ab_test_realtime_logs"), 200, db_host, db_token, sql_warehouse_id)
        pdf, _ = _read_table_via_sql(os.getenv("PROMOTION_HISTORY_TABLE", "workspace.default.model_promotion_history"), 50, db_host, db_token, sql_warehouse_id)

    is_preview = False
    if use_preview and all(x is None or x.empty for x in (ddf, mdf, abdf, shdf, pdf)):
        ddf, mdf, abdf, shdf, pdf = _demo_mlops_frames()
        is_preview = True

    if is_preview:
        hdr_l.warning("👀 **Showcase Preview Mode** — displaying representative sample data. Turn off or switch to Live Mode after running `NB17`–`NB20`.")
    elif not strict_live:
        hdr_l.info("Toggle **Show sample preview** on the right or switch to **Live Mode** to view live Delta metrics.")
    else:
        hdr_l.caption("Connected to live Unity Catalog MLOps tables (`NB17`–`NB20`).")

    # Executive KPI row
    crit_cnt = int((ddf["drift_status"].astype(str) == "CRITICAL").sum()) if ddf is not None and not ddf.empty and "drift_status" in ddf.columns else 0
    warn_cnt = int((ddf["drift_status"].astype(str) == "WARNING").sum()) if ddf is not None and not ddf.empty and "drift_status" in ddf.columns else 0
    dd_lbl = "CRITICAL" if crit_cnt >= 3 else "WARNING" if (crit_cnt or warn_cnt) else "STABLE"
    dd_col = "#ef4444" if dd_lbl == "CRITICAL" else "#f59e0b" if dd_lbl == "WARNING" else "#10b981"

    score_psi_val = 0.0
    if mdf is not None and not mdf.empty and "metric_name" in mdf.columns:
        psi_rows = mdf[mdf["metric_name"] == "score_psi"]["metric_value"]
        if not psi_rows.empty:
            score_psi_val = float(pd.to_numeric(psi_rows, errors="coerce").max())

    ab_latest = abdf.sort_values("eval_ts", ascending=False).iloc[0] if (abdf is not None and not abdf.empty) else None
    ab_winner = "CHALLENGER" if (ab_latest is not None and str(ab_latest.get("challenger_wins", "")).lower() in ("true", "1")) else "CHAMPION" if ab_latest is not None else "PENDING"
    ab_delta = float(ab_latest.get("delta_pr_auc", 0.0)) if ab_latest is not None else 0.0
    ab_col = "#10b981" if ab_winner == "CHALLENGER" else "#3b82f6"

    sh_agree = float(pd.to_numeric(shdf["agreement"], errors="coerce").mean() * 100.0) if (shdf is not None and not shdf.empty and "agreement" in shdf.columns) else 0.0
    sh_cnt = len(shdf) if (shdf is not None and not shdf.empty) else 0
    promo_cnt = len(pdf) if (pdf is not None and not pdf.empty) else 0
    cur_champ = str(pdf.sort_values("promo_ts", ascending=False).iloc[0].get("new_champion_version", "-")) if promo_cnt else (str(ab_latest.get("champion_version", "-")) if ab_latest is not None else "-")

    mk1, mk2, mk3, mk4, mk5 = st.columns(5, gap="small")
    mk1.markdown(kpi_html("Data Drift", dd_lbl, f"{crit_cnt} crit · {warn_cnt} warn", dd_col, dd_col), unsafe_allow_html=True)
    mk2.markdown(kpi_html("Max Score PSI", f"{score_psi_val:.2f}", "Warn ≥0.10 · Crit ≥0.20", "#f59e0b" if score_psi_val >= 0.1 else "#10b981"), unsafe_allow_html=True)
    mk3.markdown(kpi_html("A/B Winner", ab_winner, f"ΔPR-AUC {ab_delta:+.3f}", ab_col, ab_col), unsafe_allow_html=True)
    mk4.markdown(kpi_html("Shadow A/B", f"{sh_cnt:,}", f"Agreement {sh_agree:.1f}% · 0-impact", "#38bdf8"), unsafe_allow_html=True)
    mk5.markdown(kpi_html("Prod Champion", f"v{cur_champ}", f"{promo_cnt} promotion(s)", "#a855f7"), unsafe_allow_html=True)

    st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
    mon_t1, mon_t2, mon_t3, mon_t4 = st.tabs([
        "🌊 Data Drift (PSI / JS)",
        "📉 Model Drift (PR-AUC & PSI)",
        "⚖️ Shadow A/B (Champion vs Challenger)",
        "🚀 CI/CD Promotions & Rollbacks",
    ])

    with mon_t1:
        if ddf is not None and not ddf.empty:
            ddf_plot = ddf.copy()
            ddf_plot["primary_metric_value"] = pd.to_numeric(ddf_plot["primary_metric_value"], errors="coerce").fillna(0.0)
            latest_run = ddf_plot.sort_values("run_ts", ascending=False).iloc[0]["run_id"]
            ddf_cur = ddf_plot[ddf_plot["run_id"] == latest_run].sort_values("primary_metric_value", ascending=False).head(15)
            st.caption(f"Run `{latest_run}` · Top drifting features vs reference baseline (Warning ≥ 0.10, Critical ≥ 0.20)")
            if alt is not None:
                bars = alt.Chart(ddf_cur).mark_bar(cornerRadiusEnd=4).encode(
                    x=alt.X("primary_metric_value:Q", title="Drift Score (PSI / JS Divergence)"),
                    y=alt.Y("feature_name:N", sort="-x", title="Feature"),
                    color=alt.Color(
                        "drift_status:N",
                        scale=alt.Scale(domain=["CRITICAL", "WARNING", "STABLE"], range=["#ef4444", "#f59e0b", "#10b981"]),
                        legend=alt.Legend(title="Status"),
                    ),
                    tooltip=["feature_name", "feature_type", "primary_metric_name", "primary_metric_value", "drift_status", "baseline_mean", "current_mean"],
                ).properties(height=300, title="Top 15 Feature Drift Scores")
                warn_rule = alt.Chart(pd.DataFrame({"x": [0.10]})).mark_rule(color="#f59e0b", strokeDash=[5, 4]).encode(x="x:Q")
                crit_rule = alt.Chart(pd.DataFrame({"x": [0.20]})).mark_rule(color="#ef4444", strokeDash=[5, 4]).encode(x="x:Q")
                st.altair_chart(bars + warn_rule + crit_rule, use_container_width=True)
            st.dataframe(ddf_cur, use_container_width=True, hide_index=True)
        else:
            st.caption("No data drift rows yet — run `17_data_drift_monitoring`.")

    with mon_t2:
        if mdf is not None and not mdf.empty:
            mdf_plot = mdf.copy()
            mdf_plot["metric_value"] = pd.to_numeric(mdf_plot["metric_value"], errors="coerce")
            mdf_plot["baseline_value"] = pd.to_numeric(mdf_plot["baseline_value"], errors="coerce")
            perf_df = mdf_plot[mdf_plot["metric_name"].isin(["pr_auc", "roc_auc", "recall", "precision", "f1"]) & mdf_plot["baseline_value"].notna()].copy()
            if alt is not None and not perf_df.empty:
                long_perf = pd.melt(
                    perf_df[["metric_name", "baseline_value", "metric_value"]],
                    id_vars=["metric_name"],
                    value_vars=["baseline_value", "metric_value"],
                    var_name="Window",
                    value_name="Score",
                )
                long_perf["Window"] = long_perf["Window"].map({"baseline_value": "Baseline Holdout", "metric_value": "Current Window"})
                ch_m = alt.Chart(long_perf).mark_bar(cornerRadiusEnd=3).encode(
                    x=alt.X("metric_name:N", title="Metric"),
                    xOffset="Window:N",
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
                    color=alt.Color("Window:N", scale=alt.Scale(domain=["Baseline Holdout", "Current Window"], range=["#3b82f6", "#f59e0b"])),
                    tooltip=["metric_name", "Window", "Score"],
                ).properties(height=280, title="Model Performance: Baseline vs Current Window")
                st.altair_chart(ch_m, use_container_width=True)
            st.dataframe(mdf_plot.sort_values("run_ts", ascending=False).head(50), use_container_width=True, hide_index=True)
        else:
            st.caption("No model drift rows yet — run `18_model_drift_monitoring`.")

    with mon_t3:
        if ab_latest is not None:
            verdict_badge = badge_html("CHALLENGER WINS" if ab_winner == "CHALLENGER" else "KEEP CHAMPION")
            st.markdown(
                f'<div class="fd-panel" style="border-left:4px solid {ab_col};">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;">'
                f'<div><b>{esc(ab_latest.get("ab_run_id", "-"))}</b> · Champion <code>v{esc(ab_latest.get("champion_version", "-"))}</code> vs Challenger <code>v{esc(ab_latest.get("challenger_version", "-"))}</code>'
                f'<div style="font-size:.8rem;color:#9fb0c8;margin-top:3px;">ΔPR-AUC = <b>{ab_delta:+.4f}</b> (95% CI [{float(ab_latest.get("delta_pr_auc_ci95_lo", 0)):+.4f}, {float(ab_latest.get("delta_pr_auc_ci95_hi", 0)):+.4f}]) · McNemar p = <b>{float(ab_latest.get("mcnemar_p_value", 1)):.4g}</b> · Reason: <code>{esc(ab_latest.get("verdict_reason", "-"))}</code></div></div>'
                f'<div>{verdict_badge}</div></div></div>',
                unsafe_allow_html=True,
            )
            c_ab1, c_ab2 = st.columns(2, gap="medium")
            with c_ab1:
                if alt is not None:
                    cmp_rows = []
                    for lbl, ck, chk in [
                        ("PR-AUC", "champ_pr_auc", "chall_pr_auc"),
                        ("ROC-AUC", "champ_roc_auc", "chall_roc_auc"),
                        ("Recall", "champ_recall", "chall_recall"),
                        ("Precision", "champ_precision", "chall_precision"),
                        ("F1", "champ_f1", "chall_f1"),
                    ]:
                        cmp_rows.append({"Metric": lbl, "Model": "Champion (Prod)", "Score": float(ab_latest.get(ck, 0.0))})
                        cmp_rows.append({"Metric": lbl, "Model": "Challenger (Dev)", "Score": float(ab_latest.get(chk, 0.0))})
                    ch_ab = alt.Chart(pd.DataFrame(cmp_rows)).mark_bar(cornerRadiusEnd=3).encode(
                        x=alt.X("Metric:N"),
                        xOffset="Model:N",
                        y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                        color=alt.Color("Model:N", scale=alt.Scale(domain=["Champion (Prod)", "Challenger (Dev)"], range=["#3b82f6", "#10b981"])),
                        tooltip=["Metric", "Model", "Score"],
                    ).properties(height=270, title="Head-to-Head Batch OOT Holdout")
                    st.altair_chart(ch_ab, use_container_width=True)
            with c_ab2:
                if shdf is not None and not shdf.empty and alt is not None:
                    sh_p = shdf.copy()
                    sh_p["champion_prob"] = pd.to_numeric(sh_p["champion_prob"], errors="coerce").fillna(0.0)
                    sh_p["challenger_prob"] = pd.to_numeric(sh_p["challenger_prob"], errors="coerce").fillna(0.0)
                    sc = alt.Chart(sh_p).mark_circle(size=70, opacity=0.8).encode(
                        x=alt.X("champion_prob:Q", scale=alt.Scale(domain=[0, 1]), title="Champion P(fraud)"),
                        y=alt.Y("challenger_prob:Q", scale=alt.Scale(domain=[0, 1]), title="Challenger P(fraud)"),
                        color=alt.Color("agreement:N", scale=alt.Scale(domain=[1, 0], range=["#10b981", "#f59e0b"]), legend=alt.Legend(title="Agree")),
                        tooltip=["transaction_id", "customer_id", "champion_prob", "challenger_prob", "champion_latency_ms", "challenger_latency_ms"],
                    ).properties(height=270, title="Real-Time Shadow A/B (Zero User Impact)")
                    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color="#64748b", strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
                    st.altair_chart(sc + diag, use_container_width=True)
                else:
                    st.caption("Set **Shadow Endpoint (Challenger)** in the sidebar to capture real-time shadow scatter logs.")
            st.dataframe(abdf.sort_values("eval_ts", ascending=False).head(20), use_container_width=True, hide_index=True)
        else:
            st.caption("No A/B summary rows yet — run `19_ab_testing_evaluation`.")

    with mon_t4:
        if pdf is not None and not pdf.empty:
            st.caption("Shared Unity Catalog promotion & rollback audit trail (`@previous_champion` backed up on every promotion).")
            st.dataframe(pdf.sort_values("promo_ts", ascending=False).head(30), use_container_width=True, hide_index=True)
        else:
            st.caption("No promotions recorded yet — run `20_promote_champion_to_prod`.")


# ---------------------------------------------------------------------------
# Fraud Copilot AI Agent (Floating Chatbot, ML + FR001-FR015 What-If!)
# ---------------------------------------------------------------------------
def _copilot_score(txn: Dict[str, Any]) -> Dict[str, Any]:
    cid = str(txn.get("customer_id", "")).strip().upper()
    m = online_df[online_df["customer_id"] == cid]
    prof_row = m.iloc[0] if not m.empty else online_df.iloc[0]
    ts_str = now_ist().strftime("%Y-%m-%dT%H:%M:%S")
    inc = {**txn, "customer_id": str(prof_row["customer_id"]), "transaction_timestamp": ts_str}
    f49 = combine_transaction_with_lakebase_profile(incoming_txn=inc, lakebase_profile=prof_row.to_dict())
    reval = evaluate_fraud_rules(f49, rule_config=rule_config)
    _lookup_exclude = set(ENTITY_ID_FEATURES) | set(ff.ROLLING_FEATURE_COLUMNS) | {
        "account_age_days", "customer_avg_balance", "customer_risk_score", "customer_home_state"
    }
    req = {"customer_id": inc["customer_id"], "transaction_timestamp": ts_str, **{k: v for k, v in f49.items() if k not in _lookup_exclude}}
    prob, ml_v, lat, err = call_serving_endpoint(db_host, db_token, endpoint_name, req)
    if err is not None:
        prob = local_ml_risk_score(f49)
        ml_v = classify_probability(prob)
    comb = combine_ml_and_rule_decision(prob, ml_v, reval)
    return {
        "customer_id": inc["customer_id"],
        "ml_fraud_probability": round(float(prob), 4) if prob is not None else None,
        "ml_decision": comb["ml_decision"],
        "rule_risk_score": reval["rule_risk_score"],
        "rule_risk_band": reval["rule_risk_band"],
        "triggered_rule_ids": reval["triggered_rule_ids"],
        "final_decision": comb["final_decision"],
        "action_guidance": reval["rule_action"],
        "latency_ms": round(lat, 1),
        "endpoint_error": err,
        "note": "What-if score (ML + FR001-FR015 rules); nothing persisted.",
    }


def _copilot_feed() -> List[Dict[str, Any]]:
    return [{
        "txn_id": e["txn_id"], "timestamp": e["timestamp"], "customer_id": e["customer_id"],
        "transaction_amount": e["transaction_amount"], "transaction_type": e["transaction_type"],
        "ml_fraud_prob": e["ml_fraud_prob"], "ml_verdict": e["ml_verdict"],
        "rule_risk_score": e["rule_risk_score"], "rule_risk_band": e["rule_risk_band"],
        "triggered_rule_ids": e["triggered_rule_ids"], "final_decision": e["final_decision"],
    } for e in st.session_state.feed]


try:
    from fraud_agent import render_fraud_copilot
    render_fraud_copilot(
        None,
        get_workspace_client(db_host, db_token),
        sql_warehouse_id,
        score_fn=_copilot_score,
        feed_fn=_copilot_feed,
    )
except Exception as _ce:
    st.caption(f"Fraud Copilot unavailable: {str(_ce)[:200]}")
