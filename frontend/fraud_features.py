"""
Shared Fraud Detection Feature Engineering & FR001-FR015 Rule Engine.

Single source of truth imported across:
- 02_data_preprocessing_silver.ipynb
- 03_feature_engineering.ipynb
- 04_baseline_model_training.ipynb
- 05_lakebase_online_store_setup.ipynb
- 06_point_in_time_training.ipynb
- 08_incremental_customer_feature_updates.ipynb
- 10_real_time_inferencing.ipynb
- 11_streaming_simulation.ipynb
- 14_batch_prediction.ipynb
- frontend/app.py
- frontend/fraud_agent.py

Strictly excludes target / post-event / leakage columns (`is_fraud`,
`fraud_scenario_label`, `rule_risk_points`, `rule_alert_codes`,
`rule_decision_demo`, `account_balance_after_inr`, `beneficiary_vpa_masked`)
from all ML features and live fraud rules.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reference Maps (India Banking Demo)
# ---------------------------------------------------------------------------
CITY_TO_STATE: Dict[str, str] = {
    "Mumbai": "Maharashtra",
    "Pune": "Maharashtra",
    "Nagpur": "Maharashtra",
    "Bengaluru": "Karnataka",
    "Bangalore": "Karnataka",
    "Chennai": "Tamil Nadu",
    "Delhi": "Delhi",
    "New Delhi": "Delhi",
    "Hyderabad": "Telangana",
    "Ahmedabad": "Gujarat",
    "Kolkata": "West Bengal",
    "Jaipur": "Rajasthan",
    "Lucknow": "Uttar Pradesh",
    "Chandigarh": "Punjab",
    "Patna": "Bihar",
}

CITY_COORDS: Dict[str, Tuple[float, float]] = {
    "Mumbai": (19.0760, 72.8777),
    "Pune": (18.5204, 73.8567),
    "Nagpur": (21.1458, 79.0882),
    "Bengaluru": (12.9716, 77.5946),
    "Bangalore": (12.9716, 77.5946),
    "Chennai": (13.0827, 80.2707),
    "Delhi": (28.6139, 77.2090),
    "New Delhi": (28.6139, 77.2090),
    "Hyderabad": (17.3850, 78.4867),
    "Ahmedabad": (23.0225, 72.5714),
    "Kolkata": (22.5726, 88.3639),
    "Jaipur": (26.9124, 75.7873),
    "Lucknow": (26.8467, 80.9462),
    "Chandigarh": (30.7333, 76.7794),
    "Patna": (25.5941, 85.1376),
}

STATE_COORDS: Dict[str, Tuple[float, float]] = {
    "Maharashtra": (19.0760, 72.8777),
    "Karnataka": (12.9716, 77.5946),
    "Tamil Nadu": (13.0827, 80.2707),
    "Delhi": (28.6139, 77.2090),
    "Telangana": (17.3850, 78.4867),
    "Gujarat": (23.0225, 72.5714),
    "West Bengal": (22.5726, 88.3639),
    "Rajasthan": (26.9124, 75.7873),
    "Uttar Pradesh": (26.8467, 80.9462),
    "Punjab": (30.7333, 76.7794),
    "Bihar": (25.5941, 85.1376),
}

STATES: List[str] = [
    "Maharashtra",
    "Karnataka",
    "Tamil Nadu",
    "Delhi",
    "Telangana",
    "Gujarat",
    "West Bengal",
    "Rajasthan",
    "Uttar Pradesh",
    "Punjab",
    "Bihar",
]

TRANSACTION_TYPES: List[str] = ["UPI", "IMPS", "NEFT", "RTGS", "CARD", "ATM", "INTERNET_BANKING", "CASH"]

VALID_CHANNELS: Dict[str, List[str]] = {
    "UPI": ["Mobile", "Internet"],
    "IMPS": ["Mobile", "Internet", "Branch"],
    "NEFT": ["Internet", "Branch", "Mobile"],
    "RTGS": ["Internet", "Branch"],
    "CARD": ["Internet", "POS", "ATM"],
    "ATM": ["ATM"],
    "INTERNET_BANKING": ["Internet"],
    "CASH": ["ATM", "Branch"],
}

RAIL_TO_CHANNEL: Dict[str, str] = {
    "UPI": "Mobile",
    "IMPS": "Mobile",
    "NEFT": "Internet",
    "RTGS": "Branch",
    "CARD": "Internet",
    "INTERNET_BANKING": "Internet",
    "ATM": "ATM",
    "CASH": "ATM",
}

MCC_CATEGORIES: List[str] = [
    "GROCERY",
    "FOOD",
    "FUEL",
    "UTILITIES",
    "TRAVEL",
    "E_COMMERCE",
    "P2P_TRANSFER",
    "CASH_WITHDRAWAL",
    "CRYPTO_EXCHANGE",
    "GAMING",
    "WIRE_TRANSFER",
    "JEWELLERY",
]

HIGH_RISK_MCC: set = {"CASH_WITHDRAWAL", "CRYPTO_EXCHANGE", "GAMING", "WIRE_TRANSFER", "JEWELLERY"}

AUTH_METHODS: List[str] = ["OTP", "BIOMETRIC", "PIN", "MPIN", "PASSWORD"]
TXN_STATUSES: List[str] = ["APPROVED", "DECLINED", "REVERSED"]

# ---------------------------------------------------------------------------
# Canonical 49-Feature Schema (Categories A - G)
# ---------------------------------------------------------------------------
CATEGORY_A_TRANSACTION: List[str] = [
    "transaction_amount",       # 1
    "transaction_type",         # 2
    "transaction_channel",      # 3
    "transaction_hour",         # 4
    "is_weekend",               # 5
    "merchant_category_code",   # 6
    "transaction_status",       # 7
]

CATEGORY_B_CUSTOMER: List[str] = [
    "account_age_days",         # 8
    "customer_avg_amount_30d",  # 9
    "customer_max_amount_30d",  # 10
    "customer_txn_count_30d",   # 11
    "customer_avg_balance",     # 12
    "account_dormant_days",     # 13
    "customer_risk_score",      # 14
]

CATEGORY_C_BENEFICIARY: List[str] = [
    "beneficiary_new_flag",            # 15
    "beneficiary_age_days",            # 16
    "beneficiary_txn_count_24h",       # 17
    "beneficiary_amount_sum_24h",      # 18
    "beneficiary_unique_customer_count",  # 19
    "beneficiary_risk_score",          # 20
    "beneficiary_fraud_report_flag",   # 21
]

CATEGORY_D_DEVICE: List[str] = [
    "device_id",                # 22 (entity key - excluded from ML model, used by rules/graph)
    "device_age_days",          # 23
    "new_device_flag",          # 24
    "device_customer_count",    # 25
    "sim_change_last_7d_flag",  # 26
    "device_rooted_flag",       # 27
    "device_behavior_deviation",  # 28
]

CATEGORY_E_NETWORK_GEO: List[str] = [
    "ip_address",               # 29 (entity key - excluded from ML model, used by rules/intel)
    "ip_reputation_risk_score", # 30
    "vpn_proxy_flag",           # 31
    "transaction_origin_state", # 32
    "customer_home_state",      # 33
    "geo_distance_km",          # 34
    "geo_velocity_kmph",        # 35
]

CATEGORY_F_AUTH: List[str] = [
    "failed_login_attempts_1h",    # 36
    "failed_otp_attempts_1h",      # 37
    "failed_pin_attempts_1h",      # 38
    "authentication_method",       # 39
    "mfa_success_flag",            # 40
    "password_reset_last_24h_flag",  # 41
    "account_access_change_flag",  # 42
]

CATEGORY_G_VELOCITY: List[str] = [
    "txn_count_5m",             # 43
    "txn_count_1h",             # 44
    "amount_sum_5m",            # 45
    "amount_sum_1h",            # 46
    "amount_to_avg_ratio",      # 47
    "unique_beneficiaries_1h",  # 48
    "declined_txn_count_1h",    # 49
]

ALL_49_FEATURES: List[str] = (
    CATEGORY_A_TRANSACTION
    + CATEGORY_B_CUSTOMER
    + CATEGORY_C_BENEFICIARY
    + CATEGORY_D_DEVICE
    + CATEGORY_E_NETWORK_GEO
    + CATEGORY_F_AUTH
    + CATEGORY_G_VELOCITY
)

FEATURE_CATEGORIES: Dict[str, List[str]] = {
    "A — Transaction": CATEGORY_A_TRANSACTION,
    "B — Customer & Account": CATEGORY_B_CUSTOMER,
    "C — Beneficiary": CATEGORY_C_BENEFICIARY,
    "D — Device & SIM": CATEGORY_D_DEVICE,
    "E — IP, Network & Geo": CATEGORY_E_NETWORK_GEO,
    "F — Authentication & Security": CATEGORY_F_AUTH,
    "G — Velocity & Behavioural": CATEGORY_G_VELOCITY,
}

# Raw high-cardinality entity keys retained for rules, profiles, and joins, excluded from ML model training
ENTITY_ID_FEATURES: List[str] = ["device_id", "ip_address"]

# Model-ready categorical & numerical columns (47 of the 49 features; no raw IDs, no leakage)
CATEGORICAL_FEATURES: List[str] = [
    "transaction_type",
    "transaction_channel",
    "merchant_category_code",
    "transaction_status",
    "transaction_origin_state",
    "customer_home_state",
    "authentication_method",
]

NUMERICAL_FEATURES: List[str] = [
    c for c in ALL_49_FEATURES if c not in CATEGORICAL_FEATURES and c not in ENTITY_ID_FEATURES
]

FEATURE_COLUMNS: List[str] = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

# Target / post-event / synthetic-rule / PII columns that MUST NEVER enter ML features or live rules
TARGET_COLUMNS: List[str] = ["is_fraud", "fraud_scenario_label"]
LEAKAGE_COLUMNS: List[str] = [
    "is_fraud",
    "fraud_scenario_label",
    "rule_risk_points",
    "rule_alert_codes",
    "rule_decision_demo",
    "account_balance_after_inr",
    "beneficiary_vpa_masked",
    "risk_score",
    "alert_flag",
    "label",
    "is_alert",
    "high_risk_state_flag",
    "structuring_flag",
    "rapid_in_out_flag",
]
PII_COLUMNS: List[str] = ["customer_name", "beneficiary_vpa_masked"]

# Customer baseline profile columns stored in Lakebase Online Store (PK: customer_id)
CUSTOMER_PROFILE_COLUMNS: List[str] = [
    "customer_id",
    "account_age_days",
    "customer_avg_amount_30d",
    "customer_max_amount_30d",
    "customer_txn_count_30d",
    "customer_avg_balance",
    "account_dormant_days",
    "customer_risk_score",
    "customer_home_state",
    "sim_change_last_7d_flag",
    "password_reset_last_24h_flag",
    "account_access_change_flag",
    "failed_login_attempts_1h",
    "failed_otp_attempts_1h",
    "failed_pin_attempts_1h",
]

# Rolling time-series features computed strictly from prior events (PK: customer_id, feature_ts)
ROLLING_FEATURE_COLUMNS: List[str] = [
    "customer_avg_amount_30d",
    "customer_max_amount_30d",
    "customer_txn_count_30d",
    "account_dormant_days",
    "txn_count_5m",
    "txn_count_1h",
    "amount_sum_5m",
    "amount_sum_1h",
    "unique_beneficiaries_1h",
    "declined_txn_count_1h",
]

# Live transaction attributes supplied by each incoming payment event
LIVE_TRANSACTION_COLUMNS: List[str] = [
    "transaction_id",
    "customer_id",
    "transaction_timestamp",
    "transaction_amount",
    "transaction_type",
    "transaction_channel",
    "merchant_category_code",
    "transaction_status",
    "beneficiary_id",
    "beneficiary_new_flag",
    "beneficiary_age_days",
    "device_id",
    "device_age_days",
    "new_device_flag",
    "sim_change_last_7d_flag",
    "device_rooted_flag",
    "device_behavior_deviation",
    "ip_address",
    "vpn_proxy_flag",
    "transaction_origin_state",
    "authentication_method",
    "mfa_success_flag",
    "failed_login_attempts_1h",
    "failed_otp_attempts_1h",
    "failed_pin_attempts_1h",
    "password_reset_last_24h_flag",
    "account_access_change_flag",
]

# ML probability cut-offs (unified across notebooks, frontend, and Fraud Copilot)
FRAUD_PROB_THRESHOLD: float = 0.70
SUSPICIOUS_PROB_THRESHOLD: float = 0.40

# ---------------------------------------------------------------------------
# Configurable FR001-FR015 Combined Fraud Rule Definitions
# ---------------------------------------------------------------------------
DEFAULT_RULE_CONFIG: List[Dict[str, Any]] = [
    {
        "rule_id": "FR001",
        "rule_name": "High-value transaction",
        "category": "Transaction",
        "description": "Amount exceeds 3x customer's 30-day average and above an INR amount floor.",
        "weight": 10,
        "threshold_value": 3.0,
        "threshold_secondary": 10000.0,
        "suggested_action": "REVIEW",
        "enabled": True,
    },
    {
        "rule_id": "FR002",
        "rule_name": "New beneficiary fraud",
        "category": "Beneficiary",
        "description": "Recent/new beneficiary combined with high transaction amount and unusual device.",
        "weight": 15,
        "threshold_value": 25000.0,
        "threshold_secondary": 30.0,
        "suggested_action": "STEP_UP_OR_REVIEW",
        "enabled": True,
    },
    {
        "rule_id": "FR003",
        "rule_name": "Account takeover",
        "category": "Security",
        "description": "Recent password reset (or account access change) + new device + unusual location.",
        "weight": 25,
        "threshold_value": 1.0,
        "threshold_secondary": 1.0,
        "suggested_action": "HOLD_FOR_VERIFICATION",
        "enabled": True,
    },
    {
        "rule_id": "FR004",
        "rule_name": "SIM swap fraud",
        "category": "Device & SIM",
        "description": "Recent SIM change within 7 days + new/recent beneficiary + high-value transfer.",
        "weight": 20,
        "threshold_value": 20000.0,
        "threshold_secondary": 30.0,
        "suggested_action": "HOLD_FOR_VERIFICATION",
        "enabled": True,
    },
    {
        "rule_id": "FR005",
        "rule_name": "Velocity burst",
        "category": "Velocity",
        "description": "5 or more transactions within 5 minutes.",
        "weight": 20,
        "threshold_value": 5.0,
        "threshold_secondary": 0.0,
        "suggested_action": "REVIEW",
        "enabled": True,
    },
    {
        "rule_id": "FR006",
        "rule_name": "Rapid fund movement",
        "category": "Velocity",
        "description": "High total amount transferred within 5 minutes (> 3x 30d avg or > INR 1,00,000).",
        "weight": 15,
        "threshold_value": 100000.0,
        "threshold_secondary": 3.0,
        "suggested_action": "REVIEW_OR_BLOCK",
        "enabled": True,
    },
    {
        "rule_id": "FR007",
        "rule_name": "Mule account",
        "category": "Beneficiary",
        "description": "Many unrelated customers (6+) sending funds to the same beneficiary.",
        "weight": 20,
        "threshold_value": 6.0,
        "threshold_secondary": 0.0,
        "suggested_action": "INVESTIGATE_BENEFICIARY",
        "enabled": True,
    },
    {
        "rule_id": "FR008",
        "rule_name": "Geographic anomaly",
        "category": "Network & Geo",
        "description": "Implausible travel speed (> 800 km/h) or extreme distance (> 500 km) between locations.",
        "weight": 15,
        "threshold_value": 800.0,
        "threshold_secondary": 500.0,
        "suggested_action": "HOLD_FOR_VERIFICATION",
        "enabled": True,
    },
    {
        "rule_id": "FR009",
        "rule_name": "Suspicious IP",
        "category": "Network & Geo",
        "description": "Known malicious/high-risk IP (score >= 0.70) combined with VPN or unusual behaviour.",
        "weight": 25,
        "threshold_value": 0.70,
        "threshold_secondary": 2.0,
        "suggested_action": "ESCALATE",
        "enabled": True,
    },
    {
        "rule_id": "FR010",
        "rule_name": "Dormant account activation",
        "category": "Customer & Account",
        "description": "Dormant account (30+ days inactive) + new device + large transaction.",
        "weight": 15,
        "threshold_value": 30.0,
        "threshold_secondary": 25000.0,
        "suggested_action": "HOLD_FOR_VERIFICATION",
        "enabled": True,
    },
    {
        "rule_id": "FR011",
        "rule_name": "Authentication attack",
        "category": "Authentication",
        "description": "Multiple failed OTP/PIN/login attempts (3+) in 1 hour followed by a transaction.",
        "weight": 20,
        "threshold_value": 3.0,
        "threshold_secondary": 0.0,
        "suggested_action": "BLOCK_OR_STEP_UP",
        "enabled": True,
    },
    {
        "rule_id": "FR012",
        "rule_name": "Beneficiary risk",
        "category": "Beneficiary",
        "description": "Beneficiary has a confirmed fraud report or very high risk score (>= 0.80).",
        "weight": 30,
        "threshold_value": 0.80,
        "threshold_secondary": 1.0,
        "suggested_action": "HOLD_OR_BLOCK",
        "enabled": True,
    },
    {
        "rule_id": "FR013",
        "rule_name": "Transaction structuring",
        "category": "Velocity",
        "description": "Repeated transfers just under reporting threshold (INR 40k-49.9k) or high hourly sum.",
        "weight": 15,
        "threshold_value": 40000.0,
        "threshold_secondary": 50000.0,
        "suggested_action": "INVESTIGATE",
        "enabled": True,
    },
    {
        "rule_id": "FR014",
        "rule_name": "Multiple beneficiaries",
        "category": "Velocity",
        "description": "Customer transfers to an unusual number of distinct beneficiaries (4+) within 1 hour.",
        "weight": 15,
        "threshold_value": 4.0,
        "threshold_secondary": 0.0,
        "suggested_action": "REVIEW",
        "enabled": True,
    },
    {
        "rule_id": "FR015",
        "rule_name": "Decline-to-success pattern",
        "category": "Transaction",
        "description": "2+ declined transactions in the last hour followed by an approved high-value transfer.",
        "weight": 15,
        "threshold_value": 2.0,
        "threshold_secondary": 25000.0,
        "suggested_action": "REVIEW",
        "enabled": True,
    },
]

RULE_CONFIG_BY_ID: Dict[str, Dict[str, Any]] = {r["rule_id"]: dict(r) for r in DEFAULT_RULE_CONFIG}


# ---------------------------------------------------------------------------
# Helpers: Geo Distance, Probability Parsing & Decision Bands
# ---------------------------------------------------------------------------
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two latitude/longitude points."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def distance_between_states_km(state_a: str, state_b: str) -> float:
    sa, sb = str(state_a or "").strip(), str(state_b or "").strip()
    if not sa or not sb or sa == sb:
        return 0.0
    c1 = STATE_COORDS.get(sa) or CITY_COORDS.get(sa)
    c2 = STATE_COORDS.get(sb) or CITY_COORDS.get(sb)
    if c1 and c2:
        return round(haversine_km(c1[0], c1[1], c2[0], c2[1]), 2)
    return 650.0  # conservative default for unknown cross-state pair


def map_city_to_state(city: Any) -> str:
    c = str(city or "").strip()
    return CITY_TO_STATE.get(c, c if c in STATES else "Maharashtra")


def classify_probability(prob: Optional[float], fallback_label: str = "LEGITIMATE") -> str:
    """Map ML fraud probability into unified 3-tier verdict: FRAUD / SUSPICIOUS / LEGITIMATE."""
    if prob is None:
        return fallback_label
    p = float(prob)
    if p >= FRAUD_PROB_THRESHOLD:
        return "FRAUD"
    if p >= SUSPICIOUS_PROB_THRESHOLD:
        return "SUSPICIOUS"
    return "LEGITIMATE"


def risk_level_from_prob(prob: Optional[float], verdict: str = "LEGITIMATE") -> str:
    if prob is not None:
        p = float(prob)
        if p >= FRAUD_PROB_THRESHOLD:
            return "HIGH"
        if p >= SUSPICIOUS_PROB_THRESHOLD:
            return "MEDIUM"
        return "LOW"
    if verdict == "FRAUD":
        return "HIGH"
    if verdict == "SUSPICIOUS":
        return "MEDIUM"
    return "LOW"


def rule_score_decision(rule_score: float) -> Tuple[str, str, str]:
    """
    Map capped 0-100 rule risk score into the 4 banking demo decision bands.
    Returns (risk_band, decision_code, human_action).
    """
    s = max(0.0, min(100.0, float(rule_score)))
    if s >= 75:
        return "CRITICAL", "HOLD_OR_BLOCK", "Critical — hold or block according to policy"
    if s >= 50:
        return "HIGH", "STEP_UP_OR_REVIEW", "High risk — step-up authentication or review"
    if s >= 25:
        return "MEDIUM", "MONITOR", "Medium risk — monitor"
    return "LOW", "PROCEED", "Low risk — proceed"


def parse_endpoint_prediction(pred: Any) -> Tuple[str, Optional[float]]:
    """Parse MLflow sklearn/pyfunc prediction output into (verdict, prob_or_None)."""
    if isinstance(pred, dict) and "probability_of_fraud" in pred:
        prob = float(pred["probability_of_fraud"])
        return classify_probability(prob), prob
    if isinstance(pred, (list, tuple)) and len(pred) >= 2:
        prob = float(pred[1])
        return classify_probability(prob), prob
    if isinstance(pred, (int, np.integer)) or (isinstance(pred, float) and pred in (0.0, 1.0)):
        label = "FRAUD" if int(pred) == 1 else "LEGITIMATE"
        return label, None
    prob = float(pred)
    return classify_probability(prob), prob


def _safe_float(d: Dict[str, Any], key: str, default: float = 0.0) -> float:
    val = d.get(key, default)
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    try:
        return float(val)
    except Exception:
        return default


def _safe_int(d: Dict[str, Any], key: str, default: int = 0) -> int:
    return int(round(_safe_float(d, key, float(default))))


def _rule_map(rule_config: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Dict[str, Any]]:
    if not rule_config:
        return RULE_CONFIG_BY_ID
    merged = {r["rule_id"]: dict(r) for r in DEFAULT_RULE_CONFIG}
    for row in rule_config:
        rid = str(row.get("rule_id", "")).strip().upper()
        if rid in merged:
            merged[rid].update(row)
        elif rid:
            merged[rid] = dict(row)
    return merged


# ---------------------------------------------------------------------------
# FR001-FR015 Combined Rule Engine (0-100 Weighted Risk Score)
# ---------------------------------------------------------------------------
def evaluate_fraud_rules(
    features: Dict[str, Any],
    rule_config: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Evaluate all 15 combined banking fraud rules (FR001-FR015) on a single
    49-feature transaction dictionary.

    Never reads `is_fraud`, `fraud_scenario_label`, or synthetic `rule_*` columns.
    Returns capped `rule_risk_score` (0-100), decision band, triggered rule IDs,
    detailed per-rule results, and summary verdict.
    """
    cfg = _rule_map(rule_config)

    amt = _safe_float(features, "transaction_amount", 0.0)
    avg_30d = max(_safe_float(features, "customer_avg_amount_30d", 1.0), 1.0)
    ratio = _safe_float(features, "amount_to_avg_ratio", amt / (avg_30d + 1.0))
    dormant_days = _safe_float(features, "account_dormant_days", 0.0)
    acct_age = _safe_float(features, "account_age_days", 999.0)
    txn_status = str(features.get("transaction_status") or "APPROVED").upper()
    mcc = str(features.get("merchant_category_code") or "").upper()
    txn_hour = _safe_int(features, "transaction_hour", 12)
    is_weekend = _safe_int(features, "is_weekend", 0)
    cust_risk = _safe_float(features, "customer_risk_score", 0.0)

    ben_new = _safe_int(features, "beneficiary_new_flag", 0)
    ben_age = _safe_float(features, "beneficiary_age_days", 365.0)
    ben_cnt_24h = _safe_int(features, "beneficiary_txn_count_24h", 0)
    ben_sum_24h = _safe_float(features, "beneficiary_amount_sum_24h", 0.0)
    ben_uniq_cust = _safe_int(features, "beneficiary_unique_customer_count", 1)
    ben_risk = _safe_float(features, "beneficiary_risk_score", 0.0)
    ben_fraud_flag = _safe_int(features, "beneficiary_fraud_report_flag", 0)

    new_dev = _safe_int(features, "new_device_flag", 0)
    dev_age = _safe_float(features, "device_age_days", 365.0)
    dev_cust_cnt = _safe_int(features, "device_customer_count", 1)
    sim_chg = _safe_int(features, "sim_change_last_7d_flag", 0)
    dev_rooted = _safe_int(features, "device_rooted_flag", 0)
    dev_beh_dev = _safe_float(features, "device_behavior_deviation", 0.0)

    ip_risk = _safe_float(features, "ip_reputation_risk_score", 0.0)
    vpn = _safe_int(features, "vpn_proxy_flag", 0)
    orig_state = str(features.get("transaction_origin_state") or "").strip()
    home_state = str(features.get("customer_home_state") or "").strip()
    loc_changed = bool(orig_state and home_state and orig_state != home_state)
    geo_dist = _safe_float(features, "geo_distance_km", 0.0)
    geo_vel = _safe_float(features, "geo_velocity_kmph", 0.0)

    fail_login = _safe_int(features, "failed_login_attempts_1h", 0)
    fail_otp = _safe_int(features, "failed_otp_attempts_1h", 0)
    fail_pin = _safe_int(features, "failed_pin_attempts_1h", 0)
    total_auth_fail = fail_login + fail_otp + fail_pin
    mfa_ok = _safe_int(features, "mfa_success_flag", 1)
    pw_reset = _safe_int(features, "password_reset_last_24h_flag", 0)
    acct_chg = _safe_int(features, "account_access_change_flag", 0)

    cnt_5m = _safe_int(features, "txn_count_5m", 0)
    cnt_1h = _safe_int(features, "txn_count_1h", 0)
    sum_5m = _safe_float(features, "amount_sum_5m", amt)
    sum_1h = _safe_float(features, "amount_sum_1h", amt)
    uniq_ben_1h = _safe_int(features, "unique_beneficiaries_1h", 1)
    decl_1h = _safe_int(features, "declined_txn_count_1h", 0)

    unusual_hour = txn_hour < 6 or txn_hour >= 22
    unusual_device = (new_dev == 1) or (dev_age <= 7) or (dev_rooted == 1) or (dev_beh_dev >= 0.7)
    unusual_behavior = (ratio >= 2.0) or loc_changed or unusual_hour or (new_dev == 1) or (is_weekend == 1 and ratio >= 2.0) or (mcc in HIGH_RISK_MCC and ratio >= 1.5) or (cust_risk >= 0.6)

    def _eval(rid: str, triggered: bool, reason: str, observed: str) -> Dict[str, Any]:
        meta = cfg[rid]
        enabled = bool(meta.get("enabled", True))
        weight = int(meta.get("weight", 0))
        fired = bool(triggered and enabled)
        return {
            "rule_id": rid,
            "rule_name": meta.get("rule_name", rid),
            "category": meta.get("category", "General"),
            "triggered": fired,
            "enabled": enabled,
            "weight": weight,
            "points": weight if fired else 0,
            "suggested_action": meta.get("suggested_action", "REVIEW"),
            "observed": observed,
            "reason": reason if fired else f"OK — {observed}",
        }

    # FR001: High-value transaction (> 3x 30d avg AND above INR floor)
    t1_mult = float(cfg["FR001"].get("threshold_value", 3.0))
    t1_floor = float(cfg["FR001"].get("threshold_secondary", 10000.0))
    fr001 = _eval(
        "FR001",
        ratio > t1_mult and amt >= t1_floor,
        f"Amount ₹{amt:,.0f} is {ratio:.2f}× 30d avg (₹{avg_30d:,.0f}), exceeding {t1_mult:.1f}× and ₹{t1_floor:,.0f} floor.",
        f"{ratio:.2f}× avg | ₹{amt:,.0f}",
    )

    # FR002: New beneficiary fraud (recent beneficiary <= 30d + high amount + unusual device)
    # Using age guard prevents false positives on synthetic datasets where beneficiary_new_flag is mostly 1.
    t2_amt = float(cfg["FR002"].get("threshold_value", 25000.0))
    t2_age = float(cfg["FR002"].get("threshold_secondary", 30.0))
    is_recent_ben = (ben_new == 1 and ben_age <= t2_age) or (ben_age <= 7.0)
    fr002 = _eval(
        "FR002",
        is_recent_ben and amt >= t2_amt and unusual_device,
        f"Recent beneficiary (age {ben_age:.0f}d) receiving ₹{amt:,.0f} from an unusual/new device.",
        f"ben_age={ben_age:.0f}d | new_dev={new_dev} | ₹{amt:,.0f}",
    )

    # FR003: Account takeover (password reset or access change + new device + unusual location)
    fr003 = _eval(
        "FR003",
        (pw_reset == 1 or acct_chg == 1) and unusual_device and (loc_changed or unusual_hour),
        "Recent password reset / account access change combined with new device and unusual location/hour.",
        f"pw_reset={pw_reset} | acct_chg={acct_chg} | new_dev={new_dev} | loc_chg={int(loc_changed)}",
    )

    # FR004: SIM swap fraud (SIM change <= 7d + new/recent beneficiary + high-value transfer)
    t4_amt = float(cfg["FR004"].get("threshold_value", 20000.0))
    t4_age = float(cfg["FR004"].get("threshold_secondary", 30.0))
    fr004 = _eval(
        "FR004",
        sim_chg == 1 and ((ben_new == 1 and ben_age <= t4_age) or ben_age <= 14.0) and amt >= t4_amt,
        f"SIM changed within 7 days followed by ₹{amt:,.0f} transfer to recent beneficiary (age {ben_age:.0f}d).",
        f"sim_chg={sim_chg} | ben_age={ben_age:.0f}d | ₹{amt:,.0f}",
    )

    # FR005: Velocity burst (>= 5 txns in 5 min)
    t5_cnt = float(cfg["FR005"].get("threshold_value", 5.0))
    fr005 = _eval(
        "FR005",
        cnt_5m >= t5_cnt,
        f"Velocity burst: {cnt_5m} transactions in 5 minutes (threshold ≥ {t5_cnt:.0f}).",
        f"{cnt_5m} txns / 5m ({cnt_1h} / 1h)",
    )

    # FR006: Rapid fund movement (5-min sum > ₹100,000 OR > 3x avg AND >= ₹25,000)
    t6_sum = float(cfg["FR006"].get("threshold_value", 100000.0))
    t6_mult = float(cfg["FR006"].get("threshold_secondary", 3.0))
    fr006 = _eval(
        "FR006",
        sum_5m >= t6_sum or (sum_5m > avg_30d * t6_mult and sum_5m >= 25000.0 and cnt_5m >= 2),
        f"Rapid outflow: ₹{sum_5m:,.0f} moved in 5 minutes across {cnt_5m} transaction(s).",
        f"₹{sum_5m:,.0f} / 5m",
    )

    # FR007: Mule account (many unrelated customers sending to one beneficiary, or high 24h inflow)
    t7_custs = float(cfg["FR007"].get("threshold_value", 6.0))
    fr007 = _eval(
        "FR007",
        ben_uniq_cust >= t7_custs or (ben_cnt_24h >= 5 and ben_uniq_cust >= 4),
        f"Potential mule beneficiary: {ben_uniq_cust} unrelated customers sending ({ben_cnt_24h} txns / ₹{ben_sum_24h:,.0f} in 24h).",
        f"{ben_uniq_cust} custs | {ben_cnt_24h} txns/24h",
    )

    # FR008: Geographic anomaly (implausible travel velocity or large distance + state change)
    t8_vel = float(cfg["FR008"].get("threshold_value", 800.0))
    t8_dist = float(cfg["FR008"].get("threshold_secondary", 500.0))
    fr008 = _eval(
        "FR008",
        geo_vel >= t8_vel or (loc_changed and geo_dist >= t8_dist and (unusual_hour or new_dev == 1 or ratio >= 2.0)),
        f"Geographic anomaly: {home_state} → {orig_state} ({geo_dist:,.0f} km, implied speed {geo_vel:,.0f} km/h).",
        f"{geo_dist:,.0f} km | {geo_vel:,.0f} km/h",
    )

    # FR009: Suspicious IP (malicious IP score >= 0.70 + VPN or unusual behaviour)
    t9_ip = float(cfg["FR009"].get("threshold_value", 0.70))
    fr009 = _eval(
        "FR009",
        ip_risk >= t9_ip and (vpn == 1 or unusual_behavior or dev_rooted == 1),
        f"High-risk IP (score {ip_risk:.2f}, VPN={vpn}) combined with unusual customer behaviour.",
        f"ip_risk={ip_risk:.2f} | vpn={vpn}",
    )

    # FR010: Dormant account activation (dormant >= 30d + new device + large amount)
    t10_days = float(cfg["FR010"].get("threshold_value", 30.0))
    t10_amt = float(cfg["FR010"].get("threshold_secondary", 25000.0))
    fr010 = _eval(
        "FR010",
        dormant_days >= t10_days and unusual_device and amt >= t10_amt,
        f"Dormant account ({dormant_days:.0f} days inactive) reactivated on new device with ₹{amt:,.0f}.",
        f"dormant={dormant_days:.0f}d | new_dev={new_dev} | ₹{amt:,.0f}",
    )

    # FR011: Authentication attack (3+ failed OTP/PIN/login attempts or failed MFA)
    t11_fail = float(cfg["FR011"].get("threshold_value", 3.0))
    fr011 = _eval(
        "FR011",
        total_auth_fail >= t11_fail or fail_otp >= 2 or fail_pin >= 2 or mfa_ok == 0,
        f"Auth attack signal: {total_auth_fail} failed attempt(s) in 1h (login={fail_login}, OTP={fail_otp}, PIN={fail_pin}, MFA={mfa_ok}).",
        f"fails={total_auth_fail} | mfa={mfa_ok}",
    )

    # FR012: Beneficiary risk (confirmed fraud report flag OR high beneficiary risk score)
    t12_risk = float(cfg["FR012"].get("threshold_value", 0.80))
    fr012 = _eval(
        "FR012",
        ben_fraud_flag == 1 or ben_risk >= t12_risk,
        f"High-risk/reported beneficiary (fraud_report={ben_fraud_flag}, risk_score={ben_risk:.2f}).",
        f"report={ben_fraud_flag} | score={ben_risk:.2f}",
    )

    # FR013: Transaction structuring (repeated amounts just under INR 50k threshold or high hourly outflow on new acct)
    t13_lo = float(cfg["FR013"].get("threshold_value", 40000.0))
    t13_hi = float(cfg["FR013"].get("threshold_secondary", 50000.0))
    structuring_band = (t13_lo <= amt < t13_hi) and (cnt_1h >= 2 or cnt_5m >= 2)
    new_acct_spike = acct_age < 30 and sum_1h >= 100000.0
    fr013 = _eval(
        "FR013",
        structuring_band or new_acct_spike,
        f"Possible structuring: ₹{amt:,.0f} repeated ({cnt_1h} txns / ₹{sum_1h:,.0f} in 1h; acct age {acct_age:.0f}d).",
        f"₹{amt:,.0f} | ₹{sum_1h:,.0f}/1h",
    )

    # FR014: Multiple beneficiaries (4+ distinct beneficiaries in 1 hour)
    t14_ben = float(cfg["FR014"].get("threshold_value", 4.0))
    fr014 = _eval(
        "FR014",
        uniq_ben_1h >= t14_ben,
        f"Customer transferred to {uniq_ben_1h} distinct beneficiaries in 1 hour (threshold ≥ {t14_ben:.0f}).",
        f"{uniq_ben_1h} beneficiaries / 1h",
    )

    # FR015: Decline-to-success pattern (2+ declines in 1h followed by high-value approved txn)
    t15_decl = float(cfg["FR015"].get("threshold_value", 2.0))
    t15_amt = float(cfg["FR015"].get("threshold_secondary", 25000.0))
    fr015 = _eval(
        "FR015",
        decl_1h >= t15_decl and txn_status == "APPROVED" and amt >= t15_amt,
        f"Decline-to-success: {decl_1h} declined txn(s) in 1h followed by approved ₹{amt:,.0f}.",
        f"declined={decl_1h} | status={txn_status} | ₹{amt:,.0f}",
    )

    rule_results = [
        fr001, fr002, fr003, fr004, fr005,
        fr006, fr007, fr008, fr009, fr010,
        fr011, fr012, fr013, fr014, fr015,
    ]

    # Secondary contextual flags (surfaced as notes, do not silently double-count)
    context_flags: List[str] = []
    if dev_cust_cnt >= 3:
        context_flags.append(f"SHARED_DEVICE({dev_cust_cnt} customers)")
    if dev_rooted == 1:
        context_flags.append("ROOTED_DEVICE")
    if mcc in HIGH_RISK_MCC:
        context_flags.append(f"HIGH_RISK_MCC({mcc})")
    if vpn == 1 and not fr009["triggered"]:
        context_flags.append("VPN_USED")
    if is_weekend == 1 and ratio >= 2.0:
        context_flags.append("WEEKEND_HIGH_VALUE")

    raw_score = sum(r["points"] for r in rule_results)
    capped_score = int(min(100, raw_score))
    triggered_rules = [r for r in rule_results if r["triggered"]]
    triggered_ids = [r["rule_id"] for r in triggered_rules]
    risk_band, rule_decision, rule_action = rule_score_decision(capped_score)

    # Compatibility verdict mapped cleanly to 3-tier badge language
    if risk_band == "CRITICAL":
        streaming_verdict = "FRAUD"
    elif risk_band in ("HIGH", "MEDIUM"):
        streaming_verdict = "SUSPICIOUS"
    else:
        streaming_verdict = "LEGITIMATE"

    return {
        "rule_risk_score": capped_score,
        "raw_rule_score": int(raw_score),
        "rule_risk_band": risk_band,
        "rule_decision": rule_decision,
        "rule_action": rule_action,
        "streaming_verdict": streaming_verdict,
        "rules_triggered": len(triggered_rules),
        "total_rules": len(rule_results),
        "triggered_rule_ids": triggered_ids,
        "triggered_rule_summary": "|".join(triggered_ids) if triggered_ids else "NONE",
        "context_flags": context_flags,
        "rule_results": rule_results,
        # Backwards-compatible summary fields for existing charts & tables
        "txn_count_5m": cnt_5m,
        "txn_amount_5m": round(sum_5m, 2),
        "geo_variation_5m": 1 if loc_changed else 0,
        "flag_velocity": fr005["triggered"],
        "flag_geo": fr008["triggered"],
        "flag_amount": fr001["triggered"] or fr006["triggered"],
    }


def combine_ml_and_rule_decision(
    ml_prob: Optional[float],
    ml_verdict: str,
    rule_eval: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Combine ML probability verdict with the weighted FR001-FR015 rule score
    into a single explainable decision record.
    """
    rule_score = int(rule_eval.get("rule_risk_score", 0))
    rule_band = str(rule_eval.get("rule_risk_band", "LOW"))
    rule_decision = str(rule_eval.get("rule_decision", "PROCEED"))
    prob = float(ml_prob) if ml_prob is not None else None

    if (prob is not None and prob >= FRAUD_PROB_THRESHOLD) or ml_verdict == "FRAUD" or rule_band == "CRITICAL":
        final_verdict = "FRAUD"
        final_decision = "HOLD_FOR_VERIFICATION" if rule_score >= 75 or (prob is not None and prob >= 0.85) else "REVIEW_BLOCK"
    elif (prob is not None and prob >= SUSPICIOUS_PROB_THRESHOLD) or ml_verdict == "SUSPICIOUS" or rule_band == "HIGH":
        final_verdict = "SUSPICIOUS"
        final_decision = "STEP_UP_OR_REVIEW"
    elif rule_band == "MEDIUM":
        final_verdict = "SUSPICIOUS"
        final_decision = "MONITOR"
    else:
        final_verdict = "LEGITIMATE"
        final_decision = "PROCEED"

    return {
        "ml_decision": ml_verdict,
        "rule_decision": rule_decision,
        "rule_risk_band": rule_band,
        "rule_risk_score": rule_score,
        "final_verdict": final_verdict,
        "final_decision": final_decision,
    }


# ---------------------------------------------------------------------------
# Standardization & Canonical 49-Feature Builders (Pandas & PySpark)
# ---------------------------------------------------------------------------
def standardize_transaction_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Map raw `india_banking_fraud_realistic_5000.csv` (or already-standardized) columns
    into the canonical 49-feature schema WITHOUT touching or using target/leakage fields.
    Preserves `is_fraud` and `fraud_scenario_label` only as pass-through evaluation columns
    when present.
    """
    df = raw_df.copy()
    n = len(df)

    # Transaction identity & timestamp
    if "transaction_id" not in df.columns:
        df["transaction_id"] = [f"TXN{i+1:07d}" for i in range(n)]
    if "transaction_timestamp" not in df.columns and "event_timestamp" in df.columns:
        df["transaction_timestamp"] = df["event_timestamp"]
    ts = pd.to_datetime(df.get("transaction_timestamp"), errors="coerce")
    df["transaction_timestamp"] = ts.fillna(pd.Timestamp("2026-12-01T12:00:00"))
    df["transaction_timestamp_str"] = df["transaction_timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")

    # Category A — Transaction (1-7)
    if "amount_inr" in df.columns and "transaction_amount" not in df.columns:
        df["transaction_amount"] = df["amount_inr"]
    df["transaction_amount"] = np.maximum(pd.to_numeric(df.get("transaction_amount", 1.0), errors="coerce").fillna(1.0), 1.0)

    if "payment_rail" in df.columns:
        df["transaction_type"] = df["payment_rail"].astype(str).str.upper().str.strip()
    elif "transaction_type" in df.columns:
        df["transaction_type"] = df["transaction_type"].astype(str).str.upper().str.strip()
    else:
        df["transaction_type"] = "UPI"

    if "transaction_channel" not in df.columns:
        df["transaction_channel"] = df["transaction_type"].map(RAIL_TO_CHANNEL).fillna("Mobile")
    else:
        df["transaction_channel"] = df["transaction_channel"].astype(str).str.strip()

    df["transaction_hour"] = df["transaction_timestamp"].dt.hour.astype("int64")
    df["is_weekend"] = (df["transaction_timestamp"].dt.dayofweek >= 5).astype("int64")

    if "merchant_category_code" not in df.columns:
        if "merchant_category" in df.columns:
            df["merchant_category_code"] = df["merchant_category"].astype(str).str.upper().str.strip()
        else:
            df["merchant_category_code"] = "P2P_TRANSFER"

    if "transaction_status" not in df.columns:
        df["transaction_status"] = "APPROVED"
    else:
        df["transaction_status"] = df["transaction_status"].astype(str).str.upper().str.strip()

    # Category B — Customer & Account (8-14)
    df["account_age_days"] = np.maximum(pd.to_numeric(df.get("account_age_days", 365), errors="coerce").fillna(365), 1).astype("int64")

    if "customer_avg_amount_30d" not in df.columns:
        if "customer_avg_amount_30d_inr" in df.columns:
            df["customer_avg_amount_30d"] = df["customer_avg_amount_30d_inr"]
        elif "avg_txn_amount_30d" in df.columns:
            df["customer_avg_amount_30d"] = df["avg_txn_amount_30d"]
        else:
            df["customer_avg_amount_30d"] = df["transaction_amount"]
    df["customer_avg_amount_30d"] = np.maximum(pd.to_numeric(df["customer_avg_amount_30d"], errors="coerce").fillna(df["transaction_amount"]), 1.0)

    if "customer_txn_count_30d" not in df.columns:
        df["customer_txn_count_30d"] = 0
    df["customer_txn_count_30d"] = np.maximum(pd.to_numeric(df["customer_txn_count_30d"], errors="coerce").fillna(0), 0).astype("int64")

    if "customer_avg_balance" not in df.columns:
        if "account_balance_before_inr" in df.columns:
            df["customer_avg_balance"] = df["account_balance_before_inr"]
        else:
            df["customer_avg_balance"] = df["customer_avg_amount_30d"] * 5.0
    df["customer_avg_balance"] = np.maximum(pd.to_numeric(df["customer_avg_balance"], errors="coerce").fillna(0.0), 0.0)

    # Sort chronologically per customer for strictly-prior historical derivations
    df = df.sort_values(["customer_id", "transaction_timestamp", "transaction_id"]).reset_index(drop=True)
    prev_ts = df.groupby("customer_id")["transaction_timestamp"].shift(1)
    hours_since_prev = ((df["transaction_timestamp"] - prev_ts).dt.total_seconds() / 3600.0).clip(lower=0.001)

    if "customer_max_amount_30d" not in df.columns:
        prior_max = df.groupby("customer_id")["transaction_amount"].transform(lambda s: s.shift(1).expanding().max())
        df["customer_max_amount_30d"] = prior_max.fillna(df["customer_avg_amount_30d"])
    df["customer_max_amount_30d"] = np.maximum(pd.to_numeric(df["customer_max_amount_30d"], errors="coerce").fillna(df["customer_avg_amount_30d"]), 1.0)

    if "account_dormant_days" not in df.columns:
        df["account_dormant_days"] = (hours_since_prev / 24.0).fillna(0.0).round(2)
        if "account_dormant_30d_flag" in df.columns:
            flag_d = pd.to_numeric(df["account_dormant_30d_flag"], errors="coerce").fillna(0)
            df["account_dormant_days"] = np.where(flag_d == 1, np.maximum(df["account_dormant_days"], 30.0), df["account_dormant_days"])
    df["account_dormant_days"] = np.maximum(pd.to_numeric(df["account_dormant_days"], errors="coerce").fillna(0.0), 0.0)

    if "customer_risk_score" not in df.columns:
        # Neutral baseline derived strictly from non-target account maturity & balance stress
        acct_risk = np.clip((365.0 - df["account_age_days"].clip(upper=365)) / 365.0, 0.0, 1.0) * 0.35
        bal_stress = np.where(df["customer_avg_balance"] > 0, np.clip(df["customer_avg_amount_30d"] / (df["customer_avg_balance"] + 1.0), 0.0, 1.0), 0.5) * 0.20
        df["customer_risk_score"] = np.clip(acct_risk + bal_stress, 0.0, 1.0).round(3)
    df["customer_risk_score"] = np.clip(pd.to_numeric(df["customer_risk_score"], errors="coerce").fillna(0.1), 0.0, 1.0)

    # Category C — Beneficiary (15-21)
    if "beneficiary_id" not in df.columns:
        df["beneficiary_id"] = "BEN_UNKNOWN"
    df["beneficiary_new_flag"] = pd.to_numeric(df.get("beneficiary_new_flag", 0), errors="coerce").fillna(0).clip(0, 1).astype("int64")
    df["beneficiary_age_days"] = np.maximum(pd.to_numeric(df.get("beneficiary_age_days", 180), errors="coerce").fillna(180), 0).astype("int64")
    df["beneficiary_risk_score"] = np.clip(pd.to_numeric(df.get("beneficiary_risk_score", 0.05), errors="coerce").fillna(0.05), 0.0, 1.0)

    if "beneficiary_unique_customer_count" not in df.columns:
        ben_seen: Dict[str, set] = {}
        ben_uniq_arr = np.ones(len(df), dtype="int64")
        for i, (bid, cid) in enumerate(zip(df["beneficiary_id"].astype(str), df["customer_id"].astype(str))):
            s = ben_seen.get(bid)
            if s is None:
                s = {cid}
                ben_seen[bid] = s
            else:
                s.add(cid)
            ben_uniq_arr[i] = len(s)
        df["beneficiary_unique_customer_count"] = ben_uniq_arr
    df["beneficiary_unique_customer_count"] = np.maximum(pd.to_numeric(df["beneficiary_unique_customer_count"], errors="coerce").fillna(1), 1).astype("int64")

    if "beneficiary_txn_count_24h" not in df.columns or "beneficiary_amount_sum_24h" not in df.columns:
        ben_sorted = df.sort_values(["beneficiary_id", "transaction_timestamp", "transaction_id"])
        cnt_24 = np.zeros(len(ben_sorted), dtype="int64")
        sum_24 = np.zeros(len(ben_sorted), dtype="float64")
        b_ids = ben_sorted["beneficiary_id"].to_numpy()
        b_ts = ben_sorted["transaction_timestamp"].astype("int64").to_numpy() // 10**9
        b_amt = ben_sorted["transaction_amount"].to_numpy(dtype="float64")
        left = 0
        for i in range(len(ben_sorted)):
            if i > 0 and b_ids[i] != b_ids[i - 1]:
                left = i
            while left < i and b_ts[i] - b_ts[left] > 86400:
                left += 1
            cnt_24[i] = i - left
            sum_24[i] = b_amt[left:i].sum()
        ben_sorted["_b_cnt24"] = cnt_24
        ben_sorted["_b_sum24"] = np.round(sum_24, 2)
        ben_lookup = ben_sorted[["transaction_id", "_b_cnt24", "_b_sum24"]]
        df = df.merge(ben_lookup, on="transaction_id", how="left")
        if "beneficiary_txn_count_24h" not in df.columns:
            df["beneficiary_txn_count_24h"] = df["_b_cnt24"].fillna(0).astype("int64")
        if "beneficiary_amount_sum_24h" not in df.columns:
            df["beneficiary_amount_sum_24h"] = df["_b_sum24"].fillna(0.0)
        df = df.drop(columns=["_b_cnt24", "_b_sum24"], errors="ignore")

    if "beneficiary_fraud_report_flag" not in df.columns:
        # Derived strictly from beneficiary watchlist risk score (never from target is_fraud)
        df["beneficiary_fraud_report_flag"] = (df["beneficiary_risk_score"] >= 0.85).astype("int64")

    # Category D — Device & SIM (22-28)
    if "device_id" not in df.columns:
        df["device_id"] = df["device_fingerprint"].astype(str) if "device_fingerprint" in df.columns else "DEV_UNKNOWN"
    df["device_age_days"] = np.maximum(pd.to_numeric(df.get("device_age_days", 180), errors="coerce").fillna(180), 0).astype("int64")
    df["new_device_flag"] = pd.to_numeric(df.get("new_device_flag", 0), errors="coerce").fillna(0).clip(0, 1).astype("int64")
    if "device_customer_count" not in df.columns:
        dev_seen: Dict[str, set] = {}
        dev_uniq_arr = np.ones(len(df), dtype="int64")
        for i, (did, cid) in enumerate(zip(df["device_id"].astype(str), df["customer_id"].astype(str))):
            s = dev_seen.get(did)
            if s is None:
                s = {cid}
                dev_seen[did] = s
            else:
                s.add(cid)
            dev_uniq_arr[i] = len(s)
        df["device_customer_count"] = dev_uniq_arr
    df["sim_change_last_7d_flag"] = pd.to_numeric(df.get("sim_change_last_7d_flag", 0), errors="coerce").fillna(0).clip(0, 1).astype("int64")
    if "device_rooted_flag" not in df.columns:
        df["device_rooted_flag"] = 0
    df["device_rooted_flag"] = pd.to_numeric(df["device_rooted_flag"], errors="coerce").fillna(0).clip(0, 1).astype("int64")
    if "device_behavior_deviation" not in df.columns:
        # Safe proxy when raw telemetry absent: new device + unusual hour
        df["device_behavior_deviation"] = np.clip(
            df["new_device_flag"] * 0.45 + ((df["transaction_hour"] < 6) | (df["transaction_hour"] >= 22)).astype(float) * 0.25,
            0.0,
            1.0,
        ).round(3)

    # Category E — IP, Network & Geo (29-35)
    if "ip_address" not in df.columns:
        df["ip_address"] = df["ip_address_demo"].astype(str) if "ip_address_demo" in df.columns else "198.51.100.1"
    df["ip_reputation_risk_score"] = np.clip(pd.to_numeric(df.get("ip_reputation_risk_score", 0.05), errors="coerce").fillna(0.05), 0.0, 1.0)
    df["vpn_proxy_flag"] = pd.to_numeric(df.get("vpn_proxy_flag", 0), errors="coerce").fillna(0).clip(0, 1).astype("int64")

    if "transaction_origin_state" not in df.columns:
        if "transaction_city" in df.columns:
            df["transaction_origin_state"] = df["transaction_city"].map(map_city_to_state)
        elif "state_origin" in df.columns:
            df["transaction_origin_state"] = df["state_origin"].astype(str)
        else:
            df["transaction_origin_state"] = "Maharashtra"
    if "customer_home_state" not in df.columns:
        if "customer_home_city" in df.columns:
            df["customer_home_state"] = df["customer_home_city"].map(map_city_to_state)
        elif "state_destination" in df.columns:
            df["customer_home_state"] = df["state_destination"].astype(str)
        else:
            df["customer_home_state"] = df["transaction_origin_state"]

    if "geo_distance_km" not in df.columns:
        prev_state = df.groupby("customer_id")["transaction_origin_state"].shift(1).fillna(df["customer_home_state"])
        df["geo_distance_km"] = [
            distance_between_states_km(a, b) for a, b in zip(prev_state, df["transaction_origin_state"])
        ]
    df["geo_distance_km"] = np.maximum(pd.to_numeric(df["geo_distance_km"], errors="coerce").fillna(0.0), 0.0)

    if "geo_velocity_kmph" not in df.columns:
        hrs = hours_since_prev.fillna(24.0).clip(lower=0.05)
        df["geo_velocity_kmph"] = np.where(df["geo_distance_km"] > 0, (df["geo_distance_km"] / hrs).clip(upper=5000.0), 0.0).round(2)
    df["geo_velocity_kmph"] = np.maximum(pd.to_numeric(df["geo_velocity_kmph"], errors="coerce").fillna(0.0), 0.0)

    # Category F — Authentication & Security (36-42)
    combined_fail = pd.to_numeric(df.get("failed_auth_attempts_last_1h", 0), errors="coerce").fillna(0).astype("int64")
    if "failed_login_attempts_1h" not in df.columns:
        df["failed_login_attempts_1h"] = (combined_fail // 2).astype("int64")
    if "failed_otp_attempts_1h" not in df.columns:
        df["failed_otp_attempts_1h"] = (combined_fail - (combined_fail // 2)).astype("int64")
    if "failed_pin_attempts_1h" not in df.columns:
        df["failed_pin_attempts_1h"] = 0
    if "authentication_method" not in df.columns:
        df["authentication_method"] = np.where(
            df["transaction_type"] == "ATM", "PIN",
            np.where(df["transaction_type"].isin(["UPI", "IMPS"]), "MPIN", "OTP"),
        )
    if "mfa_success_flag" not in df.columns:
        auth_st = df.get("authentication_status", pd.Series(["SUCCESS"] * len(df))).astype(str).str.upper()
        df["mfa_success_flag"] = np.where(auth_st.isin(["FAILED", "DECLINED"]), 0, 1).astype("int64")
    if "password_reset_last_24h_flag" not in df.columns:
        df["password_reset_last_24h_flag"] = 0
    if "account_access_change_flag" not in df.columns:
        df["account_access_change_flag"] = df["sim_change_last_7d_flag"].astype("int64")

    # Category G — Velocity & Behavioural (43-49)
    # Strictly prior sliding windows per customer (5m = 300s, 1h = 3600s)
    c_ids = df["customer_id"].to_numpy()
    c_ts = df["transaction_timestamp"].astype("int64").to_numpy() // 10**9
    c_amt = df["transaction_amount"].to_numpy(dtype="float64")
    c_ben = df["beneficiary_id"].astype(str).to_numpy()
    c_stat = df["transaction_status"].astype(str).to_numpy()

    v_cnt_5m = np.zeros(len(df), dtype="int64")
    v_sum_5m = np.zeros(len(df), dtype="float64")
    v_cnt_1h = np.zeros(len(df), dtype="int64")
    v_sum_1h = np.zeros(len(df), dtype="float64")
    v_uniq_ben_1h = np.zeros(len(df), dtype="int64")
    v_decl_1h = np.zeros(len(df), dtype="int64")

    l5 = 0
    l1 = 0
    for i in range(len(df)):
        if i > 0 and c_ids[i] != c_ids[i - 1]:
            l5 = i
            l1 = i
        while l5 < i and c_ts[i] - c_ts[l5] > 300:
            l5 += 1
        while l1 < i and c_ts[i] - c_ts[l1] > 3600:
            l1 += 1
        v_cnt_5m[i] = (i - l5) + 1
        v_sum_5m[i] = c_amt[l5:i].sum() + c_amt[i]
        v_cnt_1h[i] = (i - l1) + 1
        v_sum_1h[i] = c_amt[l1:i].sum() + c_amt[i]
        v_uniq_ben_1h[i] = len(set(c_ben[l1 : i + 1]))
        v_decl_1h[i] = int((c_stat[l1:i] == "DECLINED").sum())

    if "txn_count_last_5m" in df.columns:
        df["txn_count_5m"] = np.maximum(v_cnt_5m, pd.to_numeric(df["txn_count_last_5m"], errors="coerce").fillna(0).astype("int64") + 1)
    elif "txn_count_5m" not in df.columns:
        df["txn_count_5m"] = v_cnt_5m
    df["txn_count_1h"] = df["txn_count_1h"] if "txn_count_1h" in df.columns else v_cnt_1h
    df["amount_sum_5m"] = df["amount_sum_5m"] if "amount_sum_5m" in df.columns else np.round(v_sum_5m, 2)
    df["amount_sum_1h"] = df["amount_sum_1h"] if "amount_sum_1h" in df.columns else np.round(v_sum_1h, 2)
    df["amount_to_avg_ratio"] = (df["transaction_amount"] / (df["customer_avg_amount_30d"] + 1.0)).round(4)
    df["unique_beneficiaries_1h"] = df["unique_beneficiaries_1h"] if "unique_beneficiaries_1h" in df.columns else v_uniq_ben_1h
    df["declined_txn_count_1h"] = df["declined_txn_count_1h"] if "declined_txn_count_1h" in df.columns else v_decl_1h

    # Ensure clean string/numeric dtypes across all 49 columns
    for c in CATEGORICAL_FEATURES + ENTITY_ID_FEATURES:
        df[c] = df[c].fillna("UNKNOWN").astype(str)
    for c in NUMERICAL_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    df["transaction_timestamp"] = df["transaction_timestamp_str"]
    df = df.drop(columns=["transaction_timestamp_str"], errors="ignore")
    return df


def engineer_fraud_features(input_df: pd.DataFrame) -> pd.DataFrame:
    """Canonical batch Pandas feature builder returning all 49 features (plus keys/target pass-through)."""
    return standardize_transaction_df(input_df)


def combine_transaction_with_lakebase_profile(
    incoming_txn: Dict[str, Any],
    lakebase_profile: Dict[str, Any],
    beneficiary_profile: Optional[Dict[str, Any]] = None,
    device_profile: Optional[Dict[str, Any]] = None,
    ip_profile: Optional[Dict[str, Any]] = None,
    velocity_stats: Optional[Dict[str, Any]] = None,
    window_txn_increment: int = 0,
) -> Dict[str, Any]:
    """
    Combine a live incoming transaction + Lakebase customer profile + risk intelligence
    reference profiles + real-time rolling velocity into the exact 49-feature dict.
    """
    ben = beneficiary_profile or {}
    dev = device_profile or {}
    ip = ip_profile or {}
    vel = velocity_stats or {}

    ts = pd.to_datetime(incoming_txn.get("transaction_timestamp"), errors="coerce")
    if pd.isna(ts):
        ts = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)

    amt = max(_safe_float(incoming_txn, "transaction_amount", 1.0), 1.0)
    txn_type = str(incoming_txn.get("transaction_type") or "UPI").upper().strip()
    txn_channel = str(incoming_txn.get("transaction_channel") or RAIL_TO_CHANNEL.get(txn_type, "Mobile")).strip()
    mcc = str(incoming_txn.get("merchant_category_code") or "P2P_TRANSFER").upper().strip()
    txn_status = str(incoming_txn.get("transaction_status") or "APPROVED").upper().strip()
    orig_state = str(incoming_txn.get("transaction_origin_state") or lakebase_profile.get("customer_home_state") or "Maharashtra")
    home_state = str(lakebase_profile.get("customer_home_state") or orig_state)

    avg_30d = max(_safe_float(lakebase_profile, "customer_avg_amount_30d", amt), 1.0)
    max_30d = max(_safe_float(lakebase_profile, "customer_max_amount_30d", avg_30d), 1.0)
    cnt_30d = max(_safe_int(lakebase_profile, "customer_txn_count_30d", 0) + int(window_txn_increment), 0)
    avg_bal = max(_safe_float(lakebase_profile, "customer_avg_balance", avg_30d * 5.0), 0.0)
    acct_age = max(_safe_int(lakebase_profile, "account_age_days", 365), 1)
    dormant_days = max(_safe_float(incoming_txn, "account_dormant_days", _safe_float(lakebase_profile, "account_dormant_days", 0.0)), 0.0)
    cust_risk = min(1.0, max(0.0, _safe_float(lakebase_profile, "customer_risk_score", 0.1)))

    # Beneficiary (prefer explicit live input / reference profile)
    ben_new = _safe_int(incoming_txn, "beneficiary_new_flag", _safe_int(ben, "beneficiary_new_flag", 0))
    ben_age = max(_safe_int(incoming_txn, "beneficiary_age_days", _safe_int(ben, "beneficiary_age_days", 180)), 0)
    ben_cnt_24h = max(_safe_int(incoming_txn, "beneficiary_txn_count_24h", _safe_int(ben, "beneficiary_txn_count_24h", 0)), 0)
    ben_sum_24h = max(_safe_float(incoming_txn, "beneficiary_amount_sum_24h", _safe_float(ben, "beneficiary_amount_sum_24h", 0.0)), 0.0)
    ben_uniq = max(_safe_int(incoming_txn, "beneficiary_unique_customer_count", _safe_int(ben, "beneficiary_unique_customer_count", 1)), 1)
    ben_risk = min(1.0, max(0.0, _safe_float(incoming_txn, "beneficiary_risk_score", _safe_float(ben, "beneficiary_risk_score", 0.05))))
    ben_report = 1 if (_safe_int(incoming_txn, "beneficiary_fraud_report_flag", _safe_int(ben, "beneficiary_fraud_report_flag", 0)) == 1) else 0

    # Device & SIM
    dev_id = str(incoming_txn.get("device_id") or dev.get("device_id") or "DEV_UNKNOWN")
    dev_age = max(_safe_int(incoming_txn, "device_age_days", _safe_int(dev, "device_age_days", 180)), 0)
    new_dev = _safe_int(incoming_txn, "new_device_flag", 0)
    dev_custs = max(_safe_int(incoming_txn, "device_customer_count", _safe_int(dev, "device_customer_count", 1)), 1)
    sim_chg = _safe_int(incoming_txn, "sim_change_last_7d_flag", _safe_int(lakebase_profile, "sim_change_last_7d_flag", 0))
    dev_rooted = _safe_int(incoming_txn, "device_rooted_flag", _safe_int(dev, "device_rooted_flag", 0))
    dev_beh = min(1.0, max(0.0, _safe_float(incoming_txn, "device_behavior_deviation", _safe_float(dev, "device_behavior_deviation", 0.1 if new_dev == 0 else 0.65))))

    # IP & Geo
    ip_addr = str(incoming_txn.get("ip_address") or ip.get("ip_address") or "198.51.100.1")
    ip_risk = min(1.0, max(0.0, _safe_float(incoming_txn, "ip_reputation_risk_score", _safe_float(ip, "ip_reputation_risk_score", 0.05))))
    vpn = _safe_int(incoming_txn, "vpn_proxy_flag", _safe_int(ip, "vpn_proxy_flag", 0))
    geo_dist = max(_safe_float(incoming_txn, "geo_distance_km", distance_between_states_km(home_state, orig_state)), 0.0)
    geo_vel = max(_safe_float(incoming_txn, "geo_velocity_kmph", 0.0 if geo_dist == 0 else round(geo_dist / 2.0, 2)), 0.0)

    # Auth & Security
    fail_login = max(_safe_int(incoming_txn, "failed_login_attempts_1h", _safe_int(lakebase_profile, "failed_login_attempts_1h", 0)), 0)
    fail_otp = max(_safe_int(incoming_txn, "failed_otp_attempts_1h", _safe_int(lakebase_profile, "failed_otp_attempts_1h", 0)), 0)
    fail_pin = max(_safe_int(incoming_txn, "failed_pin_attempts_1h", _safe_int(lakebase_profile, "failed_pin_attempts_1h", 0)), 0)
    auth_method = str(incoming_txn.get("authentication_method") or ("PIN" if txn_type == "ATM" else "MPIN" if txn_type in ("UPI", "IMPS") else "OTP")).upper()
    mfa_ok = _safe_int(incoming_txn, "mfa_success_flag", 1)
    pw_reset = _safe_int(incoming_txn, "password_reset_last_24h_flag", _safe_int(lakebase_profile, "password_reset_last_24h_flag", 0))
    acct_chg = _safe_int(incoming_txn, "account_access_change_flag", _safe_int(lakebase_profile, "account_access_change_flag", sim_chg))

    # Velocity (prefer real-time window stats when supplied)
    cnt_5m = max(_safe_int(incoming_txn, "txn_count_5m", _safe_int(vel, "txn_count_5m", max(1, window_txn_increment))), 1)
    cnt_1h = max(_safe_int(incoming_txn, "txn_count_1h", _safe_int(vel, "txn_count_1h", cnt_5m)), cnt_5m)
    sum_5m = max(_safe_float(incoming_txn, "amount_sum_5m", _safe_float(vel, "amount_sum_5m", amt)), amt)
    sum_1h = max(_safe_float(incoming_txn, "amount_sum_1h", _safe_float(vel, "amount_sum_1h", sum_5m)), sum_5m)
    uniq_ben_1h = max(_safe_int(incoming_txn, "unique_beneficiaries_1h", _safe_int(vel, "unique_beneficiaries_1h", 1)), 1)
    decl_1h = max(_safe_int(incoming_txn, "declined_txn_count_1h", _safe_int(vel, "declined_txn_count_1h", 0)), 0)

    return {
        # A — Transaction (1-7)
        "transaction_amount": round(amt, 2),
        "transaction_type": txn_type,
        "transaction_channel": txn_channel,
        "transaction_hour": int(ts.hour),
        "is_weekend": int(ts.dayofweek >= 5),
        "merchant_category_code": mcc,
        "transaction_status": txn_status,
        # B — Customer & Account (8-14)
        "account_age_days": acct_age,
        "customer_avg_amount_30d": round(avg_30d, 2),
        "customer_max_amount_30d": round(max_30d, 2),
        "customer_txn_count_30d": cnt_30d,
        "customer_avg_balance": round(avg_bal, 2),
        "account_dormant_days": round(dormant_days, 2),
        "customer_risk_score": round(cust_risk, 3),
        # C — Beneficiary (15-21)
        "beneficiary_new_flag": int(bool(ben_new)),
        "beneficiary_age_days": ben_age,
        "beneficiary_txn_count_24h": ben_cnt_24h,
        "beneficiary_amount_sum_24h": round(ben_sum_24h, 2),
        "beneficiary_unique_customer_count": ben_uniq,
        "beneficiary_risk_score": round(ben_risk, 3),
        "beneficiary_fraud_report_flag": ben_report,
        # D — Device & SIM (22-28)
        "device_id": dev_id,
        "device_age_days": dev_age,
        "new_device_flag": int(bool(new_dev)),
        "device_customer_count": dev_custs,
        "sim_change_last_7d_flag": int(bool(sim_chg)),
        "device_rooted_flag": int(bool(dev_rooted)),
        "device_behavior_deviation": round(dev_beh, 3),
        # E — IP, Network & Geo (29-35)
        "ip_address": ip_addr,
        "ip_reputation_risk_score": round(ip_risk, 3),
        "vpn_proxy_flag": int(bool(vpn)),
        "transaction_origin_state": orig_state,
        "customer_home_state": home_state,
        "geo_distance_km": round(geo_dist, 2),
        "geo_velocity_kmph": round(geo_vel, 2),
        # F — Auth & Security (36-42)
        "failed_login_attempts_1h": fail_login,
        "failed_otp_attempts_1h": fail_otp,
        "failed_pin_attempts_1h": fail_pin,
        "authentication_method": auth_method,
        "mfa_success_flag": int(bool(mfa_ok)),
        "password_reset_last_24h_flag": int(bool(pw_reset)),
        "account_access_change_flag": int(bool(acct_chg)),
        # G — Velocity & Behavioural (43-49)
        "txn_count_5m": cnt_5m,
        "txn_count_1h": cnt_1h,
        "amount_sum_5m": round(sum_5m, 2),
        "amount_sum_1h": round(sum_1h, 2),
        "amount_to_avg_ratio": round(amt / (avg_30d + 1.0), 4),
        "unique_beneficiaries_1h": uniq_ben_1h,
        "declined_txn_count_1h": decl_1h,
    }


def engineer_fraud_features_spark(spark_df):
    """
    Distributed PySpark equivalent for core derived features across the 49-feature schema.
    Computes temporal, ratio, and safety clipping without collecting to driver memory.
    """
    from pyspark.sql import functions as F

    ts_col = F.coalesce(F.to_timestamp(F.col("transaction_timestamp")), F.to_timestamp(F.lit("2026-12-01T12:00:00")))
    out = (
        spark_df
        .withColumn("_ts", ts_col)
        .withColumn("transaction_hour", F.hour("_ts").cast("bigint"))
        .withColumn("is_weekend", F.when(F.dayofweek("_ts").isin([1, 7]), 1).otherwise(0).cast("bigint"))
        .withColumn("transaction_amount", F.greatest(F.col("transaction_amount").cast("double"), F.lit(1.0)))
        .withColumn("customer_avg_amount_30d", F.greatest(F.col("customer_avg_amount_30d").cast("double"), F.lit(1.0)))
        .withColumn("account_age_days", F.greatest(F.col("account_age_days").cast("bigint"), F.lit(1).cast("bigint")))
        .withColumn("amount_to_avg_ratio", F.round(F.col("transaction_amount") / (F.col("customer_avg_amount_30d") + F.lit(1.0)), 4))
        .withColumn("beneficiary_risk_score", F.least(F.greatest(F.col("beneficiary_risk_score").cast("double"), F.lit(0.0)), F.lit(1.0)))
        .withColumn("ip_reputation_risk_score", F.least(F.greatest(F.col("ip_reputation_risk_score").cast("double"), F.lit(0.0)), F.lit(1.0)))
        .drop("_ts")
    )
    return out
