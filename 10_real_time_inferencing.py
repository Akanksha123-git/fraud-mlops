# Databricks notebook source
# MAGIC %md
# MAGIC # Real-Time Fraud Inference (49 Features + FR001–FR015 Rule Engine + ML Serving)
# MAGIC
# MAGIC ## Purpose
# MAGIC 1. Accepts an incoming live transaction via widgets (including beneficiary, device, SIM, IP, auth, and security signals).
# MAGIC 2. Looks up customer baseline from **Lakebase Online Feature Store** + entity risk intelligence from `beneficiary_risk_profiles`, `device_risk_profiles`, `ip_risk_profiles`, and active rules from `fraud_rule_config`.
# MAGIC 3. Builds the canonical **49-feature payload**, calls **`fraud_detection_endpoint_pit`**, AND evaluates all **15 combined fraud rules (`FR001`–`FR015`)** with capped **0–100 weighted rule risk score**.
# MAGIC 4. Displays `ML Probability + Rule Risk Score + Triggered Rule IDs + Final Combined Decision`.
# MAGIC 5. Persists the audit record to `real_time_fraud_predictions`, rule hits to `fraud_rule_results`, and raw event to `raw_transactions`.
# MAGIC

# COMMAND ----------

# MAGIC %pip install databricks-feature-engineering --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import json, os, sys, uuid, requests
import pandas as pd
from pyspark.sql import functions as F
from mlflow.tracking import MlflowClient

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")
dbutils.widgets.text("catalog_name", "workspace", "Catalog Name")
dbutils.widgets.text("schema_name", "default", "Schema Name")
dbutils.widgets.text("frontend_dir", "/Workspace/Users/akanksha.mhase@hoonartek.com/frontend", "Frontend dir (fraud_features.py)")
catalog = dbutils.widgets.get("catalog_name").strip()
schema = dbutils.widgets.get("schema_name").strip()
frontend_dir = dbutils.widgets.get("frontend_dir").strip()

_ff_candidates = [frontend_dir]
try:
    _nb_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
    _nb_dir = os.path.dirname(_nb_path if _nb_path.startswith("/Workspace") else f"/Workspace{_nb_path}")
    _ff_candidates.extend([os.path.join(_nb_dir, "frontend"), _nb_dir, os.path.join(os.path.dirname(_nb_dir), "frontend")])
except Exception:
    pass
_ff_candidates.extend([os.path.join(os.getcwd(), "frontend"), os.getcwd(), os.path.dirname(os.getcwd())])
_ff_found = next((p for p in _ff_candidates if p and os.path.exists(os.path.join(p, "fraud_features.py"))), None)
if _ff_found is None:
    raise FileNotFoundError(
        "Could not find fraud_features.py. Upload frontend/fraud_features.py next to this notebook or set the frontend_dir widget. Searched: "
        + ", ".join(dict.fromkeys(str(p) for p in _ff_candidates if p))
    )
if _ff_found not in sys.path:
    sys.path.insert(0, _ff_found)
import fraud_features as ff

# Incoming transaction widgets
dbutils.widgets.text("customer_id", "CUST00061", "Customer ID")
dbutils.widgets.text("transaction_amount", "250000", "Amount (INR)")
dbutils.widgets.dropdown("transaction_type", "IMPS", ff.TRANSACTION_TYPES, "Payment Rail / Type")
dbutils.widgets.text("transaction_channel", "Mobile", "Channel")
dbutils.widgets.dropdown("merchant_category_code", "P2P_TRANSFER", ff.MCC_CATEGORIES, "MCC")
dbutils.widgets.dropdown("transaction_origin_state", "Delhi", ff.STATES, "Origin State")
dbutils.widgets.dropdown("beneficiary_new_flag", "1", ["0", "1"], "New Beneficiary?")
dbutils.widgets.text("beneficiary_age_days", "1", "Beneficiary Age (days)")
dbutils.widgets.dropdown("new_device_flag", "1", ["0", "1"], "New Device?")
dbutils.widgets.dropdown("sim_change_last_7d_flag", "1", ["0", "1"], "SIM Changed (7d)?")
dbutils.widgets.dropdown("password_reset_last_24h_flag", "1", ["0", "1"], "Password Reset (24h)?")
dbutils.widgets.text("failed_otp_attempts_1h", "3", "Failed OTP (1h)")
dbutils.widgets.text("ip_reputation_risk_score", "0.85", "IP Risk Score (0-1)")
dbutils.widgets.dropdown("vpn_proxy_flag", "1", ["0", "1"], "VPN/Proxy?")
dbutils.widgets.text("beneficiary_id", "", "Beneficiary ID (optional risk lookup)")
dbutils.widgets.text("device_id", "", "Device ID (optional risk lookup)")
dbutils.widgets.text("ip_address", "203.0.113.45", "IP Address (optional risk lookup)")
dbutils.widgets.text("txn_count_5m", "6", "Txns in 5m")
dbutils.widgets.text("model_alias", "champion", "Served Model Alias (audit label)")

ONLINE_TABLE = f"{catalog}.{schema}.transactions_fraud_detection_online_features"
RULE_CONFIG_TABLE = f"{catalog}.{schema}.fraud_rule_config"
RULE_RESULTS_TABLE = f"{catalog}.{schema}.fraud_rule_results"
PREDICTIONS_TABLE = f"{catalog}.{schema}.real_time_fraud_predictions"
RAW_TXN_TABLE = f"{catalog}.{schema}.raw_transactions"
MODEL_NAME = f"{catalog}.{schema}.fraud_transaction_binary_classifier"
SERVING_ENDPOINT_NAME = "fraud_detection_endpoint_pit"

ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
SERVING_URL = f"{ctx.apiUrl().get().rstrip('/')}/serving-endpoints/{SERVING_ENDPOINT_NAME}/invocations"
HEADERS = {"Authorization": f"Bearer {ctx.apiToken().get()}", "Content-Type": "application/json"}
print(f"✓ Ready to score on {SERVING_ENDPOINT_NAME}")


# COMMAND ----------

# 1. Strict Lakebase online customer lookup
cid = dbutils.widgets.get("customer_id").strip()
cust_df = spark.table(ONLINE_TABLE).filter(F.col("customer_id") == cid)
if cust_df.count() == 0:
    raise ValueError(f"Customer '{cid}' not found in {ONLINE_TABLE}.")
lakebase_profile = cust_df.limit(1).toPandas().iloc[0].to_dict()

# Load active rule weights/thresholds from Unity Catalog
rule_cfg = spark.table(RULE_CONFIG_TABLE).toPandas().to_dict(orient="records") if spark.catalog.tableExists(RULE_CONFIG_TABLE) else ff.DEFAULT_RULE_CONFIG

# Look up real entity risk profiles (eliminates hardcoded default skew in real-time inference!)
def _lookup_profile(tbl_name: str, pk_col: str, pk_val: str):
    if not pk_val or not spark.catalog.tableExists(tbl_name):
        return None
    _r = spark.table(tbl_name).filter(F.col(pk_col) == pk_val).limit(1).toPandas()
    return _r.iloc[0].to_dict() if not _r.empty else None

# 2. Build incoming live transaction + combine into 49 features
now_ts = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%dT%H:%M:%S")
txn_id = f"RT-{uuid.uuid4().hex[:10].upper()}"
amt = float(dbutils.widgets.get("transaction_amount"))
cnt_5m = int(dbutils.widgets.get("txn_count_5m"))
ben_id = dbutils.widgets.get("beneficiary_id").strip() or f"BEN_LIVE_{txn_id[-4:]}"
dev_id = dbutils.widgets.get("device_id").strip() or f"DEV_LIVE_{txn_id[-4:]}"
ip_addr = dbutils.widgets.get("ip_address").strip() or "203.0.113.45"

ben_prof = _lookup_profile(f"{catalog}.{schema}.beneficiary_risk_profiles", "beneficiary_id", ben_id)
dev_prof = _lookup_profile(f"{catalog}.{schema}.device_risk_profiles", "device_id", dev_id)
ip_prof = _lookup_profile(f"{catalog}.{schema}.ip_risk_profiles", "ip_address", ip_addr)

orig_state = dbutils.widgets.get("transaction_origin_state").strip()
home_state = str(lakebase_profile.get("customer_home_state", orig_state))
geo_dist = ff.distance_between_states_km(home_state, orig_state)

incoming_txn = {
    "transaction_id": txn_id,
    "customer_id": cid,
    "transaction_timestamp": now_ts,
    "transaction_amount": amt,
    "transaction_type": dbutils.widgets.get("transaction_type").strip(),
    "transaction_channel": dbutils.widgets.get("transaction_channel").strip(),
    "merchant_category_code": dbutils.widgets.get("merchant_category_code").strip(),
    "transaction_status": "APPROVED",
    "beneficiary_id": ben_id,
    "beneficiary_new_flag": int(dbutils.widgets.get("beneficiary_new_flag")),
    "beneficiary_age_days": int(dbutils.widgets.get("beneficiary_age_days")),
    "device_id": dev_id,
    "new_device_flag": int(dbutils.widgets.get("new_device_flag")),
    "sim_change_last_7d_flag": int(dbutils.widgets.get("sim_change_last_7d_flag")),
    "password_reset_last_24h_flag": int(dbutils.widgets.get("password_reset_last_24h_flag")),
    "account_access_change_flag": int(dbutils.widgets.get("sim_change_last_7d_flag")),
    "failed_login_attempts_1h": int(lakebase_profile.get("failed_login_attempts_1h", 0)),
    "failed_otp_attempts_1h": int(dbutils.widgets.get("failed_otp_attempts_1h")),
    "failed_pin_attempts_1h": int(lakebase_profile.get("failed_pin_attempts_1h", 0)),
    "mfa_success_flag": 1,
    "ip_address": ip_addr,
    "ip_reputation_risk_score": float(dbutils.widgets.get("ip_reputation_risk_score")),
    "vpn_proxy_flag": int(dbutils.widgets.get("vpn_proxy_flag")),
    "transaction_origin_state": orig_state,
    "geo_distance_km": geo_dist,
    "txn_count_5m": cnt_5m,
    "txn_count_1h": max(cnt_5m, 6),
    "amount_sum_5m": amt,
    "amount_sum_1h": amt,
}

features_49 = ff.combine_transaction_with_lakebase_profile(
    incoming_txn=incoming_txn,
    lakebase_profile=lakebase_profile,
    beneficiary_profile=ben_prof,
    device_profile=dev_prof,
    ip_profile=ip_prof,
)

# Check if served model publishes a calibrated optimal_threshold tag
model_alias_val = dbutils.widgets.get("model_alias").strip()
opt_thr = ff.FRAUD_PROB_THRESHOLD
try:
    _mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, model_alias_val)
    if _mv.tags and "optimal_threshold" in _mv.tags:
        opt_thr = float(_mv.tags["optimal_threshold"])
        print(f"✓ Using calibrated optimal_threshold={opt_thr:.4f} from {MODEL_NAME}@{model_alias_val} v{_mv.version}")
except Exception:
    pass

# 3. Call ML Serving Endpoint + FR001-FR015 Rule Engine
_lookup_cols = set(ff.ENTITY_ID_FEATURES) | set(ff.ROLLING_FEATURE_COLUMNS) | {"account_age_days", "customer_avg_balance", "customer_risk_score", "customer_home_state"}
endpoint_req = {"customer_id": cid, "transaction_timestamp": now_ts, **{k: v for k, v in features_49.items() if k not in _lookup_cols}}
resp = requests.post(SERVING_URL, headers=HEADERS, json={"dataframe_records": [endpoint_req]}, timeout=300)
if resp.status_code != 200:
    raise RuntimeError(f"Serving error ({resp.status_code}): {resp.text[:500]}")
ml_verdict, ml_prob = ff.parse_endpoint_prediction(resp.json()["predictions"][0])
if ml_prob is not None:
    if ml_prob >= opt_thr:
        ml_verdict = "FRAUD"
    elif ml_prob >= max(0.20, opt_thr * 0.6):
        ml_verdict = "SUSPICIOUS"
    else:
        ml_verdict = "LEGITIMATE"

rule_eval = ff.evaluate_fraud_rules(features_49, rule_config=rule_cfg)
combined = ff.combine_ml_and_rule_decision(ml_prob, ml_verdict, rule_eval)

print("=" * 72)
print("  FRAUD INVESTIGATION RESULT (ML + FR001-FR015 RULE ENGINE)")
print("=" * 72)
print(f"  Transaction ID     : {txn_id}")
print(f"  Customer           : {lakebase_profile.get('customer_name', cid)} ({cid})")
print(f"  Transaction Amount : ₹{amt:,.2f}")
print(f"  ML Probability     : {f'{ml_prob:.2%}' if ml_prob is not None else 'N/A'} ({combined['ml_decision']})")
print(f"  Rule Risk Score    : {rule_eval['rule_risk_score']} / 100  [{rule_eval['rule_risk_band']}] — {rule_eval['rule_action']}")
print(f"  Triggered Rules    : {', '.join(rule_eval['triggered_rule_ids']) or 'NONE'}")
print(f"  FINAL DECISION     : {combined['final_decision']} ({combined['final_verdict']})")
print("=" * 72)
for r in rule_eval["rule_results"]:
    if r["triggered"]:
        print(f"   • {r['rule_id']} (+{r['points']}) — {r['rule_name']}: {r['reason']}")


# COMMAND ----------

# 4. Persist audit prediction, rule hits, and raw transaction event
audit_row = {
    "transaction_id": txn_id,
    "customer_id": cid,
    "customer_name": str(lakebase_profile.get("customer_name", cid)),
    "transaction_timestamp": now_ts,
    "transaction_amount": float(amt),
    "transaction_type": features_49["transaction_type"],
    "transaction_channel": features_49["transaction_channel"],
    "merchant_category_code": features_49["merchant_category_code"],
    "transaction_origin_state": features_49["transaction_origin_state"],
    "customer_home_state": features_49["customer_home_state"],
    "ml_fraud_probability": float(ml_prob) if ml_prob is not None else float(1.0 if ml_verdict == "FRAUD" else 0.0),
    "rule_risk_score": int(rule_eval["rule_risk_score"]),
    "rule_risk_band": rule_eval["rule_risk_band"],
    "triggered_rule_ids": rule_eval["triggered_rule_summary"],
    "ml_decision": combined["ml_decision"],
    "rule_decision": combined["rule_decision"],
    "final_decision": combined["final_decision"],
    "prediction_label": combined["final_verdict"],
    "risk_level": rule_eval["rule_risk_band"],
    "model_name": MODEL_NAME,
    "model_alias": dbutils.widgets.get("model_alias").strip(),
    "decision_timestamp": pd.Timestamp.now(tz="Asia/Kolkata").isoformat(),
}
spark.createDataFrame(pd.DataFrame([audit_row])).write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(PREDICTIONS_TABLE)

hit_rows = [{
    "transaction_id": txn_id, "customer_id": cid, "rule_id": r["rule_id"],
    "rule_name": r["rule_name"], "category": r["category"], "points": int(r["points"]),
    "suggested_action": r["suggested_action"], "reason": r["reason"],
    "decision_timestamp": audit_row["decision_timestamp"],
} for r in rule_eval["rule_results"] if r["triggered"]]
if hit_rows:
    spark.createDataFrame(pd.DataFrame(hit_rows)).write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(RULE_RESULTS_TABLE)

raw_event = {
    "transaction_id": txn_id, "customer_id": cid, "customer_name": str(lakebase_profile.get("customer_name", cid)),
    "transaction_timestamp": pd.to_datetime(now_ts).to_pydatetime(),
    "beneficiary_id": str(incoming_txn["beneficiary_id"]),
    **{k: features_49[k] for k in [
        "transaction_amount", "transaction_type", "transaction_channel", "merchant_category_code",
        "transaction_status", "beneficiary_new_flag", "beneficiary_age_days",
        "device_id", "device_age_days", "new_device_flag", "sim_change_last_7d_flag",
        "device_rooted_flag", "device_behavior_deviation", "ip_address", "vpn_proxy_flag",
        "transaction_origin_state", "customer_home_state", "authentication_method",
        "mfa_success_flag", "failed_login_attempts_1h", "failed_otp_attempts_1h",
        "failed_pin_attempts_1h", "password_reset_last_24h_flag", "account_access_change_flag",
    ]},
}
raw_df = pd.DataFrame([raw_event])
raw_df = raw_df[[c for c in spark.table(RAW_TXN_TABLE).columns if c in raw_df.columns]]
spark.createDataFrame(raw_df).write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(RAW_TXN_TABLE)
print(f"✓ Persisted prediction, {len(hit_rows)} rule hit(s), and raw transaction {txn_id}.")
