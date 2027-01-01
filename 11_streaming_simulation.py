# Databricks notebook source
# MAGIC %md
# MAGIC # Streaming Real-Time Fraud Simulation (FR001–FR015 + ML Serving)
# MAGIC
# MAGIC Simulates a multi-scenario live transaction stream (Velocity Burst, SIM Swap, Account Takeover, Credential Attack, Mule Account, Geo Anomaly, Genuine), evaluates each transaction with the **FR001–FR015 weighted rule engine** AND **`fraud_detection_endpoint_pit`**, and persists results to `workspace.default.fraud_predictions` and `fraud_rule_results`.
# MAGIC

# COMMAND ----------

# MAGIC %pip install databricks-feature-engineering --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import os, sys, uuid, requests
import numpy as np
import pandas as pd
from pyspark.sql import functions as F

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")
dbutils.widgets.text("catalog_name", "workspace", "Catalog Name")
dbutils.widgets.text("schema_name", "default", "Schema Name")
dbutils.widgets.text("customer_id", "CUST00061", "Target Customer ID")
dbutils.widgets.dropdown("write_to_raw_transactions", "false", ["false", "true"], "Persist burst to raw_transactions")
dbutils.widgets.text("frontend_dir", "/Workspace/Users/akanksha.mhase@hoonartek.com/frontend", "Frontend dir (fraud_features.py)")
catalog = dbutils.widgets.get("catalog_name").strip()
schema = dbutils.widgets.get("schema_name").strip()
target_cid = dbutils.widgets.get("customer_id").strip()
WRITE_TO_RAW = dbutils.widgets.get("write_to_raw_transactions").strip().lower() == "true"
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

ONLINE_TABLE = f"{catalog}.{schema}.transactions_fraud_detection_online_features"
RULE_CONFIG_TABLE = f"{catalog}.{schema}.fraud_rule_config"
RULE_RESULTS_TABLE = f"{catalog}.{schema}.fraud_rule_results"
OUTPUT_TABLE = f"{catalog}.{schema}.fraud_predictions"
SERVING_ENDPOINT_NAME = "fraud_detection_endpoint_pit"

ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
SERVING_URL = f"{ctx.apiUrl().get().rstrip('/')}/serving-endpoints/{SERVING_ENDPOINT_NAME}/invocations"
HEADERS = {"Authorization": f"Bearer {ctx.apiToken().get()}", "Content-Type": "application/json"}

_cust_df = spark.table(ONLINE_TABLE).filter(F.col("customer_id") == target_cid)
if _cust_df.count() == 0:
    raise ValueError(f"Customer '{target_cid}' not found in {ONLINE_TABLE}.")
prof = _cust_df.limit(1).toPandas().iloc[0].to_dict()
rule_cfg = spark.table(RULE_CONFIG_TABLE).toPandas().to_dict(orient="records") if spark.catalog.tableExists(RULE_CONFIG_TABLE) else ff.DEFAULT_RULE_CONFIG
print(f"✓ Simulating 7 banking scenarios for {target_cid} ({prof.get('customer_name', target_cid)})")


# COMMAND ----------

avg_amt = max(float(prof.get("customer_avg_amount_30d", 5000.0)), 1000.0)
home_state = str(prof.get("customer_home_state", "Maharashtra"))
alt_state = "Delhi" if home_state != "Delhi" else "Karnataka"
now_ts = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)

scenarios = [
    ("GENUINE", {"transaction_amount": round(avg_amt * 0.7, 2), "transaction_type": "UPI", "merchant_category_code": "GROCERY", "transaction_origin_state": home_state, "beneficiary_new_flag": 0, "beneficiary_age_days": 180, "new_device_flag": 0, "txn_count_5m": 1, "txn_count_1h": 1}),
    ("VELOCITY_BURST", {"transaction_amount": round(avg_amt * 2.5, 2), "transaction_type": "UPI", "merchant_category_code": "P2P_TRANSFER", "transaction_origin_state": home_state, "txn_count_5m": 6, "txn_count_1h": 9, "amount_sum_5m": 120000.0, "unique_beneficiaries_1h": 5}),
    ("SIM_SWAP", {"transaction_amount": 180000.0, "transaction_type": "IMPS", "merchant_category_code": "P2P_TRANSFER", "sim_change_last_7d_flag": 1, "beneficiary_new_flag": 1, "beneficiary_age_days": 0, "new_device_flag": 1, "transaction_origin_state": alt_state}),
    ("ACCOUNT_TAKEOVER", {"transaction_amount": 250000.0, "transaction_type": "NEFT", "merchant_category_code": "WIRE_TRANSFER", "password_reset_last_24h_flag": 1, "new_device_flag": 1, "transaction_origin_state": alt_state, "geo_distance_km": 1400.0, "geo_velocity_kmph": 1100.0, "ip_reputation_risk_score": 0.91, "vpn_proxy_flag": 1}),
    ("CREDENTIAL_ATTACK", {"transaction_amount": 75000.0, "transaction_type": "CARD", "merchant_category_code": "CRYPTO_EXCHANGE", "failed_otp_attempts_1h": 4, "failed_login_attempts_1h": 3, "declined_txn_count_1h": 3, "transaction_status": "APPROVED"}),
    ("MULE_ACCOUNT", {"transaction_amount": 48000.0, "transaction_type": "IMPS", "merchant_category_code": "P2P_TRANSFER", "beneficiary_unique_customer_count": 9, "beneficiary_txn_count_24h": 11, "beneficiary_amount_sum_24h": 420000.0, "beneficiary_risk_score": 0.92, "beneficiary_fraud_report_flag": 1}),
    ("DORMANT_ACTIVATION", {"transaction_amount": 95000.0, "transaction_type": "RTGS", "merchant_category_code": "JEWELLERY", "account_dormant_days": 65.0, "new_device_flag": 1, "device_age_days": 1, "beneficiary_new_flag": 1, "beneficiary_age_days": 1}),
]

rows, endpoint_reqs, rule_evals = [], [], []
for idx, (label, overrides) in enumerate(scenarios, start=1):
    ts_str = (now_ts + pd.Timedelta(seconds=idx)).strftime("%Y-%m-%dT%H:%M:%S")
    tid = f"SIM-{uuid.uuid4().hex[:8].upper()}"
    inc = {"transaction_id": tid, "customer_id": target_cid, "transaction_timestamp": ts_str, "transaction_origin_state": home_state, **overrides}
    f49 = ff.combine_transaction_with_lakebase_profile(incoming_txn=inc, lakebase_profile=prof)
    reval = ff.evaluate_fraud_rules(f49, rule_config=rule_cfg)
    rule_evals.append((tid, label, ts_str, f49, reval))
    _lookup_cols = set(ff.ENTITY_ID_FEATURES) | set(ff.ROLLING_FEATURE_COLUMNS) | {"account_age_days", "customer_avg_balance", "customer_risk_score", "customer_home_state"}
    endpoint_reqs.append({"customer_id": target_cid, "transaction_timestamp": ts_str, **{k: v for k, v in f49.items() if k not in _lookup_cols}})

resp = requests.post(SERVING_URL, headers=HEADERS, json={"dataframe_records": endpoint_reqs}, timeout=300)
if resp.status_code != 200:
    raise RuntimeError(f"Serving error ({resp.status_code}): {resp.text[:500]}")
preds = [ff.parse_endpoint_prediction(p) for p in resp.json()["predictions"]]

hit_rows = []
for (tid, scen, ts_str, f49, reval), (ml_v, ml_p) in zip(rule_evals, preds):
    comb = ff.combine_ml_and_rule_decision(ml_p, ml_v, reval)
    rows.append({
        "transaction_id": tid, "customer_id": target_cid, "scenario": scen,
        "transaction_timestamp": ts_str, "transaction_amount": f49["transaction_amount"],
        "ml_fraud_probability": round(float(ml_p), 4) if ml_p is not None else None,
        "ml_decision": comb["ml_decision"],
        "rule_risk_score": reval["rule_risk_score"],
        "rule_risk_band": reval["rule_risk_band"],
        "triggered_rule_ids": reval["triggered_rule_summary"],
        "final_decision": comb["final_decision"],
        "final_verdict": comb["final_verdict"],
    })
    for r in reval["rule_results"]:
        if r["triggered"]:
            hit_rows.append({"transaction_id": tid, "customer_id": target_cid, "rule_id": r["rule_id"],
                             "rule_name": r["rule_name"], "category": r["category"], "points": int(r["points"]),
                             "suggested_action": r["suggested_action"], "reason": r["reason"], "decision_timestamp": ts_str})

res_pd = pd.DataFrame(rows)
spark.createDataFrame(res_pd).write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(OUTPUT_TABLE)
if hit_rows:
    spark.createDataFrame(pd.DataFrame(hit_rows)).write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(RULE_RESULTS_TABLE)
print(f"✓ Scored {len(res_pd)} simulated transactions ({len(hit_rows)} rule hits saved).")
display(res_pd)

if WRITE_TO_RAW:
    RAW_TXN_TABLE = f"{catalog}.{schema}.raw_transactions"
    raw_rows = [{
        "transaction_id": tid, "customer_id": target_cid, "customer_name": str(prof.get("customer_name", target_cid)),
        "transaction_timestamp": pd.to_datetime(ts_str).to_pydatetime(), "beneficiary_id": f"BEN_SIM_{tid[-4:]}",
        **{k: f49[k] for k in [
            "transaction_amount", "transaction_type", "transaction_channel", "merchant_category_code",
            "transaction_status", "beneficiary_new_flag", "beneficiary_age_days",
            "device_id", "device_age_days", "new_device_flag", "sim_change_last_7d_flag",
            "device_rooted_flag", "device_behavior_deviation", "ip_address", "vpn_proxy_flag",
            "transaction_origin_state", "customer_home_state", "authentication_method",
            "mfa_success_flag", "failed_login_attempts_1h", "failed_otp_attempts_1h",
            "failed_pin_attempts_1h", "password_reset_last_24h_flag", "account_access_change_flag",
        ]},
    } for tid, _scen, ts_str, f49, _rev in rule_evals]
    _rdf = pd.DataFrame(raw_rows)
    _rdf = _rdf[[c for c in spark.table(RAW_TXN_TABLE).columns if c in _rdf.columns]]
    spark.createDataFrame(_rdf).write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(RAW_TXN_TABLE)
    print(f"✓ Appended {len(raw_rows)} simulated transaction(s) to {RAW_TXN_TABLE}.")
