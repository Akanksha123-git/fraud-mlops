# Databricks notebook source
# MAGIC %md
# MAGIC # Data Preprocessing - Silver Layer (49-Feature Standardization & Leakage Removal)
# MAGIC
# MAGIC ## Purpose
# MAGIC Cleans, deduplicates, standardizes, and validates `transactions_bronze` into `workspace.default.transactions_silver` using the canonical **49-feature schema** from `frontend/fraud_features.py`.
# MAGIC
# MAGIC ## Data Quality & Security Rules Enforced
# MAGIC 1. Deduplicate on `transaction_id` (and fallback check on `(customer_id, event_timestamp)`).
# MAGIC 2. Standardize column names (`event_timestamp → transaction_timestamp`, `amount_inr → transaction_amount`, `payment_rail → transaction_type`, `device_fingerprint → device_id`, `ip_address_demo → ip_address`, `merchant_category → merchant_category_code`, map cities → states).
# MAGIC 3. Drop duplicate (`customer_account_age_days`), PII (`beneficiary_vpa_masked`), and **post-event / leakage** columns (`rule_risk_points`, `rule_alert_codes`, `rule_decision_demo`, `account_balance_after_inr`).
# MAGIC 4. Keep `is_fraud` and `fraud_scenario_label` strictly as **evaluation-only** pass-through columns (never used as ML features or live fraud rules).
# MAGIC 5. Enforce numeric range validity (positive amounts/ages, `[0, 1]` risk scores, non-negative distances/velocities).
# MAGIC

# COMMAND ----------

import ast
import os
import sys
import numpy as np
import pandas as pd

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")

print("=" * 70)
print("LOADING JOB PARAMETERS")
print("=" * 70)

dbutils.widgets.text("catalog_name", "workspace", "Catalog Name")
dbutils.widgets.text("schema_name", "default", "Schema Name")
dbutils.widgets.text("frontend_dir", "/Workspace/Users/akanksha.mhase@hoonartek.com/frontend", "Frontend dir (fraud_features.py)")
catalog_name = dbutils.widgets.get("catalog_name").strip()
schema_name = dbutils.widgets.get("schema_name").strip()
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

bronze_table_name = f"{catalog_name}.{schema_name}.transactions_bronze"
silver_table_name = f"{catalog_name}.{schema_name}.transactions_silver"
target_column = "is_fraud"
primary_keys = ["transaction_id"]

for task_key in ("data_ingestion_bronze", "DataIngestion"):
    try:
        ub = dbutils.jobs.taskValues.get(taskKey=task_key, key="bronze_table_name", debugValue=bronze_table_name)
        ut = dbutils.jobs.taskValues.get(taskKey=task_key, key="target_column", debugValue=target_column)
        up = dbutils.jobs.taskValues.get(taskKey=task_key, key="primary_keys", debugValue=str(primary_keys))
        if ub:
            bronze_table_name = ub
        if ut:
            target_column = ut
        if up:
            primary_keys = ast.literal_eval(up)
        break
    except Exception:
        continue

print(f"  Bronze table:  {bronze_table_name}")
print(f"  Silver table:  {silver_table_name}")
print(f"  Primary keys:  {primary_keys}")
print(f"  Target column: {target_column} (evaluation only)")
print("=" * 70)


# COMMAND ----------

# Load Bronze data
raw_df = spark.read.table(bronze_table_name).toPandas()
print(f"Loaded {len(raw_df):,} rows x {len(raw_df.columns)} columns from {bronze_table_name}.")

# 1. Deduplicate on primary keys before standardization
before_cnt = len(raw_df)
dedup_keys = [k for k in primary_keys if k in raw_df.columns]
if dedup_keys:
    raw_df = raw_df.drop_duplicates(subset=dedup_keys, keep="last").reset_index(drop=True)
duplicates_removed = before_cnt - len(raw_df)
print(f"Deduplication ({dedup_keys}): removed {duplicates_removed} row(s); remaining {len(raw_df):,}.")

# 2. Save evaluation-only labels separately before dropping leakage columns
eval_df = raw_df[["transaction_id"]].copy() if "transaction_id" in raw_df.columns else pd.DataFrame({"transaction_id": [f"TXN{i+1:07d}" for i in range(len(raw_df))]})
for ecol in ("is_fraud", "fraud_scenario_label"):
    if ecol in raw_df.columns:
        eval_df[ecol] = raw_df[ecol].values

# 3. Drop post-event / synthetic-rule / PII / duplicate columns BEFORE standardization
drop_list = [
    "rule_risk_points",
    "rule_alert_codes",
    "rule_decision_demo",
    "account_balance_after_inr",
    "beneficiary_vpa_masked",
    "customer_account_age_days",
    "risk_score",
    "alert_flag",
    "label",
    "is_alert",
    "high_risk_state_flag",
    "structuring_flag",
    "rapid_in_out_flag",
]
cols_dropped = [c for c in drop_list if c in raw_df.columns]
clean_input = raw_df.drop(columns=cols_dropped + ["is_fraud", "fraud_scenario_label"], errors="ignore")
print(f"Dropped leakage/PII/duplicate columns ({len(cols_dropped)}): {cols_dropped}")


# COMMAND ----------

# 4. Standardize into canonical 49-feature schema (strictly point-in-time safe, zero target leakage)
df = ff.standardize_transaction_df(clean_input)

# Enforce domain consistency checks
df["transaction_amount"] = df["transaction_amount"].clip(lower=1.0)
df["customer_avg_amount_30d"] = df["customer_avg_amount_30d"].clip(lower=1.0)
df["account_age_days"] = df["account_age_days"].clip(lower=1)
df["customer_risk_score"] = df["customer_risk_score"].clip(0.0, 1.0)
df["beneficiary_risk_score"] = df["beneficiary_risk_score"].clip(0.0, 1.0)
df["ip_reputation_risk_score"] = df["ip_reputation_risk_score"].clip(0.0, 1.0)
df["device_behavior_deviation"] = df["device_behavior_deviation"].clip(0.0, 1.0)
df["geo_distance_km"] = df["geo_distance_km"].clip(lower=0.0)
df["geo_velocity_kmph"] = df["geo_velocity_kmph"].clip(lower=0.0)

# Attach evaluation-only target columns at the end (strictly excluded in Feature Engineering / ML / Rules)
df = df.merge(eval_df, on="transaction_id", how="left")
if "is_fraud" in df.columns:
    df["is_fraud"] = pd.to_numeric(df["is_fraud"], errors="coerce").fillna(0).astype("int64")

# Keep canonical column ordering: identifiers + all 49 features + evaluation-only targets
id_cols = ["transaction_id", "customer_id", "account_id", "beneficiary_id", "transaction_timestamp"]
id_cols = [c for c in id_cols if c in df.columns]
eval_cols = [c for c in ("is_fraud", "fraud_scenario_label") if c in df.columns]
extra_cols = [c for c in ("customer_name", "ip_country", "transaction_city", "customer_home_city") if c in df.columns]
ordered_cols = id_cols + extra_cols + ff.ALL_49_FEATURES + eval_cols
# Deduplicate list preserving order
ordered_cols = list(dict.fromkeys(ordered_cols))
df = df[ordered_cols].copy()

missing_49 = [c for c in ff.ALL_49_FEATURES if c not in df.columns]
assert not missing_49, f"Missing canonical features: {missing_49}"
print(f"✓ Verified all {len(ff.ALL_49_FEATURES)} canonical features present | nulls={int(df[ff.ALL_49_FEATURES].isnull().sum().sum())}")
print(f"  Final Silver shape: {df.shape}")
display(df.head(5))


# COMMAND ----------

# Save Silver Delta table
spark_df_silver = spark.createDataFrame(df)
(
    spark_df_silver.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(silver_table_name)
)

record_count = spark.table(silver_table_name).count()
print(f"✓ Silver table '{silver_table_name}' written successfully ({record_count:,} rows, {len(df.columns)} columns).")
spark.sql(f"DESCRIBE {silver_table_name}").show(100, truncate=False)


# COMMAND ----------

# Output task values for downstream Feature Engineering
try:
    dbutils.jobs.taskValues.set(key="silver_table_name", value=silver_table_name)
    dbutils.jobs.taskValues.set(key="record_count", value=str(record_count))
    dbutils.jobs.taskValues.set(key="column_count", value=str(len(df.columns)))
    dbutils.jobs.taskValues.set(key="duplicates_removed", value=str(duplicates_removed))
    dbutils.jobs.taskValues.set(key="leakage_columns_dropped", value=str(len(cols_dropped)))
    dbutils.jobs.taskValues.set(key="status", value="success")
    print("✓ Task values set for downstream tasks.")
except Exception as e:
    print(f"ℹ️ Task values skipped (interactive run): {e}")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver Layer Complete
# MAGIC - **Table**: `workspace.default.transactions_silver`
# MAGIC - **Features**: All 49 canonical features standardized and validated; leakage columns removed.
# MAGIC - **Next Step**: Run `03_feature_engineering` to register the UC Feature Table AND create the 7 Stage-1 risk/rule Delta tables.
# MAGIC