# Databricks notebook source
# MAGIC %md
# MAGIC # Lakebase Online Feature Store Setup & Continuous Sync (49-Feature Architecture)
# MAGIC
# MAGIC ## Purpose
# MAGIC Creates and populates the Lakebase Online Feature Store (`fraud-detection-online-store`) with:
# MAGIC 1. `transactions_fraud_detection_customer_features` → `transactions_fraud_detection_online_features` (PK: `customer_id`, customer baseline & security history).
# MAGIC 2. Expanded `raw_transactions` Delta log (CDF enabled) storing all incoming live fields for the 49-feature schema.
# MAGIC 3. Publishes `beneficiary_risk_profiles`, `device_risk_profiles`, `ip_risk_profiles`, and `customer_velocity_features` to Lakebase online tables (`*_online`) for low-latency lookups.
# MAGIC

# COMMAND ----------

# MAGIC %pip install databricks-feature-engineering --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import os, sys
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from databricks.feature_engineering import FeatureEngineeringClient

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")

dbutils.widgets.text("catalog_name", "workspace", "Catalog Name")
dbutils.widgets.text("schema_name", "default", "Schema Name")
dbutils.widgets.text("online_store_name", "fraud-detection-online-store", "Lakebase Online Store Name")
dbutils.widgets.text("frontend_dir", "/Workspace/Users/akanksha.mhase@hoonartek.com/frontend", "Frontend dir (fraud_features.py)")
catalog = dbutils.widgets.get("catalog_name").strip()
schema = dbutils.widgets.get("schema_name").strip()
online_store_name = dbutils.widgets.get("online_store_name").strip()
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

fe = FeatureEngineeringClient()
source_table = f"{catalog}.{schema}.transactions_silver"
offline_table = f"{catalog}.{schema}.transactions_fraud_detection_customer_features"
online_table = f"{catalog}.{schema}.transactions_fraud_detection_online_features"
raw_txn_table = f"{catalog}.{schema}.raw_transactions"
print(f"✓ Configured Lakebase store '{online_store_name}' under {catalog}.{schema}.")


# COMMAND ----------

# Build 1-row-per-customer snapshot using distributed PySpark Window
silver_spark = spark.table(source_table)
w_latest = Window.partitionBy("customer_id").orderBy(F.col("transaction_timestamp").desc())
latest_cust = (
    silver_spark
    .withColumn("_rn", F.row_number().over(w_latest))
    .filter(F.col("_rn") == 1)
    .drop("_rn")
)

keep_cols = [c for c in [
    "customer_id", "customer_name", "account_id", "transaction_timestamp",
    "account_age_days", "customer_avg_amount_30d", "customer_max_amount_30d",
    "customer_txn_count_30d", "customer_avg_balance", "account_dormant_days",
    "customer_risk_score", "customer_home_state", "transaction_origin_state",
    "transaction_type", "transaction_channel", "merchant_category_code",
    "sim_change_last_7d_flag", "password_reset_last_24h_flag", "account_access_change_flag",
    "failed_login_attempts_1h", "failed_otp_attempts_1h", "failed_pin_attempts_1h",
    "txn_count_5m", "txn_count_1h", "amount_sum_5m", "amount_sum_1h",
    "unique_beneficiaries_1h", "declined_txn_count_1h", "transaction_amount",
    "beneficiary_id", "device_id", "ip_address",
] if c in latest_cust.columns]

latest_snap = latest_cust.select(*keep_cols)
if "customer_name" not in latest_snap.columns:
    latest_snap = latest_snap.withColumn("customer_name", F.col("customer_id"))

spark.sql(f"DROP TABLE IF EXISTS {offline_table}")
latest_snap.write.format("delta").mode("overwrite").saveAsTable(offline_table)
spark.sql(f"ALTER TABLE {offline_table} ALTER COLUMN customer_id SET NOT NULL")
spark.sql(f"ALTER TABLE {offline_table} ADD CONSTRAINT pk_offline_customer PRIMARY KEY (customer_id)")
spark.sql(f"ALTER TABLE {offline_table} SET TBLPROPERTIES (delta.enableChangeDataFeed = 'true')")

print(f"✓ Created {offline_table} ({spark.table(offline_table).count():,} unique customers, PK: customer_id, CDF on).")


# COMMAND ----------

# Expanded live transaction log (CDF enabled) used by 06, 08, 09, 10, 11, and Streamlit app
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {raw_txn_table} (
        transaction_id STRING,
        customer_id STRING,
        customer_name STRING,
        transaction_timestamp TIMESTAMP,
        transaction_amount DOUBLE,
        transaction_type STRING,
        transaction_channel STRING,
        merchant_category_code STRING,
        transaction_status STRING,
        beneficiary_id STRING,
        beneficiary_new_flag INT,
        beneficiary_age_days INT,
        device_id STRING,
        device_age_days INT,
        new_device_flag INT,
        sim_change_last_7d_flag INT,
        device_rooted_flag INT,
        device_behavior_deviation DOUBLE,
        ip_address STRING,
        vpn_proxy_flag INT,
        transaction_origin_state STRING,
        customer_home_state STRING,
        authentication_method STRING,
        mfa_success_flag INT,
        failed_login_attempts_1h INT,
        failed_otp_attempts_1h INT,
        failed_pin_attempts_1h INT,
        password_reset_last_24h_flag INT,
        account_access_change_flag INT
    ) USING DELTA
    TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')
""")
print(f"✓ {raw_txn_table} ready (rows: {spark.table(raw_txn_table).count():,})")

# Schema evolution guard: if an older 8-column raw_transactions already existed, add any missing columns safely
_expected_raw_cols = {
    "transaction_id": "STRING", "merchant_category_code": "STRING", "transaction_status": "STRING",
    "beneficiary_id": "STRING", "beneficiary_new_flag": "INT", "beneficiary_age_days": "INT",
    "device_id": "STRING", "device_age_days": "INT", "new_device_flag": "INT",
    "sim_change_last_7d_flag": "INT", "device_rooted_flag": "INT", "device_behavior_deviation": "DOUBLE",
    "ip_address": "STRING", "vpn_proxy_flag": "INT", "transaction_origin_state": "STRING",
    "customer_home_state": "STRING", "authentication_method": "STRING", "mfa_success_flag": "INT",
    "failed_login_attempts_1h": "INT", "failed_otp_attempts_1h": "INT", "failed_pin_attempts_1h": "INT",
    "password_reset_last_24h_flag": "INT", "account_access_change_flag": "INT",
}
_existing_raw = set(spark.table(raw_txn_table).columns)
_missing_raw = [f"{col} {dtype}" for col, dtype in _expected_raw_cols.items() if col not in _existing_raw]
if _missing_raw:
    spark.sql(f"ALTER TABLE {raw_txn_table} ADD COLUMNS ({', '.join(_missing_raw)})")
    print(f"✓ Added {len(_missing_raw)} missing column(s) to existing {raw_txn_table}.")


# COMMAND ----------

# Create / verify Lakebase Online Store and publish customer + risk profile tables (CONTINUOUS)
try:
    fe.create_online_store(name=online_store_name, capacity="CU_1")
    print(f"✓ Created online store '{online_store_name}'.")
except Exception as e:
    if "already exists" in str(e).lower():
        print(f"✓ Online store '{online_store_name}' already exists.")
    else:
        raise

store = fe.get_online_store(name=online_store_name)

tables_to_publish = [
    (offline_table, online_table),
    (f"{catalog}.{schema}.beneficiary_risk_profiles", f"{catalog}.{schema}.beneficiary_risk_profiles_online"),
    (f"{catalog}.{schema}.device_risk_profiles", f"{catalog}.{schema}.device_risk_profiles_online"),
    (f"{catalog}.{schema}.ip_risk_profiles", f"{catalog}.{schema}.ip_risk_profiles_online"),
    (f"{catalog}.{schema}.customer_velocity_features", f"{catalog}.{schema}.customer_velocity_features_online"),
]

for src, dst in tables_to_publish:
    if not spark.catalog.tableExists(src):
        print(f"ℹ️ Skipping {src} (not created yet — run 03_feature_engineering first).")
        continue
    try:
        fe.publish_table(online_store=store, source_table_name=src, online_table_name=dst, publish_mode="CONTINUOUS")
        print(f"✓ Published {src} -> {dst} (CONTINUOUS)")
    except Exception as e:
        print(f"ℹ️ Publish note for {dst}: {e}")


# COMMAND ----------

# Verify Lakebase store state and sync counts
store = fe.get_online_store(name=online_store_name)
print(f"Online Store Status: {store.state}")
off_cnt = spark.table(offline_table).count()
print(f"Offline customer snapshot ({offline_table}): {off_cnt:,} rows")
try:
    on_cnt = spark.table(online_table).count()
    print(f"Online customer snapshot  ({online_table}): {on_cnt:,} rows")
    if off_cnt == on_cnt:
        print("✓ Customer snapshot and Lakebase online table are in sync!")
    else:
        print(f"⚠️ Sync lag: {off_cnt - on_cnt} row(s) pending.")
except Exception as e:
    print(f"ℹ️ Online verification note: {e}")
