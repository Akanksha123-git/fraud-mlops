# Databricks notebook source
# MAGIC %md
# MAGIC # Feature Engineering, Rule Config & Risk Intelligence Tables (Stage 1)
# MAGIC
# MAGIC ## Purpose
# MAGIC 1. Registers the Unity Catalog Offline Feature Table (`workspace.default.transactions_fraud_detection_offline_features`) with the canonical **49-feature schema** (47 ML-ready features + 2 raw entity IDs `device_id`, `ip_address` excluded during training).
# MAGIC 2. Creates and populates the **7 recommended Unity Catalog Delta tables**:
# MAGIC    - `fraud_rule_config` — configurable FR001–FR015 rules, thresholds, weights, actions, and enabled flags
# MAGIC    - `fraud_rule_results` — per-transaction fired rule records (backfilled cleanly on Silver)
# MAGIC    - `customer_velocity_features` — latest rolling 5m/1h/24h/30d counts and amounts per customer
# MAGIC    - `beneficiary_risk_profiles` — beneficiary risk, 24h inflow, unique senders, fraud report flag
# MAGIC    - `device_risk_profiles` — device age, customer associations, rooted flag
# MAGIC    - `ip_risk_profiles` — IP reputation, country, VPN flag
# MAGIC    - `real_time_fraud_predictions` — audit table schema (`transaction_id`, `customer_id`, `transaction_amount`, `ml_fraud_probability`, `rule_risk_score`, `triggered_rule_ids`, `ml_decision`, `rule_decision`, `final_decision`, `decision_timestamp`)
# MAGIC
# MAGIC > **Leakage guarantee**: `is_fraud` and `fraud_scenario_label` are NEVER used in any feature calculation, risk profile, or rule evaluation.
# MAGIC

# COMMAND ----------

# MAGIC %pip install databricks-feature-engineering --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import ast
import os
import sys
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from databricks.feature_engineering import FeatureEngineeringClient

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")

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

silver_table_name = f"{catalog_name}.{schema_name}.transactions_silver"
feature_table_name = f"{catalog_name}.{schema_name}.transactions_fraud_detection_offline_features"
rule_config_table = f"{catalog_name}.{schema_name}.fraud_rule_config"
rule_results_table = f"{catalog_name}.{schema_name}.fraud_rule_results"
velocity_table = f"{catalog_name}.{schema_name}.customer_velocity_features"
ben_risk_table = f"{catalog_name}.{schema_name}.beneficiary_risk_profiles"
dev_risk_table = f"{catalog_name}.{schema_name}.device_risk_profiles"
ip_risk_table = f"{catalog_name}.{schema_name}.ip_risk_profiles"
rt_pred_table = f"{catalog_name}.{schema_name}.real_time_fraud_predictions"

target_column = "is_fraud"
primary_keys = ["transaction_id"]

fe = FeatureEngineeringClient()
print(f"✓ Configured catalog: {catalog_name}.{schema_name}")
print(f"  49-feature schema: {len(ff.ALL_49_FEATURES)} total ({len(ff.CATEGORICAL_FEATURES)} cat + {len(ff.NUMERICAL_FEATURES)} num ML features + {len(ff.ENTITY_ID_FEATURES)} entity IDs)")


# COMMAND ----------

# Load standardized Silver table
silver_spark = spark.table(silver_table_name)
silver_pd = silver_spark.toPandas()
print(f"Loaded {len(silver_pd):,} rows from {silver_table_name} | unique customers: {silver_pd['customer_id'].nunique():,}")

# Build Offline Feature Table (keys + 49 features + evaluation-only pass-through targets)
pk_and_ctx = [c for c in ("transaction_id", "customer_id", "beneficiary_id", "transaction_timestamp") if c in silver_pd.columns]
eval_cols = [c for c in ("is_fraud", "fraud_scenario_label") if c in silver_pd.columns]
feature_cols_ordered = list(dict.fromkeys(pk_and_ctx + ff.ALL_49_FEATURES + eval_cols))
feature_df = silver_pd[feature_cols_ordered].copy()

# Create / replace Unity Catalog Feature Table keyed by transaction_id
try:
    existing_cnt = spark.table(feature_table_name).count()
    print(f"Dropping existing feature table '{feature_table_name}' ({existing_cnt:,} rows)...")
    fe.drop_table(name=feature_table_name)
except Exception:
    print(f"Creating new feature table '{feature_table_name}'...")

fe.create_table(
    name=feature_table_name,
    primary_keys=primary_keys,
    df=spark.createDataFrame(feature_df),
    description="Transaction-level 49-feature banking fraud detection offline table (Categories A-G; target/leakage excluded from ML/rules).",
)
print(f"✓ Feature table '{feature_table_name}' ready ({spark.table(feature_table_name).count():,} rows, {len(feature_df.columns)} columns).")


# COMMAND ----------

# 1. fraud_rule_config (FR001-FR015 configurable rules & weights)
rule_cfg_df = pd.DataFrame(ff.DEFAULT_RULE_CONFIG)
spark.createDataFrame(rule_cfg_df).write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(rule_config_table)
print(f"✓ Created {rule_config_table} ({len(rule_cfg_df)} rules: FR001-FR015).")
display(spark.table(rule_config_table).orderBy("rule_id"))

# 2. beneficiary_risk_profiles (no target leakage!)
w_ben = Window.partitionBy("beneficiary_id").orderBy(F.col("transaction_timestamp").desc())
ben_profiles = (
    silver_spark
    .withColumn("_rn", F.row_number().over(w_ben))
    .filter(F.col("_rn") == 1)
    .select(
        "beneficiary_id",
        "beneficiary_age_days",
        "beneficiary_new_flag",
        "beneficiary_txn_count_24h",
        "beneficiary_amount_sum_24h",
        "beneficiary_unique_customer_count",
        "beneficiary_risk_score",
        "beneficiary_fraud_report_flag",
        F.col("transaction_timestamp").alias("last_updated_ts"),
    )
)
spark.sql(f"DROP TABLE IF EXISTS {ben_risk_table}")
ben_profiles.write.format("delta").mode("overwrite").saveAsTable(ben_risk_table)
spark.sql(f"ALTER TABLE {ben_risk_table} ALTER COLUMN beneficiary_id SET NOT NULL")
spark.sql(f"ALTER TABLE {ben_risk_table} ADD CONSTRAINT pk_ben_risk PRIMARY KEY (beneficiary_id)")
spark.sql(f"ALTER TABLE {ben_risk_table} SET TBLPROPERTIES (delta.enableChangeDataFeed = 'true')")
print(f"✓ Created {ben_risk_table} ({spark.table(ben_risk_table).count():,} beneficiaries).")

# 3. device_risk_profiles
w_dev = Window.partitionBy("device_id").orderBy(F.col("transaction_timestamp").desc())
dev_profiles = (
    silver_spark
    .withColumn("_rn", F.row_number().over(w_dev))
    .filter(F.col("_rn") == 1)
    .select(
        "device_id",
        "device_age_days",
        "device_customer_count",
        "device_rooted_flag",
        "device_behavior_deviation",
        F.col("transaction_timestamp").alias("last_seen_ts"),
    )
)
spark.sql(f"DROP TABLE IF EXISTS {dev_risk_table}")
dev_profiles.write.format("delta").mode("overwrite").saveAsTable(dev_risk_table)
spark.sql(f"ALTER TABLE {dev_risk_table} ALTER COLUMN device_id SET NOT NULL")
spark.sql(f"ALTER TABLE {dev_risk_table} ADD CONSTRAINT pk_dev_risk PRIMARY KEY (device_id)")
spark.sql(f"ALTER TABLE {dev_risk_table} SET TBLPROPERTIES (delta.enableChangeDataFeed = 'true')")
print(f"✓ Created {dev_risk_table} ({spark.table(dev_risk_table).count():,} devices).")

# 4. ip_risk_profiles
w_ip = Window.partitionBy("ip_address").orderBy(F.col("transaction_timestamp").desc())
ip_select = ["ip_address", "ip_reputation_risk_score", "vpn_proxy_flag"]
if "ip_country" in silver_spark.columns:
    ip_select.append("ip_country")
ip_profiles = (
    silver_spark
    .withColumn("_rn", F.row_number().over(w_ip))
    .filter(F.col("_rn") == 1)
    .select(*ip_select, F.col("transaction_timestamp").alias("last_seen_ts"))
)
spark.sql(f"DROP TABLE IF EXISTS {ip_risk_table}")
ip_profiles.write.format("delta").mode("overwrite").saveAsTable(ip_risk_table)
spark.sql(f"ALTER TABLE {ip_risk_table} ALTER COLUMN ip_address SET NOT NULL")
spark.sql(f"ALTER TABLE {ip_risk_table} ADD CONSTRAINT pk_ip_risk PRIMARY KEY (ip_address)")
spark.sql(f"ALTER TABLE {ip_risk_table} SET TBLPROPERTIES (delta.enableChangeDataFeed = 'true')")
print(f"✓ Created {ip_risk_table} ({spark.table(ip_risk_table).count():,} IPs).")

# 5. customer_velocity_features (latest rolling counts & amounts per customer)
w_cust = Window.partitionBy("customer_id").orderBy(F.col("transaction_timestamp").desc())
vel_profiles = (
    silver_spark
    .withColumn("_rn", F.row_number().over(w_cust))
    .filter(F.col("_rn") == 1)
    .select(
        "customer_id",
        "txn_count_5m",
        "txn_count_1h",
        "customer_txn_count_30d",
        "amount_sum_5m",
        "amount_sum_1h",
        "customer_avg_amount_30d",
        "customer_max_amount_30d",
        "unique_beneficiaries_1h",
        "declined_txn_count_1h",
        F.col("transaction_timestamp").alias("as_of_ts"),
    )
)
spark.sql(f"DROP TABLE IF EXISTS {velocity_table}")
vel_profiles.write.format("delta").mode("overwrite").saveAsTable(velocity_table)
spark.sql(f"ALTER TABLE {velocity_table} ALTER COLUMN customer_id SET NOT NULL")
spark.sql(f"ALTER TABLE {velocity_table} ADD CONSTRAINT pk_cust_vel PRIMARY KEY (customer_id)")
spark.sql(f"ALTER TABLE {velocity_table} SET TBLPROPERTIES (delta.enableChangeDataFeed = 'true')")
print(f"✓ Created {velocity_table} ({spark.table(velocity_table).count():,} customers).")


# COMMAND ----------

# 6. fraud_rule_results (backfill fired FR001-FR015 rules on Silver for analytics & chatbot)
rule_cfg_records = spark.table(rule_config_table).toPandas().to_dict(orient="records")
rule_hit_rows = []
score_summary_rows = []

for row in silver_pd.to_dict(orient="records"):
    res = ff.evaluate_fraud_rules(row, rule_config=rule_cfg_records)
    score_summary_rows.append({
        "transaction_id": str(row["transaction_id"]),
        "rule_risk_score": res["rule_risk_score"],
        "rule_risk_band": res["rule_risk_band"],
        "triggered_rule_ids": res["triggered_rule_summary"],
    })
    for r in res["rule_results"]:
        if r["triggered"]:
            rule_hit_rows.append({
                "transaction_id": str(row["transaction_id"]),
                "customer_id": str(row["customer_id"]),
                "rule_id": r["rule_id"],
                "rule_name": r["rule_name"],
                "category": r["category"],
                "points": int(r["points"]),
                "suggested_action": r["suggested_action"],
                "reason": r["reason"],
                "decision_timestamp": str(row["transaction_timestamp"]),
            })

if rule_hit_rows:
    (
        spark.createDataFrame(pd.DataFrame(rule_hit_rows))
        .write.format("delta").mode("overwrite").option("overwriteSchema", "true")
        .saveAsTable(rule_results_table)
    )
else:
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {rule_results_table} (
            transaction_id STRING, customer_id STRING, rule_id STRING, rule_name STRING,
            category STRING, points INT, suggested_action STRING, reason STRING, decision_timestamp STRING
        ) USING DELTA
    """)

print(f"✓ Saved {len(rule_hit_rows):,} triggered rule hit(s) to {rule_results_table}.")
summary_pd = pd.DataFrame(score_summary_rows)
print("Rule risk band distribution on Silver:")
print(summary_pd["rule_risk_band"].value_counts().to_dict())

# 7. Ensure real_time_fraud_predictions exists with the new explainable audit schema
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {rt_pred_table} (
        transaction_id STRING,
        customer_id STRING,
        customer_name STRING,
        transaction_timestamp STRING,
        transaction_amount DOUBLE,
        transaction_type STRING,
        transaction_channel STRING,
        merchant_category_code STRING,
        transaction_origin_state STRING,
        customer_home_state STRING,
        ml_fraud_probability DOUBLE,
        rule_risk_score INT,
        rule_risk_band STRING,
        triggered_rule_ids STRING,
        ml_decision STRING,
        rule_decision STRING,
        final_decision STRING,
        prediction_label STRING,
        risk_level STRING,
        model_name STRING,
        model_alias STRING,
        decision_timestamp STRING
    ) USING DELTA
    TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')
""")
print(f"✓ Audit table {rt_pred_table} ready (existing rows: {spark.table(rt_pred_table).count():,}).")


# COMMAND ----------

# Output task values for downstream Model Training
try:
    dbutils.jobs.taskValues.set(key="feature_table_name", value=feature_table_name)
    dbutils.jobs.taskValues.set(key="feature_count", value=str(len(ff.FEATURE_COLUMNS)))
    dbutils.jobs.taskValues.set(key="categorical_columns", value=str(ff.CATEGORICAL_FEATURES))
    dbutils.jobs.taskValues.set(key="numerical_columns", value=str(ff.NUMERICAL_FEATURES))
    dbutils.jobs.taskValues.set(key="primary_keys", value=str(primary_keys))
    dbutils.jobs.taskValues.set(key="target_column", value=target_column)
    dbutils.jobs.taskValues.set(key="rule_config_table", value=rule_config_table)
    dbutils.jobs.taskValues.set(key="status", value="success")
    print("✓ Task values set for Model Training.")
except Exception as e:
    print(f"ℹ️ Task values skipped (interactive run): {e}")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Stage 1 Complete
# MAGIC All 49 features and 7 Unity Catalog Delta tables are created:
# MAGIC - `transactions_fraud_detection_offline_features`
# MAGIC - `fraud_rule_config`, `fraud_rule_results`, `customer_velocity_features`
# MAGIC - `beneficiary_risk_profiles`, `device_risk_profiles`, `ip_risk_profiles`
# MAGIC - `real_time_fraud_predictions`
# MAGIC
# MAGIC **Next Step**: Run `04_baseline_model_training` (time-based split + PR-AUC + SHAP on 47 ML features).
# MAGIC