# Databricks notebook source
# MAGIC %md
# MAGIC # Data Ingestion - Bronze Layer (49-Feature Banking Fraud Schema)
# MAGIC
# MAGIC ## Purpose
# MAGIC Loads the raw realistic Indian banking transaction CSV (`fraud.csv`) from Unity Catalog Volumes and creates the raw Bronze Delta table (`workspace.default.transactions_bronze`).
# MAGIC
# MAGIC ## Key Updates
# MAGIC - Points to `fraud.csv` (5,000 rows × 43 columns; configurable via widget).
# MAGIC - Uses `transaction_id` as the primary key (also validates uniqueness of `(customer_id, event_timestamp)`).
# MAGIC - Preserves raw columns as-is in Bronze (including evaluation fields `is_fraud` and `fraud_scenario_label` — strictly excluded from ML features and live rules downstream).
# MAGIC

# COMMAND ----------

import pandas as pd

print("=" * 70)
print("LOADING JOB PARAMETERS")
print("=" * 70)

dbutils.widgets.text("catalog_name", "workspace", "Catalog Name")
dbutils.widgets.text("schema_name", "default", "Schema Name")
dbutils.widgets.text(
    "raw_data_path",
    "/Volumes/workspace/default/x/india_banking_fraud_realistic_5000.csv",
    "Raw CSV Volume Path",
)
catalog_name = dbutils.widgets.get("catalog_name").strip()
schema_name = dbutils.widgets.get("schema_name").strip()
raw_data_path = dbutils.widgets.get("raw_data_path").strip()

bronze_table_name = f"{catalog_name}.{schema_name}.transactions_bronze"

# Shared constants passed to downstream tasks
target_column = "is_fraud"
evaluation_columns = ["is_fraud", "fraud_scenario_label"]
primary_keys = ["transaction_id"]
timestamp_column = "event_timestamp"

print(f"  Catalog:       {catalog_name}")
print(f"  Schema:        {schema_name}")
print(f"  Raw data path: {raw_data_path}")
print(f"  Bronze table:  {bronze_table_name}")
print(f"  Target column: {target_column} (evaluation only - never a feature/rule)")
print(f"  Primary keys:  {primary_keys}")
print("=" * 70)


# COMMAND ----------

# Load raw CSV (no transformations in Bronze)
df = pd.read_csv(raw_data_path)

print("=" * 70)
print("RAW DATA LOADED")
print("=" * 70)
print(f"  Data source: {raw_data_path}")
print(f"  Records:     {len(df):,}")
print(f"  Columns:     {len(df.columns)}")
print(f"  Shape:       {df.shape}")
if "event_timestamp" in df.columns:
    print(f"  Time range:  {df['event_timestamp'].min()} -> {df['event_timestamp'].max()}")
if "customer_id" in df.columns:
    print(f"  Customers:   {df['customer_id'].nunique():,}")
if "beneficiary_id" in df.columns:
    print(f"  Beneficiaries: {df['beneficiary_id'].nunique():,}")
if "device_fingerprint" in df.columns:
    print(f"  Devices:     {df['device_fingerprint'].nunique():,}")
display(df.head(5))


# COMMAND ----------

# Data quality & target distribution profile (read-only inspection)
print("Null values total:", int(df.isnull().sum().sum()))
nulls = df.isnull().sum()
if (nulls > 0).any():
    print(nulls[nulls > 0])

if "transaction_id" in df.columns:
    print("Duplicate transaction_id:", int(df.duplicated(subset=["transaction_id"]).sum()))
if {"customer_id", "event_timestamp"}.issubset(df.columns):
    print("Duplicate (customer_id, event_timestamp):", int(df.duplicated(subset=["customer_id", "event_timestamp"]).sum()))
if "is_fraud" in df.columns:
    print("\nis_fraud distribution (evaluation only):")
    print(df["is_fraud"].value_counts().to_dict())
if "fraud_scenario_label" in df.columns:
    print("\nfraud_scenario_label distribution (evaluation only):")
    print(df["fraud_scenario_label"].value_counts().to_dict())

# Flag known synthetic-data quirks early
for flag_col in ("beneficiary_new_flag", "account_dormant_30d_flag", "sim_change_last_7d_flag", "new_device_flag", "vpn_proxy_flag"):
    if flag_col in df.columns:
        pct = float((df[flag_col] == 1).mean() * 100.0)
        print(f"  {flag_col} == 1: {int((df[flag_col] == 1).sum()):,} ({pct:.2f}%)")


# COMMAND ----------

# Write raw Bronze Delta table
spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")
spark_df_bronze = spark.createDataFrame(df)

(
    spark_df_bronze.write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(bronze_table_name)
)

record_count = spark.table(bronze_table_name).count()
print(f"✓ Bronze table '{bronze_table_name}' written successfully ({record_count:,} rows, {len(df.columns)} columns).")
spark.sql(f"DESCRIBE {bronze_table_name}").show(100, truncate=False)


# COMMAND ----------

# Output task values for downstream Silver task
try:
    dbutils.jobs.taskValues.set(key="bronze_table_name", value=bronze_table_name)
    dbutils.jobs.taskValues.set(key="record_count", value=str(record_count))
    dbutils.jobs.taskValues.set(key="column_count", value=str(len(df.columns)))
    dbutils.jobs.taskValues.set(key="raw_data_path", value=raw_data_path)
    dbutils.jobs.taskValues.set(key="target_column", value=target_column)
    dbutils.jobs.taskValues.set(key="primary_keys", value=str(primary_keys))
    dbutils.jobs.taskValues.set(key="timestamp_column", value=timestamp_column)
    dbutils.jobs.taskValues.set(key="status", value="success")
    print("✓ Task values set for downstream tasks.")
except Exception as e:
    print(f"ℹ️ Task values skipped (interactive run): {e}")


# COMMAND ----------

# MAGIC %md
# MAGIC ## Bronze Layer Complete
# MAGIC - **Table**: `workspace.default.transactions_bronze`
# MAGIC - **Next Step**: Run `02_data_preprocessing_silver` to standardize into the 49-feature schema, drop leakage columns, and enforce domain consistency.
# MAGIC