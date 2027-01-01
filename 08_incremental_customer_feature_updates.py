# Databricks notebook source
# MAGIC %md
# MAGIC # Automated Incremental Feature & Risk Profile Updates
# MAGIC
# MAGIC Maintains fresh rolling features in Unity Catalog so Lakebase `CONTINUOUS` sync keeps online tables up to date:
# MAGIC 1. Updates `customer_velocity_features` (5m/1h/30d rolling counts & sums) from `transactions_silver` + `raw_transactions`.
# MAGIC 2. Updates `beneficiary_risk_profiles`, `device_risk_profiles`, and `ip_risk_profiles`.
# MAGIC 3. Refreshes `customer_rolling_features_pit` with strictly-prior event rows plus one serving snapshot row per customer at `t_ref`.
# MAGIC

# COMMAND ----------

# MAGIC %pip install databricks-feature-engineering --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import os, sys
from delta.tables import DeltaTable
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from databricks.feature_engineering import FeatureEngineeringClient

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")
dbutils.widgets.text("catalog_name", "workspace", "Catalog Name")
dbutils.widgets.text("schema_name", "default", "Schema Name")
dbutils.widgets.dropdown("enable_demo_trigger", "false", ["false", "true"], "Append demo txn if none pending")
catalog = dbutils.widgets.get("catalog_name").strip()
schema = dbutils.widgets.get("schema_name").strip()
ENABLE_DEMO_TRIGGER = dbutils.widgets.get("enable_demo_trigger").strip().lower() == "true"

SILVER_TABLE = f"{catalog}.{schema}.transactions_silver"
RAW_TXN_TABLE = f"{catalog}.{schema}.raw_transactions"
PIT_TABLE = f"{catalog}.{schema}.customer_rolling_features_pit"
VEL_TABLE = f"{catalog}.{schema}.customer_velocity_features"
BEN_TABLE = f"{catalog}.{schema}.beneficiary_risk_profiles"
DEV_TABLE = f"{catalog}.{schema}.device_risk_profiles"
IP_TABLE = f"{catalog}.{schema}.ip_risk_profiles"

fe = FeatureEngineeringClient()
print(f"✓ Incremental update job configured for {catalog}.{schema} | demo_trigger={ENABLE_DEMO_TRIGGER}")


# COMMAND ----------

# Unified event stream (Silver + live raw_transactions)
silver_df = spark.table(SILVER_TABLE).select(
    "customer_id",
    F.to_timestamp("transaction_timestamp").alias("feature_ts"),
    F.col("transaction_amount").cast("double").alias("transaction_amount"),
    F.coalesce(F.col("beneficiary_id"), F.lit("BEN_UNKNOWN")).alias("beneficiary_id"),
    F.coalesce(F.col("transaction_status"), F.lit("APPROVED")).alias("transaction_status"),
    F.coalesce(F.col("device_id"), F.lit("DEV_UNKNOWN")).alias("device_id"),
    F.coalesce(F.col("ip_address"), F.lit("198.51.100.1")).alias("ip_address"),
)
_rt = spark.table(RAW_TXN_TABLE)
raw_df = _rt.select(
    "customer_id",
    F.date_trunc("second", "transaction_timestamp").alias("feature_ts"),
    F.col("transaction_amount").cast("double").alias("transaction_amount"),
    (F.coalesce(F.col("beneficiary_id"), F.lit("BEN_UNKNOWN")) if "beneficiary_id" in _rt.columns else F.lit("BEN_UNKNOWN")).alias("beneficiary_id"),
    (F.coalesce(F.col("transaction_status"), F.lit("APPROVED")) if "transaction_status" in _rt.columns else F.lit("APPROVED")).alias("transaction_status"),
    (F.coalesce(F.col("device_id"), F.lit("DEV_UNKNOWN")) if "device_id" in _rt.columns else F.lit("DEV_UNKNOWN")).alias("device_id"),
    (F.coalesce(F.col("ip_address"), F.lit("198.51.100.1")) if "ip_address" in _rt.columns else F.lit("198.51.100.1")).alias("ip_address"),
)
events = (
    silver_df.unionByName(raw_df)
    .withColumn("ts_sec", F.unix_timestamp("feature_ts"))
    .withColumn("is_declined", F.when(F.upper(F.col("transaction_status")) == "DECLINED", 1).otherwise(0))
)
print(f"Total unified events: {events.count():,} (raw_transactions: {raw_df.count():,})")


# COMMAND ----------

# Refresh customer_velocity_features & PIT serving snapshot as of t_ref
t_ref_str = spark.sql("SELECT date_format(date_trunc('second', current_timestamp()), 'yyyy-MM-dd HH:mm:ss') AS t").first()["t"]
t_ref = F.to_timestamp(F.lit(t_ref_str))
t_ref_sec = F.unix_timestamp(t_ref)
age = t_ref_sec - F.col("ts_sec")
in_win = lambda secs: (F.col("ts_sec") <= t_ref_sec) & (age <= secs)

snapshot = (
    events.groupBy("customer_id").agg(
        F.coalesce(F.round((t_ref_sec - F.max("ts_sec")) / 86400.0, 2), F.lit(0.0)).alias("account_dormant_days"),
        F.avg(F.when(in_win(30 * 86400), F.col("transaction_amount"))).alias("customer_avg_amount_30d"),
        F.max(F.when(in_win(30 * 86400), F.col("transaction_amount"))).alias("customer_max_amount_30d"),
        F.count(F.when(in_win(30 * 86400), 1)).cast("bigint").alias("customer_txn_count_30d"),
        F.count(F.when(in_win(300), 1)).cast("bigint").alias("txn_count_5m"),
        F.count(F.when(in_win(3600), 1)).cast("bigint").alias("txn_count_1h"),
        F.coalesce(F.sum(F.when(in_win(300), F.col("transaction_amount"))), F.lit(0.0)).alias("amount_sum_5m"),
        F.coalesce(F.sum(F.when(in_win(3600), F.col("transaction_amount"))), F.lit(0.0)).alias("amount_sum_1h"),
        F.size(F.collect_set(F.when(in_win(3600), F.col("beneficiary_id")))).cast("bigint").alias("unique_beneficiaries_1h"),
        F.coalesce(F.sum(F.when(in_win(3600), F.col("is_declined"))), F.lit(0)).cast("bigint").alias("declined_txn_count_1h"),
    )
    .withColumn("feature_ts", t_ref)
)

# MERGE serving snapshot into PIT table
if spark.catalog.tableExists(PIT_TABLE):
    pit_cols = spark.table(PIT_TABLE).columns
    snap_pit = snapshot.select(*[c for c in pit_cols if c in snapshot.columns]).withColumn("_delete", F.lit(False))
    ev_keys = events.select("customer_id", "feature_ts").distinct()
    stale = spark.table(PIT_TABLE).filter(F.col("feature_ts") < t_ref).join(ev_keys, ["customer_id", "feature_ts"], "left_anti").withColumn("_delete", F.lit(True))
    src = snap_pit.unionByName(stale)
    update_cols = [c for c in pit_cols if c not in ("customer_id", "feature_ts")]
    (DeltaTable.forName(spark, PIT_TABLE).alias("t")
     .merge(src.alias("s"), "t.customer_id = s.customer_id AND t.feature_ts = s.feature_ts")
     .whenMatchedDelete(condition="s._delete")
     .whenMatchedUpdate(set={c: f"s.{c}" for c in update_cols})
     .whenNotMatchedInsert(condition="NOT s._delete", values={c: f"s.{c}" for c in pit_cols})
     .execute())
    print(f"✓ Refreshed PIT serving snapshot as of {t_ref_str} IST.")

# MERGE latest customer_velocity_features
if spark.catalog.tableExists(VEL_TABLE):
    vel_src = snapshot.drop("account_dormant_days").withColumnRenamed("feature_ts", "as_of_ts").withColumn("as_of_ts", F.date_format("as_of_ts", "yyyy-MM-dd'T'HH:mm:ss"))
    vel_cols = [c for c in spark.table(VEL_TABLE).columns if c in vel_src.columns]
    (DeltaTable.forName(spark, VEL_TABLE).alias("t")
     .merge(vel_src.select(*vel_cols).alias("s"), "t.customer_id = s.customer_id")
     .whenMatchedUpdate(set={c: f"s.{c}" for c in vel_cols if c != "customer_id"})
     .whenNotMatchedInsert(values={c: f"s.{c}" for c in vel_cols})
     .execute())
    print(f"✓ Refreshed {VEL_TABLE} ({spark.table(VEL_TABLE).count():,} customers).")


# COMMAND ----------

# Incremental entity risk stats (beneficiary 24h inflow & unique senders; device customer count)
ben_agg = events.groupBy("beneficiary_id").agg(
    F.count(F.when(in_win(86400), 1)).cast("bigint").alias("beneficiary_txn_count_24h"),
    F.coalesce(F.sum(F.when(in_win(86400), F.col("transaction_amount"))), F.lit(0.0)).alias("beneficiary_amount_sum_24h"),
    F.countDistinct("customer_id").cast("bigint").alias("beneficiary_unique_customer_count"),
)
if spark.catalog.tableExists(BEN_TABLE):
    (DeltaTable.forName(spark, BEN_TABLE).alias("t")
     .merge(ben_agg.alias("s"), "t.beneficiary_id = s.beneficiary_id")
     .whenMatchedUpdate(set={
         "beneficiary_txn_count_24h": "s.beneficiary_txn_count_24h",
         "beneficiary_amount_sum_24h": "s.beneficiary_amount_sum_24h",
         "beneficiary_unique_customer_count": "s.beneficiary_unique_customer_count",
     }).execute())
    print(f"✓ Refreshed {BEN_TABLE} rolling 24h & mule-account metrics.")

dev_agg = events.groupBy("device_id").agg(F.countDistinct("customer_id").cast("bigint").alias("device_customer_count"))
if spark.catalog.tableExists(DEV_TABLE):
    (DeltaTable.forName(spark, DEV_TABLE).alias("t")
     .merge(dev_agg.alias("s"), "t.device_id = s.device_id")
     .whenMatchedUpdate(set={"device_customer_count": "s.device_customer_count"})
     .execute())
    print(f"✓ Refreshed {DEV_TABLE} shared-device counts.")
