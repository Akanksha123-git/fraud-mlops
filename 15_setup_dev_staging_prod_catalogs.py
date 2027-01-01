# Databricks notebook source
# MAGIC %md
# MAGIC # Setup 3-Environment Unity Catalogs: `fraud_dev` → `fraud_staging` → `fraud_prod`
# MAGIC
# MAGIC Creates **3 isolated Unity Catalog environments inside the same Databricks workspace** (shared metastore, no Git needed):
# MAGIC - **`fraud_dev.default`** — Feature engineering, retraining, and **`@pit_challenger`**
# MAGIC - **`fraud_staging.default`** — Pre-prod Shadow A/B validation & **`@staging_candidate`**
# MAGIC - **`fraud_prod.default`** — Live **`@champion`** (100% user traffic, zero user impact) + governance/monitoring tables
# MAGIC
# MAGIC Optionally `DEEP CLONE`s your existing `workspace.default` tables into the new catalogs so all 3 environments
# MAGIC are immediately runnable end-to-end. Safe & idempotent!
# MAGIC

# COMMAND ----------

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")

dbutils.widgets.text("source_catalog", "workspace", "Existing Seed Catalog to Clone From")
dbutils.widgets.text("source_schema", "default", "Existing Seed Schema")
dbutils.widgets.text("dev_catalog", "fraud_dev", "Dev Catalog")
dbutils.widgets.text("staging_catalog", "fraud_staging", "Staging Catalog")
dbutils.widgets.text("prod_catalog", "fraud_prod", "Prod Catalog")
dbutils.widgets.text("target_schema", "default", "Schema Name in Each Catalog")
dbutils.widgets.dropdown("clone_seed_tables", "true", ["true", "false"], "DEEP CLONE Existing Seed Tables?")
dbutils.widgets.text("app_service_principal", "", "Optional App SP Client ID / Group to Grant Access")
dbutils.widgets.text("managed_storage_root", "", "Optional MANAGED LOCATION URI (for metastores requiring it)")

SRC_CAT = dbutils.widgets.get("source_catalog").strip()
SRC_SCH = dbutils.widgets.get("source_schema").strip()
DEV_CAT = dbutils.widgets.get("dev_catalog").strip()
STG_CAT = dbutils.widgets.get("staging_catalog").strip()
PROD_CAT = dbutils.widgets.get("prod_catalog").strip()
TGT_SCH = dbutils.widgets.get("target_schema").strip()
CLONE_SEED = dbutils.widgets.get("clone_seed_tables").strip().lower() == "true"
SP_PRINCIPAL = dbutils.widgets.get("app_service_principal").strip()
STORAGE_ROOT = dbutils.widgets.get("managed_storage_root").strip().rstrip("/")

ENV_CATALOGS = [("dev", DEV_CAT), ("staging", STG_CAT), ("prod", PROD_CAT)]
print(f"✓ Environments: DEV={DEV_CAT}.{TGT_SCH} | STAGING={STG_CAT}.{TGT_SCH} | PROD={PROD_CAT}.{TGT_SCH}")


# COMMAND ----------

# 1. Create catalogs, schemas, and UC Volumes
for env_name, cat in ENV_CATALOGS:
    loc_clause = f" MANAGED LOCATION '{STORAGE_ROOT}/{cat}'" if STORAGE_ROOT else ""
    spark.sql(f"CREATE CATALOG IF NOT EXISTS {cat}{loc_clause} COMMENT 'Fraud Detection {env_name.upper()} environment'")
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {cat}.{TGT_SCH} COMMENT 'Fraud Detection {env_name.upper()} schema'")
    spark.sql(f"CREATE VOLUME IF NOT EXISTS {cat}.{TGT_SCH}.mlops_config COMMENT 'Versioned YAML configs ({env_name})'")
    print(f"✓ Ready: {cat}.{TGT_SCH} (+ volume mlops_config)")


# COMMAND ----------

# 2. Optionally DEEP CLONE core data/feature/rule tables from source catalog so every env works immediately
CORE_TABLES = [
    "transactions_bronze",
    "transactions_silver",
    "transactions_fraud_detection_offline_features",
    "transactions_fraud_detection_customer_features",
    "customer_rolling_features_pit",
    "customer_velocity_features",
    "beneficiary_risk_profiles",
    "device_risk_profiles",
    "ip_risk_profiles",
    "fraud_rule_config",
    "fraud_rule_results",
    "raw_transactions",
    "real_time_fraud_predictions",
    "fraud_batch_predictions",
    "fraud_model_predictions",
    "fraud_case_dispositions",
]

if CLONE_SEED:
    for env_name, cat in ENV_CATALOGS:
        if cat == SRC_CAT and TGT_SCH == SRC_SCH:
            print(f"ℹ️ Skipping clone into source catalog {cat}.{TGT_SCH}.")
            continue
        cloned = 0
        for tbl in CORE_TABLES:
            src_fq = f"{SRC_CAT}.{SRC_SCH}.{tbl}"
            dst_fq = f"{cat}.{TGT_SCH}.{tbl}"
            if not spark.catalog.tableExists(src_fq):
                continue
            if spark.catalog.tableExists(dst_fq):
                continue
            try:
                spark.sql(f"CREATE TABLE {dst_fq} DEEP CLONE {src_fq}")
                spark.sql(f"ALTER TABLE {dst_fq} SET TBLPROPERTIES (delta.enableChangeDataFeed = 'true')")
                cloned += 1
            except Exception as e:
                print(f"⚠️ Could not clone {src_fq} -> {dst_fq}: {e}")
        print(f"✓ [{env_name.upper()}] Cloned {cloned} missing table(s) from {SRC_CAT}.{SRC_SCH} -> {cat}.{TGT_SCH}")
else:
    print("ℹ️ clone_seed_tables=false — created empty catalogs/schemas/volumes only.")


# COMMAND ----------

# 3. Ensure MLOps governance & monitoring tables exist in STAGING and PROD
for env_name, cat in [("staging", STG_CAT), ("prod", PROD_CAT)]:
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {cat}.{TGT_SCH}.mlops_use_case_config (
            config_version STRING, use_case_name STRING, yaml_content STRING, config_hash STRING,
            status STRING, created_by STRING, created_at STRING, change_note STRING, volume_path STRING
        ) USING DELTA TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')
    """)
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {cat}.{TGT_SCH}.mlops_action_proposals (
            proposal_id STRING, created_at STRING, proposed_by STRING, action_type STRING,
            title STRING, reason STRING, evidence_summary STRING, target_params_json STRING,
            config_version STRING, status STRING, approved_by STRING, approved_at STRING,
            approval_note STRING, executed_job_id STRING, executed_run_id STRING, execution_error STRING
        ) USING DELTA TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')
    """)
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {cat}.{TGT_SCH}.mlops_run_history (
            trace_id STRING, started_at STRING, triggered_by STRING, trigger_source STRING,
            proposal_id STRING, action_type STRING, config_version STRING, job_name STRING,
            job_id STRING, job_run_id STRING, ab_run_id STRING, promo_id STRING,
            model_version STRING, status STRING, notes STRING
        ) USING DELTA TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')
    """)
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {cat}.{TGT_SCH}.ab_test_realtime_logs (
            transaction_id STRING, ts_ist STRING, customer_id STRING,
            champion_endpoint STRING, champion_prob DOUBLE, champion_decision STRING, champion_latency_ms DOUBLE,
            shadow_endpoint STRING, challenger_prob DOUBLE, challenger_decision STRING, challenger_latency_ms DOUBLE,
            agreement INT, shadow_error STRING
        ) USING DELTA
    """)
    print(f"✓ [{env_name.upper()}] Governance & Shadow A/B tables ready in {cat}.{TGT_SCH}")


# COMMAND ----------

# 4. Grant privileges to App Service Principal / Group (when provided)
if SP_PRINCIPAL:
    principal_sql = f"`{SP_PRINCIPAL}`"
    for env_name, cat in ENV_CATALOGS:
        spark.sql(f"GRANT USE CATALOG ON CATALOG {cat} TO {principal_sql}")
        spark.sql(f"GRANT USE SCHEMA ON SCHEMA {cat}.{TGT_SCH} TO {principal_sql}")
        if env_name == "dev":
            spark.sql(f"GRANT SELECT, EXECUTE ON SCHEMA {cat}.{TGT_SCH} TO {principal_sql}")
        else:
            spark.sql(f"GRANT SELECT, MODIFY, CREATE TABLE, EXECUTE ON SCHEMA {cat}.{TGT_SCH} TO {principal_sql}")
            spark.sql(f"GRANT READ VOLUME, WRITE VOLUME ON VOLUME {cat}.{TGT_SCH}.mlops_config TO {principal_sql}")
        print(f"✓ Granted {env_name.upper()} privileges on {cat}.{TGT_SCH} to {SP_PRINCIPAL}")
else:
    print("ℹ️ No app_service_principal set — run GRANT statements after creating the Databricks Apps.")

print("=" * 72)
print("  3-ENVIRONMENT SETUP COMPLETE (SAME WORKSPACE, SEPARATE CATALOGS)")
print(f"  DEV     : {DEV_CAT}.{TGT_SCH}  (@pit_challenger)")
print(f"  STAGING : {STG_CAT}.{TGT_SCH}  (@staging_candidate -> Shadow A/B)")
print(f"  PROD    : {PROD_CAT}.{TGT_SCH}  (@champion — 100% live traffic)")
print("=" * 72)
