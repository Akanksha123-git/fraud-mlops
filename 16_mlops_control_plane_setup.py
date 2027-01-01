# Databricks notebook source
# MAGIC %md
# MAGIC # Agentic MLOps Control Plane — Setup (No Git Required)
# MAGIC
# MAGIC Creates the Unity Catalog metadata store that replaces Git-based YAML and powers the standalone
# MAGIC **MLOps Control Panel App** (`control_panel/`):
# MAGIC 1. **UC Volume**: `{catalog}.{schema}.mlops_config` storing `fraud_detection.yaml` snapshots.
# MAGIC 2. **`mlops_use_case_config`**: versioned YAML history (`config_version` SHA-256 hash, status `ACTIVE`/`SUPERSEDED`/`DRAFT`, author, notes).
# MAGIC 3. **`mlops_action_proposals`**: human-in-the-loop approval queue written by the MLOps Agent (`PENDING` → `APPROVED` / `REJECTED` / `EXECUTED` / `FAILED`).
# MAGIC 4. **`mlops_run_history`**: end-to-end traceability linking `config_version` ↔ `proposal_id` ↔ `job_run_id` ↔ `ab_run_id` ↔ `promo_id` ↔ `model_version`.
# MAGIC
# MAGIC Idempotent — safe to re-run anytime.
# MAGIC

# COMMAND ----------

# MAGIC %pip install pyyaml --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import hashlib
import os
import yaml
import pandas as pd

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")

dbutils.widgets.text("catalog_name", "workspace", "Catalog Name")
dbutils.widgets.text("schema_name", "default", "Schema Name")
dbutils.widgets.text("volume_name", "mlops_config", "UC Volume for YAML Config")
dbutils.widgets.text("config_source_path", "/Workspace/Users/akanksha.mhase@hoonartek.com/config/fraud_detection.yaml", "Initial YAML Source Path")

catalog = dbutils.widgets.get("catalog_name").strip()
schema = dbutils.widgets.get("schema_name").strip()
volume_name = dbutils.widgets.get("volume_name").strip()
config_src = dbutils.widgets.get("config_source_path").strip()

VOLUME_PATH = f"/Volumes/{catalog}/{schema}/{volume_name}"
TARGET_YAML = f"{VOLUME_PATH}/fraud_detection.yaml"
CONFIG_TABLE = f"{catalog}.{schema}.mlops_use_case_config"
PROPOSALS_TABLE = f"{catalog}.{schema}.mlops_action_proposals"
RUN_HISTORY_TABLE = f"{catalog}.{schema}.mlops_run_history"

print(f"✓ Target UC Volume : {VOLUME_PATH}")
print(f"✓ Config Table     : {CONFIG_TABLE}")
print(f"✓ Proposals Table  : {PROPOSALS_TABLE}")
print(f"✓ Run History Table: {RUN_HISTORY_TABLE}")


# COMMAND ----------

# 1. Create UC Volume
spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.{volume_name}")
print(f"✓ Volume ready: {VOLUME_PATH}")

# 2. Create Delta governance tables
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {CONFIG_TABLE} (
        config_version STRING,
        use_case_name STRING,
        yaml_content STRING,
        config_hash STRING,
        status STRING,
        created_by STRING,
        created_at STRING,
        change_note STRING,
        volume_path STRING
    ) USING DELTA
    TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')
""")

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {PROPOSALS_TABLE} (
        proposal_id STRING,
        created_at STRING,
        proposed_by STRING,
        action_type STRING,
        title STRING,
        reason STRING,
        evidence_summary STRING,
        target_params_json STRING,
        config_version STRING,
        status STRING,
        approved_by STRING,
        approved_at STRING,
        approval_note STRING,
        executed_job_id STRING,
        executed_run_id STRING,
        execution_error STRING
    ) USING DELTA
    TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')
""")

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {RUN_HISTORY_TABLE} (
        trace_id STRING,
        started_at STRING,
        triggered_by STRING,
        trigger_source STRING,
        proposal_id STRING,
        action_type STRING,
        config_version STRING,
        job_name STRING,
        job_id STRING,
        job_run_id STRING,
        ab_run_id STRING,
        promo_id STRING,
        model_version STRING,
        status STRING,
        notes STRING
    ) USING DELTA
    TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')
""")

print("✓ Control plane Delta tables ready.")


# COMMAND ----------

# 3. Seed initial YAML into UC Volume & versioned config table (if not already present)
yaml_text = ""
if os.path.exists(config_src):
    with open(config_src, "r", encoding="utf-8") as f:
        yaml_text = f.read()
else:
    raise FileNotFoundError(
        f"Config YAML not found at '{config_src}'. Upload config/fraud_detection.yaml to your workspace first."
    )

parsed = yaml.safe_load(yaml_text)
assert isinstance(parsed, dict) and "use_case" in parsed and "environments" in parsed, "Invalid fraud_detection.yaml structure!"

cfg_hash = hashlib.sha256(yaml_text.encode("utf-8")).hexdigest()[:12]
cfg_version = f"cfg-{cfg_hash}"
use_case_name = str(parsed["use_case"].get("name", "banking_fraud_detection"))
now_ts = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d %H:%M:%S")

# Write active YAML + versioned snapshot to UC Volume
with open(TARGET_YAML, "w", encoding="utf-8") as f:
    f.write(yaml_text)
snapshot_path = f"{VOLUME_PATH}/fraud_detection_{cfg_version}.yaml"
with open(snapshot_path, "w", encoding="utf-8") as f:
    f.write(yaml_text)

existing = spark.table(CONFIG_TABLE).filter(f"config_version = '{cfg_version}'").count()
if existing == 0:
    spark.sql(f"UPDATE {CONFIG_TABLE} SET status = 'SUPERSEDED' WHERE use_case_name = '{use_case_name}' AND status = 'ACTIVE'")
    row_pd = pd.DataFrame([{
        "config_version": cfg_version,
        "use_case_name": use_case_name,
        "yaml_content": yaml_text,
        "config_hash": cfg_hash,
        "status": "ACTIVE",
        "created_by": "setup-notebook",
        "created_at": now_ts,
        "change_note": "Initial metadata-driven config seed (replaces Git YAML)",
        "volume_path": snapshot_path,
    }])
    spark.createDataFrame(row_pd).write.format("delta").mode("append").saveAsTable(CONFIG_TABLE)
    print(f"✓ Seeded ACTIVE config version: {cfg_version}")
else:
    print(f"✓ Config version {cfg_version} already recorded — leaving unchanged.")

display(spark.table(CONFIG_TABLE).orderBy("created_at", ascending=False))
