# Databricks notebook source
# MAGIC %md
# MAGIC # Setup: Raw Transactions Lakebase Sync & Continuous Feature Update Job
# MAGIC
# MAGIC Idempotently sets up:
# MAGIC 1. CONTINUOUS Lakebase synced table `raw_transactions` → `raw_transactions_online` (PK: `transaction_id` when present).
# MAGIC 2. Continuous Databricks Job running `08_incremental_customer_feature_updates`.
# MAGIC

# COMMAND ----------

import importlib.metadata as md, subprocess, sys
before = md.version("databricks-sdk")
subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", "databricks-sdk>=0.118.0"])
after = md.version("databricks-sdk")
print(f"databricks-sdk: {before} -> {after}")
if before != after:
    dbutils.library.restartPython()


# COMMAND ----------

import os
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound
from databricks.sdk.service import jobs
from databricks.sdk.service.postgres import (
    SyncedTable, SyncedTableSyncedTableSpec,
    SyncedTableSyncedTableSpecSyncedTableSchedulingPolicy as Policy,
)

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")
_this_dir = os.path.dirname(dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get())

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "default")
dbutils.widgets.text("lakebase_project", "fraud-detection-online-store")
dbutils.widgets.text("lakebase_branch", "production")
dbutils.widgets.text("postgres_database", "workspace")
dbutils.widgets.text("feature_notebook_path", f"{_this_dir}/08_incremental_customer_feature_updates")
dbutils.widgets.text("job_name", "Fraud Detection - Incremental Feature & Risk Updates (continuous)")
dbutils.widgets.dropdown("start_job", "false", ["true", "false"])

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
PROJECT = dbutils.widgets.get("lakebase_project")
BRANCH = f"projects/{PROJECT}/branches/{dbutils.widgets.get('lakebase_branch')}"
PG_DATABASE = dbutils.widgets.get("postgres_database")
NB8_PATH = dbutils.widgets.get("feature_notebook_path")
JOB_NAME = dbutils.widgets.get("job_name")
START_JOB = dbutils.widgets.get("start_job") == "true"

SOURCE_TABLE = f"{CATALOG}.{SCHEMA}.raw_transactions"
SYNCED_TABLE = f"{CATALOG}.{SCHEMA}.raw_transactions_online"
PK_COLUMNS = ["transaction_id"] if "transaction_id" in spark.table(SOURCE_TABLE).columns else ["customer_id", "transaction_timestamp"]
print(f"Source: {SOURCE_TABLE} | Synced: {SYNCED_TABLE} | PK: {PK_COLUMNS}")


# COMMAND ----------

w = WorkspaceClient()
w.postgres.get_branch(name=BRANCH)
w.workspace.get_status(NB8_PATH)
spark.sql(f"ALTER TABLE {SOURCE_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")

try:
    w.postgres.get_synced_table(name=f"synced_tables/{SYNCED_TABLE}")
    print(f"Synced table {SYNCED_TABLE} already exists — leaving unchanged.")
except NotFound:
    print(f"Creating {SYNCED_TABLE} (CONTINUOUS, PK {PK_COLUMNS})...")
    w.postgres.create_synced_table(
        synced_table=SyncedTable(spec=SyncedTableSyncedTableSpec(
            source_table_full_name=SOURCE_TABLE, branch=BRANCH, postgres_database=PG_DATABASE,
            primary_key_columns=PK_COLUMNS, scheduling_policy=Policy.CONTINUOUS,
            create_database_objects_if_missing=True,
        )),
        synced_table_id=SYNCED_TABLE,
    ).wait()
    print("✓ Created synced table.")

existing_jobs = list(w.jobs.list(name=JOB_NAME))
if existing_jobs:
    job_id = existing_jobs[0].job_id
    print(f"Job '{JOB_NAME}' already exists (job_id={job_id}).")
else:
    created = w.jobs.create(
        name=JOB_NAME,
        description="Refreshes customer_velocity_features, entity risk profiles, and PIT rolling features for Lakebase sync.",
        continuous=jobs.Continuous(
            pause_status=jobs.PauseStatus.UNPAUSED if START_JOB else jobs.PauseStatus.PAUSED,
            task_retry_mode=jobs.TaskRetryMode.ON_FAILURE,
        ),
        max_concurrent_runs=1,
        queue=jobs.QueueSettings(enabled=True),
        tasks=[jobs.Task(task_key="incremental_feature_updates", notebook_task=jobs.NotebookTask(notebook_path=NB8_PATH, source=jobs.Source.WORKSPACE))],
    )
    job_id = created.job_id
    print(f"✓ Created continuous job '{JOB_NAME}' (job_id={job_id}).")
