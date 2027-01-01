# Databricks notebook source
# MAGIC %md
# MAGIC # Databricks-Native CI/CD & MLOps Workflows Setup (3 Environments — Zero Git Required!)
# MAGIC
# MAGIC Creates **4 Lakeflow Jobs (Workflows)** for full 3-environment promotion across separate Unity Catalogs
# MAGIC in the same workspace (**`fraud_dev` → `fraud_staging` → `fraud_prod`**):
# MAGIC
# MAGIC 1. **`Fraud MLOps - 1. Drift & Health Monitor`** (Daily `06:00 IST` on `fraud_prod`):
# MAGIC    `17_data_drift_monitoring` → `18_model_drift_monitoring` → `Condition(retrain_recommended == true)` → triggers Job 2.
# MAGIC 2. **`Fraud MLOps - 2. Challenger Train & Shadow Gate`** (`fraud_dev` vs `fraud_prod`):
# MAGIC    `06_point_in_time_training` (in `fraud_dev` + feedback labels) → `07_deploy_serving_endpoint` (Shadow, zero user impact) → `19_ab_testing_evaluation` (Batch OOT + Shadow RT logs) → `Condition(challenger_wins == true)` → optionally triggers Job 3A.
# MAGIC 3. **`Fraud MLOps - 3A. Promote Dev to Staging`** (`fraud_dev` → `fraud_staging`):
# MAGIC    `20_promote_champion_to_prod` (re-binds to `fraud_staging` PIT tables, sets `@staging_candidate`, deploys staging endpoint + smoke test).
# MAGIC 4. **`Fraud MLOps - 3B. Promote Staging to Prod Champion`** (`fraud_staging` → `fraud_prod`):
# MAGIC    `20_promote_champion_to_prod` (re-binds to `fraud_prod` PIT tables, backs up `@previous_champion`, sets `@champion`, deploys 100% endpoint + smoke test + auto-rollback) → `14_batch_prediction` (re-scores `fraud_prod`).
# MAGIC
# MAGIC All jobs declare `job_parameters` (`config_version`) so the **Control Panel App** launches them cleanly via `w.jobs.run_now(..., job_parameters=...)`!
# MAGIC

# COMMAND ----------

# MAGIC %pip install --upgrade "databricks-sdk>=0.40.0" --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import os
import sys
from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")
_this_dir = os.path.dirname(dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get())

dbutils.widgets.text("config_table", "fraud_prod.default.mlops_use_case_config", "YAML Config Delta Table")
dbutils.widgets.text("config_version", "ACTIVE", "Pinned Config Version (or ACTIVE)")
dbutils.widgets.dropdown("load_from_yaml", "true", ["true", "false"], "Auto-Load Catalogs/Jobs/Schedules from YAML?")
dbutils.widgets.text("notebook_dir", _this_dir, "Workspace Folder Containing Notebooks")
dbutils.widgets.text("frontend_dir", f"{_this_dir}/frontend", "Workspace Folder Containing fraud_features.py")
dbutils.widgets.text("dev_catalog", "fraud_dev", "Dev Catalog (Challenger)")
dbutils.widgets.text("dev_schema", "default", "Dev Schema")
dbutils.widgets.text("staging_catalog", "fraud_staging", "Staging Catalog (Pre-Prod)")
dbutils.widgets.text("staging_schema", "default", "Staging Schema")
dbutils.widgets.text("prod_catalog", "fraud_prod", "Prod Catalog (Champion)")
dbutils.widgets.text("prod_schema", "default", "Prod Schema")
dbutils.widgets.text("model_base_name", "fraud_transaction_binary_classifier", "UC Model Base Name")
dbutils.widgets.text("staging_endpoint_name", "fraud_detection_endpoint_staging", "Staging Serving Endpoint")
dbutils.widgets.text("prod_endpoint_name", "fraud_detection_endpoint_pit", "Prod Serving Endpoint (100% Champion)")
dbutils.widgets.text("shadow_endpoint_name", "fraud_detection_endpoint_shadow", "Shadow Serving Endpoint (Challenger)")
dbutils.widgets.dropdown("auto_promote", "false", ["false", "true"], "Auto-Trigger Staging Promotion When Gate Passes?")
dbutils.widgets.dropdown("unpause_drift_schedule", "false", ["false", "true"], "Unpause Daily Drift Monitor Schedule?")
dbutils.widgets.text("notification_email", "", "Alert Email (optional)")
dbutils.widgets.dropdown("enable_lakehouse_monitor", "false", ["false", "true"], "Attach Lakehouse Quality Monitor?")

CONFIG_TABLE = dbutils.widgets.get("config_table").strip()
CONFIG_VERSION_REQ = dbutils.widgets.get("config_version").strip()
USE_YAML = dbutils.widgets.get("load_from_yaml").strip().lower() == "true"
NB_DIR = dbutils.widgets.get("notebook_dir").strip().rstrip("/")
FRONTEND_DIR = dbutils.widgets.get("frontend_dir").strip().rstrip("/")
DEV_CAT = dbutils.widgets.get("dev_catalog").strip()
DEV_SCH = dbutils.widgets.get("dev_schema").strip()
STG_CAT = dbutils.widgets.get("staging_catalog").strip()
STG_SCH = dbutils.widgets.get("staging_schema").strip()
PROD_CAT = dbutils.widgets.get("prod_catalog").strip()
PROD_SCH = dbutils.widgets.get("prod_schema").strip()
MODEL_BASE = dbutils.widgets.get("model_base_name").strip()
STG_EP = dbutils.widgets.get("staging_endpoint_name").strip()
PROD_EP = dbutils.widgets.get("prod_endpoint_name").strip()
SHADOW_EP = dbutils.widgets.get("shadow_endpoint_name").strip()
AUTO_PROMOTE = dbutils.widgets.get("auto_promote").strip().lower() == "true"
UNPAUSE_SCHED = dbutils.widgets.get("unpause_drift_schedule").strip().lower() == "true"
ALERT_EMAIL = dbutils.widgets.get("notification_email").strip()
ENABLE_LH_MON = dbutils.widgets.get("enable_lakehouse_monitor").strip().lower() == "true"

JOB_DRIFT_NAME = "Fraud MLOps - 1. Drift & Health Monitor"
JOB_TRAIN_AB_NAME = "Fraud MLOps - 2. Challenger Train & Shadow Gate"
JOB_STAGING_NAME = "Fraud MLOps - 3A. Promote Dev to Staging"
JOB_PROD_NAME = "Fraud MLOps - 3B. Promote Staging to Prod Champion"
DRIFT_CRON = "0 0 6 * * ?"
DRIFT_TZ = "Asia/Kolkata"

resolved_cfg_ver = "widget-defaults"
if USE_YAML:
    try:
        _nb_d = _this_dir if _this_dir.startswith("/Workspace") else f"/Workspace{_this_dir}"
        for _cd in (os.path.join(_nb_d, "config"), _nb_d, os.path.join(os.getcwd(), "config"), os.getcwd()):
            if _cd and os.path.exists(os.path.join(_cd, "yaml_config_loader.py")) and _cd not in sys.path:
                sys.path.insert(0, _cd)
        from yaml_config_loader import cfg_get, load_yaml_config
        resolved_cfg_ver, _ycfg = load_yaml_config(spark, CONFIG_TABLE, CONFIG_VERSION_REQ, dbutils_obj=dbutils)
        if _ycfg:
            DEV_CAT = str(cfg_get(_ycfg, "environments.dev_catalog", DEV_CAT))
            DEV_SCH = str(cfg_get(_ycfg, "environments.dev_schema", DEV_SCH))
            STG_CAT = str(cfg_get(_ycfg, "environments.staging_catalog", STG_CAT))
            STG_SCH = str(cfg_get(_ycfg, "environments.staging_schema", STG_SCH))
            PROD_CAT = str(cfg_get(_ycfg, "environments.prod_catalog", PROD_CAT))
            PROD_SCH = str(cfg_get(_ycfg, "environments.prod_schema", PROD_SCH))
            MODEL_BASE = str(cfg_get(_ycfg, "environments.model_base_name", MODEL_BASE))
            STG_EP = str(cfg_get(_ycfg, "environments.staging_endpoint_name", STG_EP))
            PROD_EP = str(cfg_get(_ycfg, "environments.prod_endpoint_name", PROD_EP))
            SHADOW_EP = str(cfg_get(_ycfg, "environments.shadow_endpoint_name", SHADOW_EP))
            AUTO_PROMOTE = bool(cfg_get(_ycfg, "governance.auto_promote", AUTO_PROMOTE))
            JOB_DRIFT_NAME = str(cfg_get(_ycfg, "jobs.drift_monitor_job_name", JOB_DRIFT_NAME))
            JOB_TRAIN_AB_NAME = str(cfg_get(_ycfg, "jobs.challenger_train_ab_job_name", JOB_TRAIN_AB_NAME))
            JOB_STAGING_NAME = str(cfg_get(_ycfg, "jobs.staging_promotion_job_name", JOB_STAGING_NAME))
            JOB_PROD_NAME = str(cfg_get(_ycfg, "jobs.prod_promotion_job_name", JOB_PROD_NAME))
            DRIFT_CRON = str(cfg_get(_ycfg, "schedules.drift_monitor_cron", DRIFT_CRON))
            DRIFT_TZ = str(cfg_get(_ycfg, "schedules.drift_monitor_timezone", DRIFT_TZ))
            print(f"✓ Loaded YAML config '{resolved_cfg_ver}' (dev={DEV_CAT}, stg={STG_CAT}, prod={PROD_CAT}, cron='{DRIFT_CRON}')")
    except Exception as _ye:
        print(f"ℹ️ YAML config loader skipped (using widgets): {_ye}")

w = WorkspaceClient()

COMMON_PARAMS = [jobs.JobParameterDefinition(name="config_version", default="manual")]

email_notif = jobs.JobEmailNotifications(
    on_failure=[ALERT_EMAIL] if ALERT_EMAIL else None,
    on_success=[ALERT_EMAIL] if ALERT_EMAIL else None,
) if ALERT_EMAIL else None


def _upsert_job(name: str, **kwargs) -> int:
    existing = list(w.jobs.list(name=name))
    if existing:
        jid = existing[0].job_id
        w.jobs.reset(job_id=jid, new_settings=jobs.JobSettings(name=name, **kwargs))
        print(f"🔄 Updated job '{name}' (job_id={jid})")
        return jid
    created = w.jobs.create(name=name, **kwargs)
    print(f"✓ Created job '{name}' (job_id={created.job_id})")
    return created.job_id


def _nb(path: str, params: dict) -> jobs.NotebookTask:
    return jobs.NotebookTask(notebook_path=f"{NB_DIR}/{path}", base_parameters=params, source=jobs.Source.WORKSPACE)


# COMMAND ----------

# JOB 3B: Promote Staging (@staging_candidate) -> Prod (@champion) via Canary (10% -> 50% -> 100%) + Re-score Batch
PROD_JOB_PARAMS = [
    jobs.JobParameterDefinition(name="config_version", default="manual"),
    jobs.JobParameterDefinition(name="rollout_mode", default="canary"),
    jobs.JobParameterDefinition(name="canary_traffic_pct", default="100"),
]
prod_job_id = _upsert_job(
    JOB_PROD_NAME,
    description="Promotes approved fraud_staging@staging_candidate -> fraud_prod@champion with Databricks TrafficConfig Canary (10% -> 50% -> 100%), @previous_champion backup, smoke test + auto-rollback, and batch refresh.",
    max_concurrent_runs=1,
    parameters=PROD_JOB_PARAMS,
    email_notifications=email_notif,
    tasks=[
        jobs.Task(
            task_key="promote_staging_to_prod",
            notebook_task=_nb("20_promote_champion_to_prod", {
                "dev_catalog": STG_CAT,
                "dev_schema": STG_SCH,
                "prod_catalog": PROD_CAT,
                "prod_schema": PROD_SCH,
                "model_base_name": MODEL_BASE,
                "challenger_alias": "staging_candidate",
                "champion_alias": "champion",
                "previous_champion_alias": "previous_champion",
                "prod_endpoint_name": PROD_EP,
                "rollout_mode": "{{job.parameters.rollout_mode}}",
                "canary_traffic_pct": "{{job.parameters.canary_traffic_pct}}",
                "enable_inference_table": "true",
                "auto_rollback": "true",
                "skip_gate_check": "false",
                "config_table": CONFIG_TABLE,
                "config_version": "{{job.parameters.config_version}}",
                "approved_by": "github-actions-or-control-panel",
                "frontend_dir": FRONTEND_DIR,
            }),
        ),
        jobs.Task(
            task_key="refresh_batch_predictions_champion",
            depends_on=[jobs.TaskDependency(task_key="promote_staging_to_prod")],
            notebook_task=_nb("14_batch_prediction", {
                "catalog_name": PROD_CAT,
                "schema_name": PROD_SCH,
                "model_catalog": PROD_CAT,
                "model_schema": PROD_SCH,
                "model_alias": "champion",
                "frontend_dir": FRONTEND_DIR,
            }),
        ),
    ],
)

# JOB 3A: Promote Dev (@pit_challenger) -> Staging (@staging_candidate)
staging_job_id = _upsert_job(
    JOB_STAGING_NAME,
    description="Promotes validated fraud_dev@pit_challenger -> fraud_staging@staging_candidate (re-bound to Staging PIT tables) and deploys staging serving endpoint.",
    max_concurrent_runs=1,
    parameters=COMMON_PARAMS,
    email_notifications=email_notif,
    tasks=[
        jobs.Task(
            task_key="promote_dev_to_staging",
            notebook_task=_nb("20_promote_champion_to_prod", {
                "dev_catalog": DEV_CAT,
                "dev_schema": DEV_SCH,
                "prod_catalog": STG_CAT,
                "prod_schema": STG_SCH,
                "model_base_name": MODEL_BASE,
                "challenger_alias": "pit_challenger",
                "champion_alias": "staging_candidate",
                "previous_champion_alias": "previous_staging",
                "prod_endpoint_name": STG_EP,
                "enable_inference_table": "true",
                "auto_rollback": "true",
                "skip_gate_check": "false",
                "config_table": CONFIG_TABLE,
                "config_version": "{{job.parameters.config_version}}",
                "approved_by": "control-panel-staging-gate",
                "frontend_dir": FRONTEND_DIR,
            }),
        ),
    ],
)

# JOB 2: Train Dev Challenger (with analyst feedback) -> Shadow Endpoint -> A/B Gate vs Prod Champion
train_ab_tasks = [
    jobs.Task(
        task_key="train_pit_challenger",
        notebook_task=_nb("06_point_in_time_training", {
            "catalog_name": DEV_CAT,
            "schema_name": DEV_SCH,
            "config_version": "{{job.parameters.config_version}}",
            "include_feedback_labels": "true",
            "frontend_dir": FRONTEND_DIR,
        }),
    ),
    jobs.Task(
        task_key="deploy_shadow_endpoint",
        depends_on=[jobs.TaskDependency(task_key="train_pit_challenger")],
        notebook_task=_nb("07_deploy_serving_endpoint", {
            "catalog_name": DEV_CAT,
            "schema_name": DEV_SCH,
            "model_alias": "pit_challenger",
            "endpoint_name": SHADOW_EP,
            "enable_inference_table": "true",
        }),
    ),
    jobs.Task(
        task_key="ab_shadow_gate",
        depends_on=[jobs.TaskDependency(task_key="deploy_shadow_endpoint")],
        notebook_task=_nb("19_ab_testing_evaluation", {
            "dev_catalog": DEV_CAT,
            "dev_schema": DEV_SCH,
            "prod_catalog": PROD_CAT,
            "prod_schema": PROD_SCH,
            "config_table": CONFIG_TABLE,
            "config_version": "{{job.parameters.config_version}}",
            "model_base_name": MODEL_BASE,
            "champion_alias": "champion",
            "challenger_alias": "pit_challenger",
            "require_shadow_logs": "false",
            "allow_bootstrap_champion": "true",
            "frontend_dir": FRONTEND_DIR,
        }),
    ),
    jobs.Task(
        task_key="check_challenger_wins",
        depends_on=[jobs.TaskDependency(task_key="ab_shadow_gate")],
        condition_task=jobs.ConditionTask(
            op=jobs.ConditionTaskOp.EQUAL_TO,
            left="{{tasks.ab_shadow_gate.values.challenger_wins}}",
            right="true",
        ),
    ),
]
if AUTO_PROMOTE:
    train_ab_tasks.append(
        jobs.Task(
            task_key="trigger_staging_promotion",
            depends_on=[jobs.TaskDependency(task_key="check_challenger_wins", outcome="true")],
            run_job_task=jobs.RunJobTask(job_id=staging_job_id),
        )
    )

train_ab_job_id = _upsert_job(
    JOB_TRAIN_AB_NAME,
    description="Trains fraud_dev@pit_challenger (merging feedback labels), deploys 0-impact shadow endpoint, runs Batch OOT + Shadow RT A/B gate against fraud_prod@champion.",
    max_concurrent_runs=1,
    parameters=COMMON_PARAMS,
    email_notifications=email_notif,
    tasks=train_ab_tasks,
)

# JOB 1: Daily Data Drift & Model Drift Monitor on PROD -> Auto-Trigger Job 2
drift_job_id = _upsert_job(
    JOB_DRIFT_NAME,
    description="Monitors 47-feature data drift and model drift on fraud_prod, auto-triggers Dev Challenger retraining when drift breaches threshold.",
    max_concurrent_runs=1,
    parameters=COMMON_PARAMS,
    email_notifications=email_notif,
    schedule=jobs.CronSchedule(
        quartz_cron_expression=DRIFT_CRON,
        timezone_id=DRIFT_TZ,
        pause_status=jobs.PauseStatus.UNPAUSED if UNPAUSE_SCHED else jobs.PauseStatus.PAUSED,
    ),
    tasks=[
        jobs.Task(
            task_key="data_drift_monitoring",
            notebook_task=_nb("17_data_drift_monitoring", {
                "catalog_name": PROD_CAT,
                "schema_name": PROD_SCH,
                "config_table": CONFIG_TABLE,
                "config_version": "{{job.parameters.config_version}}",
                "frontend_dir": FRONTEND_DIR,
            }),
        ),
        jobs.Task(
            task_key="model_drift_monitoring",
            depends_on=[jobs.TaskDependency(task_key="data_drift_monitoring")],
            notebook_task=_nb("18_model_drift_monitoring", {
                "catalog_name": PROD_CAT,
                "schema_name": PROD_SCH,
                "config_table": CONFIG_TABLE,
                "config_version": "{{job.parameters.config_version}}",
                "model_name": f"{PROD_CAT}.{PROD_SCH}.{MODEL_BASE}",
                "model_alias": "champion",
                "frontend_dir": FRONTEND_DIR,
            }),
        ),
        jobs.Task(
            task_key="check_retrain_needed",
            depends_on=[jobs.TaskDependency(task_key="model_drift_monitoring")],
            condition_task=jobs.ConditionTask(
                op=jobs.ConditionTaskOp.EQUAL_TO,
                left="{{tasks.model_drift_monitoring.values.retrain_recommended}}",
                right="true",
            ),
        ),
        jobs.Task(
            task_key="trigger_challenger_pipeline",
            depends_on=[jobs.TaskDependency(task_key="check_retrain_needed", outcome="true")],
            run_job_task=jobs.RunJobTask(job_id=train_ab_job_id),
        ),
    ],
)

print("=" * 74)
print("  3-ENVIRONMENT DATABRICKS-NATIVE CI/CD READY (DEV -> STAGING -> PROD)")
print("=" * 74)
print(f"  Job 1  (Drift on {PROD_CAT})            : id={drift_job_id}")
print(f"  Job 2  (Train {DEV_CAT} & Shadow Gate)  : id={train_ab_job_id}")
print(f"  Job 3A ({DEV_CAT} -> {STG_CAT})         : id={staging_job_id}")
print(f"  Job 3B ({STG_CAT} -> {PROD_CAT})        : id={prod_job_id}")
print(f"  All jobs declare `job_parameters`: [config_version]")
print("=" * 74)


# COMMAND ----------

# Optional: Attach native Databricks Lakehouse Monitoring (Quality Monitor)
if ENABLE_LH_MON:
    from databricks.sdk.service.catalog import MonitorSnapshot
    target_tbl = f"{PROD_CAT}.{PROD_SCH}.real_time_fraud_predictions"
    try:
        w.quality_monitors.get(table_name=target_tbl)
        print(f"✓ Lakehouse Monitor already exists on {target_tbl}.")
    except Exception:
        try:
            w.quality_monitors.create(
                table_name=target_tbl,
                output_schema_name=f"{PROD_CAT}.{PROD_SCH}",
                assets_dir=f"/Shared/lakehouse_monitoring/{PROD_CAT}_{PROD_SCH}",
                snapshot=MonitorSnapshot(),
            )
            print(f"✓ Created Lakehouse Quality Monitor on {target_tbl}.")
        except Exception as e:
            print(f"ℹ️ Lakehouse Monitor creation skipped: {e}")
