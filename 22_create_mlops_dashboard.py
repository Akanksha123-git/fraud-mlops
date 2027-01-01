# Databricks notebook source
# MAGIC %md
# MAGIC # Create Databricks AI/BI (Lakeview) MLOps Showcase Dashboard
# MAGIC
# MAGIC Creates and publishes a native **Databricks AI/BI Dashboard** right inside your workspace to showcase:
# MAGIC 1. **Data Drift** (`data_drift_metrics` — top drifting features, PSI/JS scores & status)
# MAGIC 2. **Model Drift** (`model_drift_metrics` — Baseline vs Current PR-AUC/ROC-AUC/Recall & score PSI)
# MAGIC 3. **Shadow A/B Testing** (`ab_test_summary` & `ab_test_realtime_logs` — Champion vs Challenger, zero user impact)
# MAGIC 4. **CI/CD Promotions & Rollbacks** (`model_promotion_history` — version lineage, smoke tests, status)
# MAGIC
# MAGIC No Git required — run once after NB17–NB20 create the tables, then share the published dashboard link!
# MAGIC

# COMMAND ----------

# MAGIC %pip install --upgrade "databricks-sdk>=0.40.0" --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import json
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.dashboards import Dashboard

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")

dbutils.widgets.text("catalog_name", "workspace", "Catalog Name")
dbutils.widgets.text("schema_name", "default", "Schema Name")
dbutils.widgets.text("warehouse_id", "4f4896ff1b50df39", "SQL Warehouse ID")
dbutils.widgets.text("dashboard_name", "Fraud MLOps - Drift, Shadow A/B & Promotions", "Dashboard Display Name")
dbutils.widgets.text("parent_path", "/Shared", "Workspace Parent Folder")

catalog = dbutils.widgets.get("catalog_name").strip()
schema = dbutils.widgets.get("schema_name").strip()
warehouse_id = dbutils.widgets.get("warehouse_id").strip()
dashboard_name = dbutils.widgets.get("dashboard_name").strip()
parent_path = dbutils.widgets.get("parent_path").strip().rstrip("/")

fq = lambda tbl: f"{catalog}.{schema}.{tbl}"

# COMMAND ----------

# Build Lakeview serialized dashboard specification (4 pages: Overview/Drift, Model Drift, Shadow A/B, Promotions)
dashboard_spec = {
    "datasets": [
        {
            "name": "ds_data_drift",
            "displayName": "Data Drift (Latest Run)",
            "query": (
                f"SELECT * FROM {fq('data_drift_metrics')} "
                f"WHERE run_ts = (SELECT MAX(run_ts) FROM {fq('data_drift_metrics')}) "
                "ORDER BY primary_metric_value DESC"
            ),
        },
        {
            "name": "ds_model_drift",
            "displayName": "Model Drift History",
            "query": f"SELECT * FROM {fq('model_drift_metrics')} ORDER BY run_ts DESC",
        },
        {
            "name": "ds_ab_summary",
            "displayName": "Shadow A/B Gate Summary",
            "query": f"SELECT * FROM {fq('ab_test_summary')} ORDER BY eval_ts DESC",
        },
        {
            "name": "ds_shadow_logs",
            "displayName": "Real-Time Shadow Logs",
            "query": f"SELECT * FROM {fq('ab_test_realtime_logs')} ORDER BY ts_ist DESC LIMIT 500",
        },
        {
            "name": "ds_promotions",
            "displayName": "CI/CD Promotion Audit",
            "query": f"SELECT * FROM {fq('model_promotion_history')} ORDER BY promo_ts DESC",
        },
    ],
    "pages": [
        {
            "name": "pg_drift",
            "displayName": "Data & Model Drift",
            "layout": [
                {
                    "widget": {
                        "name": "w_data_drift_bar",
                        "queries": [{"name": "main_query", "query": {"datasetName": "ds_data_drift", "fields": [{"name": "feature_name", "expression": "`feature_name`"}, {"name": "primary_metric_value", "expression": "`primary_metric_value`"}, {"name": "drift_status", "expression": "`drift_status`"}], "disaggregated": True}}],
                        "spec": {"version": 3, "widgetType": "bar", "encodings": {"x": {"fieldName": "primary_metric_value", "scale": {"type": "quantitative"}, "displayName": "PSI / JS Score"}, "y": {"fieldName": "feature_name", "scale": {"type": "categorical"}, "displayName": "Feature"}, "color": {"fieldName": "drift_status", "scale": {"type": "categorical"}, "displayName": "Status"}}, "frame": {"showTitle": True, "title": "Feature Drift Scores (Latest Run)"}},
                    },
                    "position": {"x": 0, "y": 0, "width": 6, "height": 6},
                },
                {
                    "widget": {
                        "name": "w_model_drift_tbl",
                        "queries": [{"name": "main_query", "query": {"datasetName": "ds_model_drift", "fields": [{"name": "run_ts", "expression": "`run_ts`"}, {"name": "scope", "expression": "`scope`"}, {"name": "metric_name", "expression": "`metric_name`"}, {"name": "baseline_value", "expression": "`baseline_value`"}, {"name": "metric_value", "expression": "`metric_value`"}, {"name": "delta_value", "expression": "`delta_value`"}, {"name": "drift_status", "expression": "`drift_status`"}], "disaggregated": True}}],
                        "spec": {"version": 2, "widgetType": "table", "frame": {"showTitle": True, "title": "Model Drift Metrics (Baseline vs Current)"}},
                    },
                    "position": {"x": 0, "y": 6, "width": 6, "height": 6},
                },
            ],
        },
        {
            "name": "pg_ab_promo",
            "displayName": "Shadow A/B & Promotions",
            "layout": [
                {
                    "widget": {
                        "name": "w_ab_tbl",
                        "queries": [{"name": "main_query", "query": {"datasetName": "ds_ab_summary", "fields": [{"name": "ab_run_id", "expression": "`ab_run_id`"}, {"name": "eval_ts", "expression": "`eval_ts`"}, {"name": "champion_version", "expression": "`champion_version`"}, {"name": "challenger_version", "expression": "`challenger_version`"}, {"name": "champ_pr_auc", "expression": "`champ_pr_auc`"}, {"name": "chall_pr_auc", "expression": "`chall_pr_auc`"}, {"name": "delta_pr_auc", "expression": "`delta_pr_auc`"}, {"name": "mcnemar_p_value", "expression": "`mcnemar_p_value`"}, {"name": "challenger_wins", "expression": "`challenger_wins`"}, {"name": "verdict_reason", "expression": "`verdict_reason`"}], "disaggregated": True}}],
                        "spec": {"version": 2, "widgetType": "table", "frame": {"showTitle": True, "title": "Champion vs Challenger A/B Gate Verdicts"}},
                    },
                    "position": {"x": 0, "y": 0, "width": 6, "height": 4},
                },
                {
                    "widget": {
                        "name": "w_shadow_scatter",
                        "queries": [{"name": "main_query", "query": {"datasetName": "ds_shadow_logs", "fields": [{"name": "champion_prob", "expression": "`champion_prob`"}, {"name": "challenger_prob", "expression": "`challenger_prob`"}, {"name": "agreement", "expression": "`agreement`"}], "disaggregated": True}}],
                        "spec": {"version": 3, "widgetType": "scatter", "encodings": {"x": {"fieldName": "champion_prob", "scale": {"type": "quantitative"}, "displayName": "Champion P(fraud)"}, "y": {"fieldName": "challenger_prob", "scale": {"type": "quantitative"}, "displayName": "Challenger P(fraud)"}, "color": {"fieldName": "agreement", "scale": {"type": "categorical"}, "displayName": "Agree"}}, "frame": {"showTitle": True, "title": "Real-Time Shadow A/B Probabilities (Zero User Impact)"}},
                    },
                    "position": {"x": 0, "y": 4, "width": 6, "height": 5},
                },
                {
                    "widget": {
                        "name": "w_promo_tbl",
                        "queries": [{"name": "main_query", "query": {"datasetName": "ds_promotions", "fields": [{"name": "promo_id", "expression": "`promo_id`"}, {"name": "promo_ts", "expression": "`promo_ts`"}, {"name": "source_challenger_version", "expression": "`source_challenger_version`"}, {"name": "previous_champion_version", "expression": "`previous_champion_version`"}, {"name": "new_champion_version", "expression": "`new_champion_version`"}, {"name": "deploy_status", "expression": "`deploy_status`"}, {"name": "rollback_performed", "expression": "`rollback_performed`"}, {"name": "smoke_test_latency_ms", "expression": "`smoke_test_latency_ms`"}, {"name": "approved_by", "expression": "`approved_by`"}], "disaggregated": True}}],
                        "spec": {"version": 2, "widgetType": "table", "frame": {"showTitle": True, "title": "CI/CD Promotion & Rollback History"}},
                    },
                    "position": {"x": 0, "y": 9, "width": 6, "height": 4},
                },
            ],
        },
    ],
}

w = WorkspaceClient()
serialized = json.dumps(dashboard_spec)

created = w.lakeview.create(
    Dashboard(
        display_name=dashboard_name,
        parent_path=parent_path,
        warehouse_id=warehouse_id,
        serialized_dashboard=serialized,
    )
)
w.lakeview.publish(dashboard_id=created.dashboard_id, warehouse_id=warehouse_id, embed_credentials=True)

host = w.config.host.rstrip("/")
dash_url = f"{host}/dashboardsv3/{created.dashboard_id}/published"
print("=" * 72)
print("✓ PUBLISHED DATABRICKS AI/BI DASHBOARD")
print(f"  Name : {dashboard_name}")
print(f"  ID   : {created.dashboard_id}")
print(f"  URL  : {dash_url}")
print("=" * 72)
