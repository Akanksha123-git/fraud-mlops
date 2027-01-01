# Databricks notebook source
# MAGIC %md
# MAGIC # Model Drift Monitoring (Score Drift + Delayed Ground-Truth Performance)
# MAGIC
# MAGIC Monitors `@champion` (or configured alias) for **both** drift signals:
# MAGIC 1. **Prediction / Score Drift (label-free)**: PSI & KS of `ml_fraud_probability` vs baseline holdout, predicted `FRAUD%`/`SUSPICIOUS%` shift, and ML-vs-Rule disagreement rate.
# MAGIC 2. **Concept / Performance Drift (with labels)**:
# MAGIC    - **Batch OOT**: `fraud_batch_predictions` joined with evaluation-only `is_fraud` on the unseen holdout window.
# MAGIC    - **Real-Time Feedback**: `real_time_fraud_predictions` joined with human-in-the-loop `fraud_case_dispositions` (`feedback_label IS NOT NULL`).
# MAGIC
# MAGIC Writes run history to `{catalog}.{schema}.model_drift_metrics` and publishes `retrain_recommended` task value
# MAGIC (OR-combined with upstream `17_data_drift_monitoring` when run inside a Databricks Workflow).
# MAGIC

# COMMAND ----------

# MAGIC %pip install scipy scikit-learn==1.6.1 --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import os
import sys
import uuid
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")

dbutils.widgets.text("catalog_name", "fraud_prod", "Catalog Name")
dbutils.widgets.text("schema_name", "default", "Schema Name")
dbutils.widgets.text("config_table", "fraud_prod.default.mlops_use_case_config", "YAML Config Delta Table")
dbutils.widgets.text("config_version", "ACTIVE", "Pinned Config Version (or ACTIVE)")
dbutils.widgets.dropdown("load_from_yaml", "true", ["true", "false"], "Auto-Load Thresholds from YAML?")
dbutils.widgets.text("model_name", "fraud_prod.default.fraud_transaction_binary_classifier", "UC Model Name")
dbutils.widgets.text("model_alias", "champion", "Monitored Model Alias")
dbutils.widgets.text("score_psi_warn", "0.10", "Score PSI Warning")
dbutils.widgets.text("score_psi_crit", "0.20", "Score PSI Critical")
dbutils.widgets.text("pr_auc_drop_threshold", "0.05", "PR-AUC Drop Retrain Threshold")
dbutils.widgets.text("recall_drop_threshold", "0.05", "Recall Drop Retrain Threshold")
dbutils.widgets.text("min_labeled_rt_rows", "20", "Min RT Case Dispositions for Eval")
dbutils.widgets.text("fraud_threshold", "0.50", "Binary Classification Threshold")
dbutils.widgets.text("frontend_dir", "/Workspace/Users/akanksha.mhase@hoonartek.com/frontend", "Frontend dir")

catalog = dbutils.widgets.get("catalog_name").strip()
schema = dbutils.widgets.get("schema_name").strip()
config_table = dbutils.widgets.get("config_table").strip()
config_version_req = dbutils.widgets.get("config_version").strip()
use_yaml = dbutils.widgets.get("load_from_yaml").strip().lower() == "true"
model_name = dbutils.widgets.get("model_name").strip()
model_alias = dbutils.widgets.get("model_alias").strip()
score_psi_warn = float(dbutils.widgets.get("score_psi_warn"))
score_psi_crit = float(dbutils.widgets.get("score_psi_crit"))
pr_auc_drop_thr = float(dbutils.widgets.get("pr_auc_drop_threshold"))
recall_drop_thr = float(dbutils.widgets.get("recall_drop_threshold"))
min_rt_labels = int(dbutils.widgets.get("min_labeled_rt_rows"))
fraud_thr = float(dbutils.widgets.get("fraud_threshold"))

resolved_cfg_ver = "widget-defaults"
if use_yaml:
    try:
        _nb_p = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
        _nb_d = os.path.dirname(_nb_p if _nb_p.startswith("/Workspace") else f"/Workspace{_nb_p}")
        for _cd in (os.path.join(_nb_d, "config"), _nb_d, os.path.join(os.getcwd(), "config"), os.getcwd()):
            if _cd and os.path.exists(os.path.join(_cd, "yaml_config_loader.py")) and _cd not in sys.path:
                sys.path.insert(0, _cd)
        from yaml_config_loader import cfg_get, load_yaml_config
        resolved_cfg_ver, _ycfg = load_yaml_config(spark, config_table, config_version_req, dbutils_obj=dbutils)
        if _ycfg:
            score_psi_warn = float(cfg_get(_ycfg, "drift_thresholds.score_psi_warn", score_psi_warn))
            score_psi_crit = float(cfg_get(_ycfg, "drift_thresholds.score_psi_crit", score_psi_crit))
            pr_auc_drop_thr = float(cfg_get(_ycfg, "drift_thresholds.pr_auc_drop_threshold", pr_auc_drop_thr))
            recall_drop_thr = float(cfg_get(_ycfg, "drift_thresholds.recall_drop_threshold", recall_drop_thr))
            min_rt_labels = int(cfg_get(_ycfg, "data_and_labels.min_feedback_rows_for_eval", min_rt_labels))
            model_alias = str(cfg_get(_ycfg, "environments.champion_alias", model_alias))
            print(f"✓ Loaded YAML config '{resolved_cfg_ver}' (score_psi_crit={score_psi_crit}, pr_auc_drop={pr_auc_drop_thr}, recall_drop={recall_drop_thr})")
    except Exception as _ye:
        print(f"ℹ️ YAML config loader skipped (using widgets): {_ye}")

BASELINE_PRED_TABLE = f"{catalog}.{schema}.fraud_model_predictions"
BATCH_PRED_TABLE = f"{catalog}.{schema}.fraud_batch_predictions"
RT_PRED_TABLE = f"{catalog}.{schema}.real_time_fraud_predictions"
CASE_DISP_TABLE = f"{catalog}.{schema}.fraud_case_dispositions"
MODEL_DRIFT_TABLE = f"{catalog}.{schema}.model_drift_metrics"

run_id = f"MDRIFT-{uuid.uuid4().hex[:8].upper()}"
run_ts = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d %H:%M:%S")
print(f"✓ Model Drift Run: {run_id} | Model: {model_name}@{model_alias} | Output: {MODEL_DRIFT_TABLE}")


# COMMAND ----------

def compute_psi_scores(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 5 or len(cur) < 5:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    ref_cnt, _ = np.histogram(ref, bins=edges)
    cur_cnt, _ = np.histogram(cur, bins=edges)
    eps = 1e-6
    ref_p = np.clip(ref_cnt / max(ref_cnt.sum(), 1.0), eps, 1.0)
    cur_p = np.clip(cur_cnt / max(cur_cnt.sum(), 1.0), eps, 1.0)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def calc_classification_metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    preds = (probs >= thr).astype(int)
    has_both = len(np.unique(y_true)) == 2
    tn = int(((y_true == 0) & (preds == 0)).sum())
    fp = int(((y_true == 0) & (preds == 1)).sum())
    fpr = fp / max(tn + fp, 1)
    return {
        "n_rows": int(len(y_true)),
        "fraud_rate": float(y_true.mean()),
        "pred_positive_rate": float(preds.mean()),
        "roc_auc": float(roc_auc_score(y_true, probs)) if has_both else None,
        "pr_auc": float(average_precision_score(y_true, probs)) if has_both else None,
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "fpr": float(fpr),
        "brier_score": float(brier_score_loss(y_true, probs)),
    }


metrics_rows = []
def _log_metric(scope: str, metric_name: str, value, baseline_value=None, status: str = "INFO", note: str = ""):
    delta = None
    if value is not None and baseline_value is not None:
        delta = round(float(value) - float(baseline_value), 5)
    metrics_rows.append({
        "run_id": run_id,
        "run_ts": run_ts,
        "catalog_name": catalog,
        "schema_name": schema,
        "model_name": model_name,
        "model_alias": model_alias,
        "scope": scope,
        "metric_name": metric_name,
        "metric_value": round(float(value), 5) if value is not None else None,
        "baseline_value": round(float(baseline_value), 5) if baseline_value is not None else None,
        "delta_value": delta,
        "drift_status": status,
        "note": note[:250],
    })


# 1. Load baseline holdout performance (from 04/06 dashboard table)
baseline_probs = np.array([])
base_m = None
if spark.catalog.tableExists(BASELINE_PRED_TABLE):
    base_pd = spark.table(BASELINE_PRED_TABLE).toPandas()
    baseline_probs = pd.to_numeric(base_pd["fraud_probability"], errors="coerce").dropna().to_numpy(dtype=float)
    base_y = pd.to_numeric(base_pd["actual"], errors="coerce").fillna(0).astype(int).to_numpy()
    base_m = calc_classification_metrics(base_y, baseline_probs, fraud_thr)
    print(f"✓ Baseline holdout ({len(base_y):,} rows): PR-AUC={base_m['pr_auc']:.4f} | ROC-AUC={base_m['roc_auc']:.4f} | Recall={base_m['recall']:.4f}")
else:
    print(f"ℹ️ Baseline table {BASELINE_PRED_TABLE} not found; will record current metrics only.")

# 2. Batch OOT performance drift
pr_auc_drop = 0.0
recall_drop = 0.0
batch_score_psi = 0.0
if spark.catalog.tableExists(BATCH_PRED_TABLE):
    b_pd = spark.table(BATCH_PRED_TABLE).toPandas()
    if "is_holdout" in b_pd.columns:
        oot_pd = b_pd[b_pd["is_holdout"].astype(str).str.lower().isin(["true", "1"])].copy()
        scope_lbl = "batch_oot"
    else:
        b_pd["_ts"] = pd.to_datetime(b_pd["transaction_timestamp"], errors="coerce")
        b_pd = b_pd.sort_values("_ts").reset_index(drop=True)
        oot_pd = b_pd.iloc[int(len(b_pd) * 0.8):].copy()
        scope_lbl = "batch_oot_last20pct"

    if len(oot_pd) > 0 and "ml_fraud_probability" in oot_pd.columns:
        cur_p = pd.to_numeric(oot_pd["ml_fraud_probability"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if len(baseline_probs) >= 5:
            batch_score_psi = compute_psi_scores(baseline_probs, cur_p)
            ks_res = stats.ks_2samp(baseline_probs, cur_p)
            st_psi = "CRITICAL" if batch_score_psi >= score_psi_crit else "WARNING" if batch_score_psi >= score_psi_warn else "STABLE"
            _log_metric(scope_lbl, "score_psi", batch_score_psi, 0.0, st_psi, f"KS={ks_res.statistic:.4f} p={ks_res.pvalue:.4g}")

        if "is_fraud" in oot_pd.columns and oot_pd["is_fraud"].notna().all():
            cur_y = pd.to_numeric(oot_pd["is_fraud"], errors="coerce").fillna(0).astype(int).to_numpy()
            cur_m = calc_classification_metrics(cur_y, cur_p, fraud_thr)
            for k in ("pr_auc", "roc_auc", "precision", "recall", "f1", "fpr", "brier_score", "fraud_rate", "pred_positive_rate"):
                bv = base_m[k] if base_m else None
                st_k = "STABLE"
                if k == "pr_auc" and cur_m[k] is not None and bv is not None:
                    pr_auc_drop = max(0.0, bv - cur_m[k])
                    st_k = "CRITICAL" if pr_auc_drop >= pr_auc_drop_thr else "WARNING" if pr_auc_drop >= pr_auc_drop_thr / 2 else "STABLE"
                elif k == "recall" and cur_m[k] is not None and bv is not None:
                    recall_drop = max(0.0, bv - cur_m[k])
                    st_k = "CRITICAL" if recall_drop >= recall_drop_thr else "WARNING" if recall_drop >= recall_drop_thr / 2 else "STABLE"
                _log_metric(scope_lbl, k, cur_m[k], bv, st_k, f"n={cur_m['n_rows']}")

        # ML vs Rule disagreement rate
        if {"ml_decision", "rule_decision"}.issubset(oot_pd.columns):
            ml_flag = oot_pd["ml_decision"].isin(["FRAUD", "SUSPICIOUS"])
            rule_flag = oot_pd["rule_decision"].isin(["HOLD_OR_BLOCK", "STEP_UP_OR_REVIEW", "MONITOR"])
            disagree = float((ml_flag != rule_flag).mean())
            _log_metric(scope_lbl, "ml_rule_disagreement_rate", disagree, None, "WARNING" if disagree >= 0.30 else "STABLE", f"n={len(oot_pd)}")

# 3. Real-Time Prediction Score Drift + Human Feedback Performance
rt_score_psi = 0.0
if spark.catalog.tableExists(RT_PRED_TABLE) and spark.table(RT_PRED_TABLE).count() > 0:
    rt_pd = spark.table(RT_PRED_TABLE).toPandas()
    rt_p = pd.to_numeric(rt_pd["ml_fraud_probability"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(rt_p) >= 5 and len(baseline_probs) >= 5:
        rt_score_psi = compute_psi_scores(baseline_probs, rt_p)
        st_rt = "CRITICAL" if rt_score_psi >= score_psi_crit else "WARNING" if rt_score_psi >= score_psi_warn else "STABLE"
        _log_metric("realtime", "score_psi", rt_score_psi, 0.0, st_rt, f"n={len(rt_p)}")
    _log_metric("realtime", "pred_fraud_rate", float((rt_pd["ml_decision"] == "FRAUD").mean()) if "ml_decision" in rt_pd.columns else 0.0, None, "INFO", f"n={len(rt_pd)}")

    # Join delayed analyst feedback labels if table exists
    if spark.catalog.tableExists(CASE_DISP_TABLE):
        disp_pd = spark.table(CASE_DISP_TABLE).toPandas()
        if "feedback_label" in disp_pd.columns:
            disp_lbl = disp_pd[disp_pd["feedback_label"].notna()].drop_duplicates("transaction_id", keep="last")
            joined = rt_pd.merge(disp_lbl[["transaction_id", "feedback_label"]], on="transaction_id", how="inner")
            if len(joined) >= min_rt_labels:
                jy = pd.to_numeric(joined["feedback_label"], errors="coerce").astype(int).to_numpy()
                jp = pd.to_numeric(joined["ml_fraud_probability"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
                rt_m = calc_classification_metrics(jy, jp, fraud_thr)
                for k in ("pr_auc", "roc_auc", "precision", "recall", "f1", "fpr", "brier_score"):
                    bv = base_m[k] if base_m else None
                    st_k = "STABLE"
                    if k == "pr_auc" and rt_m[k] is not None and bv is not None:
                        drop = max(0.0, bv - rt_m[k])
                        pr_auc_drop = max(pr_auc_drop, drop)
                        st_k = "CRITICAL" if drop >= pr_auc_drop_thr else "WARNING" if drop >= pr_auc_drop_thr / 2 else "STABLE"
                    _log_metric("realtime_feedback", k, rt_m[k], bv, st_k, f"n_labeled={rt_m['n_rows']}")
            else:
                _log_metric("realtime_feedback", "labeled_sample_count", float(len(joined)), float(min_rt_labels), "INFO", f"Need >= {min_rt_labels} labeled dispositions")

# Persist drift history
if metrics_rows:
    m_pd = pd.DataFrame(metrics_rows)
    (
        spark.createDataFrame(m_pd)
        .write.format("delta")
        .mode("append")
        .option("mergeSchema", "true")
        .saveAsTable(MODEL_DRIFT_TABLE)
    )
    display(m_pd)

# Combine with upstream data drift task value if running inside a Databricks Workflow
data_drift_retrain = "false"
try:
    data_drift_retrain = str(dbutils.jobs.taskValues.get(taskKey="data_drift_monitoring", key="retrain_recommended", debugValue="false")).lower()
except Exception:
    pass

model_drift_critical = (
    (pr_auc_drop >= pr_auc_drop_thr)
    or (recall_drop >= recall_drop_thr)
    or (max(batch_score_psi, rt_score_psi) >= score_psi_crit)
)
model_drift_status = "CRITICAL" if model_drift_critical else "WARNING" if (pr_auc_drop >= pr_auc_drop_thr / 2 or max(batch_score_psi, rt_score_psi) >= score_psi_warn) else "STABLE"
retrain_recommended = "true" if (model_drift_critical or data_drift_retrain == "true") else "false"

print("=" * 72)
print(f"  MODEL DRIFT SUMMARY ({run_id})")
print("=" * 72)
print(f"  Model Drift Status  : {model_drift_status}")
print(f"  Batch Score PSI     : {batch_score_psi:.4f} | RT Score PSI: {rt_score_psi:.4f}")
print(f"  PR-AUC Drop         : {pr_auc_drop:.4f} | Recall Drop: {recall_drop:.4f}")
print(f"  Data Drift Retrain  : {data_drift_retrain}")
print(f"  RETRAIN RECOMMENDED : {retrain_recommended}")
print("=" * 72)

try:
    dbutils.jobs.taskValues.set(key="model_drift_run_id", value=run_id)
    dbutils.jobs.taskValues.set(key="model_drift_status", value=model_drift_status)
    dbutils.jobs.taskValues.set(key="max_score_psi", value=round(max(batch_score_psi, rt_score_psi), 5))
    dbutils.jobs.taskValues.set(key="pr_auc_drop", value=round(pr_auc_drop, 5))
    dbutils.jobs.taskValues.set(key="retrain_recommended", value=retrain_recommended)
    print("✓ Task values published for Databricks Workflow.")
except Exception as e:
    print(f"ℹ️ Task values skipped (interactive run): {e}")
