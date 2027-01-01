# Databricks notebook source
# MAGIC %md
# MAGIC # Data Drift Monitoring (47 ML Features — Reference vs Current Window)
# MAGIC
# MAGIC Detects feature distribution shift between the **reference baseline** (training window) and the
# MAGIC **current scoring window** (recent Silver + live `raw_transactions`):
# MAGIC - **Numerical features (40)**: PSI (Population Stability Index), Kolmogorov-Smirnov (KS) stat & p-value, mean/std shift, null-rate delta.
# MAGIC - **Categorical features (7)**: Jensen-Shannon divergence, Chi-square stat, unseen-category rate.
# MAGIC
# MAGIC Writes run history to `{catalog}.{schema}.data_drift_metrics` and publishes task values
# MAGIC (`data_drift_status`, `critical_drift_features`, `retrain_recommended`) for Databricks Workflows branching.
# MAGIC

# COMMAND ----------

# MAGIC %pip install scipy --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import os
import sys
import uuid
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
from pyspark.sql import functions as F

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")

dbutils.widgets.text("catalog_name", "fraud_prod", "Catalog Name")
dbutils.widgets.text("schema_name", "default", "Schema Name")
dbutils.widgets.text("config_table", "fraud_prod.default.mlops_use_case_config", "YAML Config Delta Table")
dbutils.widgets.text("config_version", "ACTIVE", "Pinned Config Version (or ACTIVE)")
dbutils.widgets.dropdown("load_from_yaml", "true", ["true", "false"], "Auto-Load Thresholds from YAML?")
dbutils.widgets.text("frontend_dir", "/Workspace/Users/akanksha.mhase@hoonartek.com/frontend", "Frontend dir (fraud_features.py)")
dbutils.widgets.text("baseline_fraction", "0.8", "Baseline Window Fraction (oldest N%)")
dbutils.widgets.text("psi_warn_threshold", "0.10", "PSI Warning Threshold")
dbutils.widgets.text("psi_crit_threshold", "0.20", "PSI Critical Threshold")
dbutils.widgets.text("js_warn_threshold", "0.10", "JS Divergence Warning Threshold")
dbutils.widgets.text("js_crit_threshold", "0.20", "JS Divergence Critical Threshold")
dbutils.widgets.text("min_critical_features_for_retrain", "3", "Min Critical Features to Trigger Retrain")
dbutils.widgets.dropdown("include_raw_transactions", "true", ["true", "false"], "Union Live raw_transactions into Current Window")

catalog = dbutils.widgets.get("catalog_name").strip()
schema = dbutils.widgets.get("schema_name").strip()
config_table = dbutils.widgets.get("config_table").strip()
config_version_req = dbutils.widgets.get("config_version").strip()
use_yaml = dbutils.widgets.get("load_from_yaml").strip().lower() == "true"
frontend_dir = dbutils.widgets.get("frontend_dir").strip()
baseline_fraction = float(dbutils.widgets.get("baseline_fraction"))
psi_warn = float(dbutils.widgets.get("psi_warn_threshold"))
psi_crit = float(dbutils.widgets.get("psi_crit_threshold"))
js_warn = float(dbutils.widgets.get("js_warn_threshold"))
js_crit = float(dbutils.widgets.get("js_crit_threshold"))
min_crit_retrain = int(dbutils.widgets.get("min_critical_features_for_retrain"))
include_raw = dbutils.widgets.get("include_raw_transactions").strip().lower() == "true"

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
            baseline_fraction = float(cfg_get(_ycfg, "drift_thresholds.baseline_fraction", baseline_fraction))
            psi_warn = float(cfg_get(_ycfg, "drift_thresholds.psi_warn", psi_warn))
            psi_crit = float(cfg_get(_ycfg, "drift_thresholds.psi_crit", psi_crit))
            js_warn = float(cfg_get(_ycfg, "drift_thresholds.js_warn", js_warn))
            js_crit = float(cfg_get(_ycfg, "drift_thresholds.js_crit", js_crit))
            min_crit_retrain = int(cfg_get(_ycfg, "drift_thresholds.min_critical_features_for_retrain", min_crit_retrain))
            print(f"✓ Loaded YAML config '{resolved_cfg_ver}' (psi_warn={psi_warn}, psi_crit={psi_crit}, min_crit={min_crit_retrain})")
    except Exception as _ye:
        print(f"ℹ️ YAML config loader skipped (using widgets): {_ye}")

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

SILVER_TABLE = f"{catalog}.{schema}.transactions_silver"
RAW_TXN_TABLE = f"{catalog}.{schema}.raw_transactions"
DRIFT_TABLE = f"{catalog}.{schema}.data_drift_metrics"

run_id = f"DDRIFT-{uuid.uuid4().hex[:8].upper()}"
run_ts = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d %H:%M:%S")
print(f"✓ Data Drift Run: {run_id} | Source: {SILVER_TABLE} | Output: {DRIFT_TABLE}")


# COMMAND ----------

# Load baseline (oldest 80%) and current window (newest 20% + live raw_transactions if present)
silver_pd = spark.table(SILVER_TABLE).toPandas()
silver_pd["_ts"] = pd.to_datetime(silver_pd["transaction_timestamp"], errors="coerce")
silver_pd = silver_pd.sort_values("_ts").reset_index(drop=True)

split_idx = int(len(silver_pd) * baseline_fraction)
baseline_df = silver_pd.iloc[:split_idx].copy()
current_df = silver_pd.iloc[split_idx:].copy()
current_source = "silver_oot"

if include_raw and spark.catalog.tableExists(RAW_TXN_TABLE):
    raw_cnt = spark.table(RAW_TXN_TABLE).count()
    if raw_cnt > 0:
        raw_pd = spark.table(RAW_TXN_TABLE).toPandas()
        raw_std = ff.standardize_transaction_df(raw_pd)
        raw_std["_ts"] = pd.to_datetime(raw_std["transaction_timestamp"], errors="coerce")
        common_cols = [c for c in current_df.columns if c in raw_std.columns]
        current_df = pd.concat([current_df[common_cols], raw_std[common_cols]], ignore_index=True)
        current_source = f"silver_oot+raw_transactions({raw_cnt})"

print(f"  Baseline rows: {len(baseline_df):,} ({baseline_df['_ts'].min()} -> {baseline_df['_ts'].max()})")
print(f"  Current rows : {len(current_df):,} (source={current_source})")


# COMMAND ----------

def compute_psi_numeric(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using reference quantile bin edges."""
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < 5 or len(cur) < 5:
        return 0.0
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(ref, quantiles))
    if len(edges) < 3:
        # Low-cardinality numeric / binary flag fallback
        vals = np.unique(np.concatenate([ref, cur]))
        ref_cnt = np.array([(ref == v).sum() for v in vals], dtype=float)
        cur_cnt = np.array([(cur == v).sum() for v in vals], dtype=float)
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
        ref_cnt, _ = np.histogram(ref, bins=edges)
        cur_cnt, _ = np.histogram(cur, bins=edges)
        ref_cnt = ref_cnt.astype(float)
        cur_cnt = cur_cnt.astype(float)
    eps = 1e-6
    ref_pct = np.clip(ref_cnt / max(ref_cnt.sum(), 1.0), eps, 1.0)
    cur_pct = np.clip(cur_cnt / max(cur_cnt.sum(), 1.0), eps, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_categorical_drift(ref_s: pd.Series, cur_s: pd.Series) -> dict:
    """Jensen-Shannon divergence, Chi-square stat/p-value, and unseen-category rate."""
    ref_clean = ref_s.fillna("MISSING").astype(str)
    cur_clean = cur_s.fillna("MISSING").astype(str)
    ref_cats = set(ref_clean.unique())
    unseen_rate = float((~cur_clean.isin(ref_cats)).mean())

    all_cats = sorted(ref_cats | set(cur_clean.unique()))
    ref_vc = ref_clean.value_counts()
    cur_vc = cur_clean.value_counts()
    ref_cnt = np.array([ref_vc.get(c, 0) for c in all_cats], dtype=float)
    cur_cnt = np.array([cur_vc.get(c, 0) for c in all_cats], dtype=float)

    ref_p = ref_cnt / max(ref_cnt.sum(), 1.0)
    cur_p = cur_cnt / max(cur_cnt.sum(), 1.0)
    js_div = float(jensenshannon(ref_p, cur_p, base=2.0) ** 2)  # bounded [0, 1]

    try:
        # Add tiny smoothing to avoid zero expected cells
        contingency = np.vstack([ref_cnt + 1e-3, cur_cnt + 1e-3])
        chi2, p_val, _, _ = stats.chi2_contingency(contingency)
    except Exception:
        chi2, p_val = 0.0, 1.0

    return {"js_div": js_div, "stat": float(chi2), "p_value": float(p_val), "unseen_rate": unseen_rate}


drift_rows = []

for col in ff.NUMERICAL_FEATURES:
    if col not in baseline_df.columns or col not in current_df.columns:
        continue
    ref_num = pd.to_numeric(baseline_df[col], errors="coerce")
    cur_num = pd.to_numeric(current_df[col], errors="coerce")
    null_ref = float(ref_num.isna().mean())
    null_cur = float(cur_num.isna().mean())
    ref_vals = ref_num.dropna().to_numpy(dtype=float)
    cur_vals = cur_num.dropna().to_numpy(dtype=float)

    psi = compute_psi_numeric(ref_vals, cur_vals)
    ks_stat, ks_p = (0.0, 1.0)
    if len(ref_vals) >= 5 and len(cur_vals) >= 5:
        ks_res = stats.ks_2samp(ref_vals, cur_vals)
        ks_stat, ks_p = float(ks_res.statistic), float(ks_res.pvalue)

    status = "CRITICAL" if psi >= psi_crit else "WARNING" if psi >= psi_warn else "STABLE"
    drift_rows.append({
        "run_id": run_id,
        "run_ts": run_ts,
        "catalog_name": catalog,
        "schema_name": schema,
        "current_source": current_source,
        "feature_name": col,
        "feature_type": "numerical",
        "primary_metric_name": "PSI",
        "primary_metric_value": round(psi, 5),
        "secondary_stat_name": "KS",
        "secondary_stat_value": round(ks_stat, 5),
        "p_value": round(ks_p, 6),
        "baseline_mean": round(float(np.mean(ref_vals)), 4) if len(ref_vals) else None,
        "current_mean": round(float(np.mean(cur_vals)), 4) if len(cur_vals) else None,
        "baseline_std": round(float(np.std(ref_vals)), 4) if len(ref_vals) else None,
        "current_std": round(float(np.std(cur_vals)), 4) if len(cur_vals) else None,
        "null_rate_delta": round(null_cur - null_ref, 5),
        "unseen_category_rate": 0.0,
        "baseline_rows": int(len(baseline_df)),
        "current_rows": int(len(current_df)),
        "drift_status": status,
    })

for col in ff.CATEGORICAL_FEATURES:
    if col not in baseline_df.columns or col not in current_df.columns:
        continue
    null_ref = float(baseline_df[col].isna().mean())
    null_cur = float(current_df[col].isna().mean())
    cd = compute_categorical_drift(baseline_df[col], current_df[col])
    status = "CRITICAL" if (cd["js_div"] >= js_crit or cd["unseen_rate"] >= 0.05) else "WARNING" if (cd["js_div"] >= js_warn or cd["unseen_rate"] >= 0.01) else "STABLE"
    drift_rows.append({
        "run_id": run_id,
        "run_ts": run_ts,
        "catalog_name": catalog,
        "schema_name": schema,
        "current_source": current_source,
        "feature_name": col,
        "feature_type": "categorical",
        "primary_metric_name": "JS_DIVERGENCE",
        "primary_metric_value": round(cd["js_div"], 5),
        "secondary_stat_name": "CHI2",
        "secondary_stat_value": round(cd["stat"], 4),
        "p_value": round(cd["p_value"], 6),
        "baseline_mean": None,
        "current_mean": None,
        "baseline_std": None,
        "current_std": None,
        "null_rate_delta": round(null_cur - null_ref, 5),
        "unseen_category_rate": round(cd["unseen_rate"], 5),
        "baseline_rows": int(len(baseline_df)),
        "current_rows": int(len(current_df)),
        "drift_status": status,
    })

drift_pd = pd.DataFrame(drift_rows).sort_values(["primary_metric_value"], ascending=False).reset_index(drop=True)
(
    spark.createDataFrame(drift_pd)
    .write.format("delta")
    .mode("append")
    .option("mergeSchema", "true")
    .saveAsTable(DRIFT_TABLE)
)

crit_features = drift_pd.loc[drift_pd["drift_status"] == "CRITICAL", "feature_name"].tolist()
warn_features = drift_pd.loc[drift_pd["drift_status"] == "WARNING", "feature_name"].tolist()
overall_status = "CRITICAL" if len(crit_features) >= min_crit_retrain else "WARNING" if (crit_features or warn_features) else "STABLE"
retrain_flag = "true" if len(crit_features) >= min_crit_retrain else "false"

print("=" * 72)
print(f"  DATA DRIFT SUMMARY ({run_id})")
print("=" * 72)
print(f"  Overall Status     : {overall_status}")
print(f"  Features Checked   : {len(drift_pd)}")
print(f"  Critical ({len(crit_features):2d})      : {crit_features[:10]}")
print(f"  Warning  ({len(warn_features):2d})      : {warn_features[:10]}")
print(f"  Retrain Triggered? : {retrain_flag} (threshold >= {min_crit_retrain} critical features)")
print("=" * 72)
display(drift_pd.head(15))


# COMMAND ----------

# Export task values for Databricks Workflows ConditionTask / downstream monitoring
try:
    dbutils.jobs.taskValues.set(key="data_drift_run_id", value=run_id)
    dbutils.jobs.taskValues.set(key="data_drift_status", value=overall_status)
    dbutils.jobs.taskValues.set(key="critical_drift_count", value=len(crit_features))
    dbutils.jobs.taskValues.set(key="critical_drift_features", value=",".join(crit_features[:20]))
    dbutils.jobs.taskValues.set(key="retrain_recommended", value=retrain_flag)
    print("✓ Task values published for Databricks Workflow.")
except Exception as e:
    print(f"ℹ️ Task values skipped (interactive run): {e}")
