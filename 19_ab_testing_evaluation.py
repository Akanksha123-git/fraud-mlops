# Databricks notebook source
# MAGIC %md
# MAGIC # Shadow A/B Testing & Promotion Gate (Shared Unity Catalog — Zero User Impact)
# MAGIC
# MAGIC Compares **Prod `@champion`** against **Dev `@pit_challenger` (or `@challenger`)** on:
# MAGIC 1. **Batch Out-of-Time Holdout (Head-to-Head)**: scores the exact same unseen holdout window with BOTH models using identical point-in-time features, computes `PR-AUC`, `ROC-AUC`, `Recall`, `Precision`, `F1`, `FPR`, **bootstrap 95% CI on `ΔPR-AUC`**, and **McNemar's test** on paired errors.
# MAGIC 2. **Real-Time Shadow Mode Logs (Zero User Impact)**: reads `{prod_catalog}.{prod_schema}.ab_test_realtime_logs` (where users ALWAYS received `@champion`, and `@challenger` scored silently in shadow) to verify `p95` latency ratio, error rate, prediction agreement, and labeled analyst feedback (`fraud_case_dispositions`).
# MAGIC
# MAGIC Writes:
# MAGIC - `{prod_catalog}.{prod_schema}.ab_test_batch_results`
# MAGIC - `{prod_catalog}.{prod_schema}.ab_test_summary`
# MAGIC - UC Model Version tags on Challenger (`ab_run_id`, `ab_gate_passed`, `ab_delta_pr_auc`)
# MAGIC - Task values (`challenger_wins`, `ab_run_id`, `champion_version`, `challenger_version`, `delta_pr_auc`) for Databricks Workflows branching!
# MAGIC

# COMMAND ----------

# MAGIC %pip install databricks-feature-engineering scikit-learn==1.6.1 scipy --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import os
import sys
import uuid
import numpy as np
import pandas as pd
import mlflow
import mlflow.artifacts
from mlflow import MlflowClient
from scipy import stats
from pyspark.sql import functions as F
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")

dbutils.widgets.text("dev_catalog", "fraud_dev", "Dev Catalog (Challenger)")
dbutils.widgets.text("dev_schema", "default", "Dev Schema (Challenger)")
dbutils.widgets.text("prod_catalog", "fraud_prod", "Prod Catalog (Champion & Eval Data)")
dbutils.widgets.text("prod_schema", "default", "Prod Schema (Champion & Eval Data)")
dbutils.widgets.text("config_table", "fraud_prod.default.mlops_use_case_config", "YAML Config Delta Table")
dbutils.widgets.text("config_version", "ACTIVE", "Pinned Config Version (or ACTIVE)")
dbutils.widgets.dropdown("load_from_yaml", "true", ["true", "false"], "Auto-Load A/B Gates from YAML?")
dbutils.widgets.text("model_base_name", "fraud_transaction_binary_classifier", "UC Model Base Name")
dbutils.widgets.text("champion_alias", "champion", "Prod Champion Alias")
dbutils.widgets.text("challenger_alias", "pit_challenger", "Dev Challenger Alias")
dbutils.widgets.text("test_fraction", "0.20", "Unseen OOT Holdout Fraction")
dbutils.widgets.text("fraud_threshold", "0.50", "Binary Classification Threshold")
dbutils.widgets.text("min_pr_auc_gain", "0.005", "Min PR-AUC Gain over Champion")
dbutils.widgets.text("max_precision_drop", "0.01", "Max Allowed Precision Drop")
dbutils.widgets.text("max_latency_ratio", "1.25", "Max Shadow p95 Latency Ratio")
dbutils.widgets.text("max_error_rate", "0.005", "Max Shadow Error Rate")
dbutils.widgets.text("min_shadow_samples", "20", "Min Shadow Samples (if enforced)")
dbutils.widgets.dropdown("require_shadow_logs", "false", ["false", "true"], "Require Shadow RT Logs to Pass Gate")
dbutils.widgets.dropdown("allow_bootstrap_champion", "true", ["true", "false"], "Allow Promote If No @champion Exists Yet")
dbutils.widgets.text("frontend_dir", "/Workspace/Users/akanksha.mhase@hoonartek.com/frontend", "Frontend dir (fraud_features.py)")

dev_catalog = dbutils.widgets.get("dev_catalog").strip()
dev_schema = dbutils.widgets.get("dev_schema").strip()
prod_catalog = dbutils.widgets.get("prod_catalog").strip()
prod_schema = dbutils.widgets.get("prod_schema").strip()
config_table = dbutils.widgets.get("config_table").strip()
config_version_req = dbutils.widgets.get("config_version").strip()
use_yaml = dbutils.widgets.get("load_from_yaml").strip().lower() == "true"
model_base = dbutils.widgets.get("model_base_name").strip()
champ_alias = dbutils.widgets.get("champion_alias").strip()
chall_alias = dbutils.widgets.get("challenger_alias").strip()
test_fraction = float(dbutils.widgets.get("test_fraction"))
fraud_thr = float(dbutils.widgets.get("fraud_threshold"))
min_pr_auc_gain = float(dbutils.widgets.get("min_pr_auc_gain"))
max_precision_drop = float(dbutils.widgets.get("max_precision_drop"))
max_latency_ratio = float(dbutils.widgets.get("max_latency_ratio"))
max_error_rate = float(dbutils.widgets.get("max_error_rate"))
min_shadow_samples = int(dbutils.widgets.get("min_shadow_samples"))
require_shadow = dbutils.widgets.get("require_shadow_logs").strip().lower() == "true"
allow_bootstrap = dbutils.widgets.get("allow_bootstrap_champion").strip().lower() == "true"
frontend_dir = dbutils.widgets.get("frontend_dir").strip()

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
            min_pr_auc_gain = float(cfg_get(_ycfg, "ab_gates.min_pr_auc_gain", min_pr_auc_gain))
            max_precision_drop = float(cfg_get(_ycfg, "ab_gates.max_precision_drop", max_precision_drop))
            max_latency_ratio = float(cfg_get(_ycfg, "ab_gates.max_latency_ratio", max_latency_ratio))
            max_error_rate = float(cfg_get(_ycfg, "ab_gates.max_error_rate", max_error_rate))
            min_shadow_samples = int(cfg_get(_ycfg, "ab_gates.min_shadow_samples", min_shadow_samples))
            require_shadow = bool(cfg_get(_ycfg, "ab_gates.require_shadow_logs", require_shadow))
            allow_bootstrap = bool(cfg_get(_ycfg, "ab_gates.allow_bootstrap_champion", allow_bootstrap))
            test_fraction = float(cfg_get(_ycfg, "training.test_fraction", test_fraction))
            print(f"✓ Loaded YAML config '{resolved_cfg_ver}' (min_pr_auc_gain={min_pr_auc_gain}, max_prec_drop={max_precision_drop}, max_lat_ratio={max_latency_ratio})")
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

DEV_MODEL = f"{dev_catalog}.{dev_schema}.{model_base}"
PROD_MODEL = f"{prod_catalog}.{prod_schema}.{model_base}"
SILVER_TABLE = f"{prod_catalog}.{prod_schema}.transactions_silver"
PIT_FEATURE_TABLE = f"{prod_catalog}.{prod_schema}.customer_rolling_features_pit"
CUST_FEATURE_TABLE = f"{prod_catalog}.{prod_schema}.transactions_fraud_detection_customer_features"
SHADOW_LOG_TABLE = f"{prod_catalog}.{prod_schema}.ab_test_realtime_logs"
CASE_DISP_TABLE = f"{prod_catalog}.{prod_schema}.fraud_case_dispositions"
AB_BATCH_TABLE = f"{prod_catalog}.{prod_schema}.ab_test_batch_results"
AB_SUMMARY_TABLE = f"{prod_catalog}.{prod_schema}.ab_test_summary"

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
fe = FeatureEngineeringClient()

ab_run_id = f"AB-{uuid.uuid4().hex[:8].upper()}"
eval_ts = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d %H:%M:%S")
print(f"✓ Shadow A/B Evaluation: {ab_run_id}")
print(f"  Champion   : {PROD_MODEL}@{champ_alias}")
print(f"  Challenger : {DEV_MODEL}@{chall_alias}")


# COMMAND ----------

# Resolve Challenger (required) and Champion (optional for first-time bootstrap)
chall_mv = client.get_model_version_by_alias(DEV_MODEL, chall_alias)
chall_version = str(chall_mv.version)

champ_mv = None
champ_version = "NONE"
try:
    champ_mv = client.get_model_version_by_alias(PROD_MODEL, champ_alias)
    champ_version = str(champ_mv.version)
except Exception as e:
    print(f"ℹ️ No existing {PROD_MODEL}@{champ_alias} found ({e}). Bootstrap mode={allow_bootstrap}.")

print(f"  Resolved -> Challenger v{chall_version} | Champion v{champ_version}")


def _load_raw_pyfunc(model_uri: str):
    """Download registered UC FE-packaged model and load raw_model (env-agnostic pyfunc)."""
    local_dir = mlflow.artifacts.download_artifacts(model_uri)
    spec_matches = [
        os.path.join(r, f)
        for r, _, fs in os.walk(local_dir)
        for f in fs
        if f == "feature_spec.yaml"
    ]
    if spec_matches:
        raw_dir = os.path.join(os.path.dirname(spec_matches[0]), "raw_model")
        if os.path.exists(raw_dir):
            return mlflow.pyfunc.load_model(raw_dir)
    return mlflow.pyfunc.load_model(model_uri)


def _calc_metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    preds = (probs >= thr).astype(int)
    has_both = len(np.unique(y_true)) == 2
    tn = int(((y_true == 0) & (preds == 0)).sum())
    fp = int(((y_true == 0) & (preds == 1)).sum())
    return {
        "pr_auc": float(average_precision_score(y_true, probs)) if has_both else 0.0,
        "roc_auc": float(roc_auc_score(y_true, probs)) if has_both else 0.0,
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "fpr": float(fp / max(tn + fp, 1)),
        "brier": float(brier_score_loss(y_true, probs)),
    }


def _bootstrap_pr_auc_diff(y_true: np.ndarray, p_champ: np.ndarray, p_chall: np.ndarray, n_boot: int = 400, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            continue
        diffs.append(average_precision_score(yb, p_chall[idx]) - average_precision_score(yb, p_champ[idx]))
    if not diffs:
        return 0.0, 0.0
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def _mcnemar_pvalue(y_true: np.ndarray, pred_champ: np.ndarray, pred_chall: np.ndarray) -> float:
    champ_ok = pred_champ == y_true
    chall_ok = pred_chall == y_true
    b = int((champ_ok & ~chall_ok).sum())  # champion right, challenger wrong
    c = int((~champ_ok & chall_ok).sum())  # champion wrong, challenger right
    if b + c == 0:
        return 1.0
    chi2 = ((abs(b - c) - 1) ** 2) / (b + c)
    return float(1.0 - stats.chi2.cdf(chi2, df=1))


# COMMAND ----------

# 1. Build unseen Out-of-Time holdout feature matrix from Prod tables
silver_spark = spark.table(SILVER_TABLE)
ROLLING_FEATURES = list(ff.ROLLING_FEATURE_COLUMNS)
PROFILE_COLS = ["account_age_days", "customer_avg_balance", "customer_risk_score", "customer_home_state"]
REQUEST_COLS = [
    c for c in ff.FEATURE_COLUMNS
    if c not in ROLLING_FEATURES and c not in PROFILE_COLS and c not in ("amount_to_avg_ratio", "transaction_hour", "is_weekend")
]

scoring_keys = silver_spark.select(
    "transaction_id",
    "customer_id",
    F.to_timestamp("transaction_timestamp").alias("transaction_timestamp"),
    *[c for c in REQUEST_COLS if c in silver_spark.columns],
    F.col("is_fraud").cast("int").alias("is_fraud"),
)
pit_lookups = [
    FeatureLookup(table_name=PIT_FEATURE_TABLE, lookup_key="customer_id", timestamp_lookup_key="transaction_timestamp", feature_names=ROLLING_FEATURES),
    FeatureLookup(table_name=CUST_FEATURE_TABLE, lookup_key="customer_id", feature_names=PROFILE_COLS),
]
full_pdf = fe.create_training_set(df=scoring_keys, feature_lookups=pit_lookups, label=None).load_df().toPandas()
full_pdf = full_pdf.sort_values("transaction_timestamp").reset_index(drop=True)

split_idx = int(len(full_pdf) * (1.0 - test_fraction))
oot_pdf = full_pdf.iloc[split_idx:].copy().reset_index(drop=True)
X_oot = oot_pdf.drop(columns=["transaction_id", "is_fraud"], errors="ignore")
y_oot = pd.to_numeric(oot_pdf["is_fraud"], errors="coerce").fillna(0).astype(int).to_numpy()
print(f"✓ Unseen OOT holdout: {len(oot_pdf):,} rows | fraud_rate={y_oot.mean():.4f}")

# Score Challenger
chall_model = _load_raw_pyfunc(f"models:/{DEV_MODEL}@{chall_alias}")
p_chall = np.asarray(chall_model.predict(X_oot), dtype=float)
m_chall = _calc_metrics(y_oot, p_chall, fraud_thr)

# Score Champion (or bootstrap)
if champ_mv is not None:
    champ_model = _load_raw_pyfunc(f"models:/{PROD_MODEL}@{champ_alias}")
    p_champ = np.asarray(champ_model.predict(X_oot), dtype=float)
    m_champ = _calc_metrics(y_oot, p_champ, fraud_thr)
    delta_pr_auc = m_chall["pr_auc"] - m_champ["pr_auc"]
    delta_roc_auc = m_chall["roc_auc"] - m_champ["roc_auc"]
    delta_recall = m_chall["recall"] - m_champ["recall"]
    delta_precision = m_chall["precision"] - m_champ["precision"]
    ci_lo, ci_hi = _bootstrap_pr_auc_diff(y_oot, p_champ, p_chall)
    mcnemar_p = _mcnemar_pvalue(y_oot, (p_champ >= fraud_thr).astype(int), (p_chall >= fraud_thr).astype(int))
else:
    p_champ = np.zeros_like(p_chall)
    m_champ = {k: 0.0 for k in m_chall}
    delta_pr_auc = m_chall["pr_auc"]
    delta_roc_auc = m_chall["roc_auc"]
    delta_recall = m_chall["recall"]
    delta_precision = m_chall["precision"]
    ci_lo, ci_hi, mcnemar_p = m_chall["pr_auc"], m_chall["pr_auc"], 0.0

# Persist paired batch comparison rows
batch_cmp = pd.DataFrame({
    "ab_run_id": ab_run_id,
    "eval_ts": eval_ts,
    "transaction_id": oot_pdf["transaction_id"].astype(str),
    "customer_id": oot_pdf["customer_id"].astype(str),
    "transaction_timestamp": oot_pdf["transaction_timestamp"].astype(str),
    "is_fraud": y_oot.astype(int),
    "champion_version": champ_version,
    "challenger_version": chall_version,
    "champion_prob": np.round(p_champ, 5),
    "challenger_prob": np.round(p_chall, 5),
    "prob_diff": np.round(p_chall - p_champ, 5),
})
spark.createDataFrame(batch_cmp).write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(AB_BATCH_TABLE)
print(f"✓ Saved {len(batch_cmp):,} paired OOT predictions to {AB_BATCH_TABLE}")


# COMMAND ----------

# 2. Evaluate Real-Time Shadow Logs (Zero User Impact)
shadow_samples = 0
shadow_error_rate = 0.0
shadow_latency_ratio = 1.0
shadow_agreement = 1.0
shadow_rt_pr_auc_ok = True
shadow_gate_ok = True
shadow_note = "no_shadow_logs"

if spark.catalog.tableExists(SHADOW_LOG_TABLE):
    sh_pd = spark.table(SHADOW_LOG_TABLE).toPandas()
    if len(sh_pd) > 0:
        shadow_samples = len(sh_pd)
        if "shadow_error" in sh_pd.columns:
            shadow_error_rate = float((sh_pd["shadow_error"].fillna("").astype(str).str.len() > 0).mean())
        if {"champion_latency_ms", "challenger_latency_ms"}.issubset(sh_pd.columns):
            c_lat = pd.to_numeric(sh_pd["champion_latency_ms"], errors="coerce").dropna()
            ch_lat = pd.to_numeric(sh_pd["challenger_latency_ms"], errors="coerce").dropna()
            if len(c_lat) >= 5 and len(ch_lat) >= 5 and np.percentile(c_lat, 95) > 0:
                shadow_latency_ratio = float(np.percentile(ch_lat, 95) / np.percentile(c_lat, 95))
        if {"champion_decision", "challenger_decision"}.issubset(sh_pd.columns):
            shadow_agreement = float((sh_pd["champion_decision"] == sh_pd["challenger_decision"]).mean())

        # Optional labeled RT check via fraud_case_dispositions
        if spark.catalog.tableExists(CASE_DISP_TABLE):
            disp = spark.table(CASE_DISP_TABLE).toPandas()
            if "feedback_label" in disp.columns:
                disp_l = disp[disp["feedback_label"].notna()].drop_duplicates("transaction_id", keep="last")
                j = sh_pd.merge(disp_l[["transaction_id", "feedback_label"]], on="transaction_id", how="inner")
                if len(j) >= 20 and len(j["feedback_label"].unique()) == 2:
                    jy = j["feedback_label"].astype(int).to_numpy()
                    jp_c = pd.to_numeric(j["champion_prob"], errors="coerce").fillna(0.0).to_numpy()
                    jp_ch = pd.to_numeric(j["challenger_prob"], errors="coerce").fillna(0.0).to_numpy()
                    shadow_rt_pr_auc_ok = average_precision_score(jy, jp_ch) >= average_precision_score(jy, jp_c)

        shadow_note = f"n={shadow_samples} err={shadow_error_rate:.4f} lat_ratio={shadow_latency_ratio:.2f} agree={shadow_agreement:.3f}"
        if require_shadow:
            shadow_gate_ok = (
                shadow_samples >= min_shadow_samples
                and shadow_error_rate <= max_error_rate
                and shadow_latency_ratio <= max_latency_ratio
                and shadow_rt_pr_auc_ok
            )
        else:
            shadow_gate_ok = (shadow_error_rate <= max_error_rate and shadow_latency_ratio <= max_latency_ratio and shadow_rt_pr_auc_ok)
elif require_shadow:
    shadow_gate_ok = False
    shadow_note = "missing_required_shadow_logs"


# COMMAND ----------

# 3. Apply ALL Promotion Gates
if champ_mv is None and allow_bootstrap:
    gate_pr_auc = m_chall["pr_auc"] > 0.0
    gate_recall = True
    gate_precision = True
    challenger_wins = bool(gate_pr_auc and shadow_gate_ok)
    verdict_reason = "BOOTSTRAP_FIRST_CHAMPION" if challenger_wins else "BOOTSTRAP_FAILED_QUALITY"
else:
    gate_pr_auc = delta_pr_auc >= min_pr_auc_gain
    gate_recall = delta_recall >= 0.0
    gate_precision = delta_precision >= -max_precision_drop
    challenger_wins = bool(gate_pr_auc and gate_recall and gate_precision and shadow_gate_ok)
    reasons = []
    if not gate_pr_auc:
        reasons.append(f"delta_pr_auc={delta_pr_auc:.4f} < {min_pr_auc_gain}")
    if not gate_recall:
        reasons.append(f"delta_recall={delta_recall:.4f} < 0")
    if not gate_precision:
        reasons.append(f"delta_precision={delta_precision:.4f} < -{max_precision_drop}")
    if not shadow_gate_ok:
        reasons.append(f"shadow_gate_failed({shadow_note})")
    verdict_reason = "ALL_GATES_PASSED" if challenger_wins else " | ".join(reasons)

summary_row = pd.DataFrame([{
    "ab_run_id": ab_run_id,
    "eval_ts": eval_ts,
    "dev_model": DEV_MODEL,
    "challenger_alias": chall_alias,
    "challenger_version": chall_version,
    "prod_model": PROD_MODEL,
    "champion_alias": champ_alias,
    "champion_version": champ_version,
    "oot_rows": int(len(oot_pdf)),
    "champ_pr_auc": round(m_champ["pr_auc"], 5),
    "chall_pr_auc": round(m_chall["pr_auc"], 5),
    "delta_pr_auc": round(delta_pr_auc, 5),
    "delta_pr_auc_ci95_lo": round(ci_lo, 5),
    "delta_pr_auc_ci95_hi": round(ci_hi, 5),
    "champ_roc_auc": round(m_champ["roc_auc"], 5),
    "chall_roc_auc": round(m_chall["roc_auc"], 5),
    "champ_recall": round(m_champ["recall"], 5),
    "chall_recall": round(m_chall["recall"], 5),
    "champ_precision": round(m_champ["precision"], 5),
    "chall_precision": round(m_chall["precision"], 5),
    "champ_f1": round(m_champ["f1"], 5),
    "chall_f1": round(m_chall["f1"], 5),
    "mcnemar_p_value": round(mcnemar_p, 6),
    "shadow_samples": int(shadow_samples),
    "shadow_error_rate": round(shadow_error_rate, 5),
    "shadow_latency_ratio": round(shadow_latency_ratio, 4),
    "shadow_agreement_rate": round(shadow_agreement, 4),
    "shadow_note": shadow_note,
    "challenger_wins": bool(challenger_wins),
    "verdict_reason": verdict_reason,
}])
spark.createDataFrame(summary_row).write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(AB_SUMMARY_TABLE)

# Stamp UC Model Version tags (acts as immutable CI/CD gate contract in shared UC)
try:
    client.set_model_version_tag(DEV_MODEL, chall_version, "ab_run_id", ab_run_id)
    client.set_model_version_tag(DEV_MODEL, chall_version, "ab_gate_passed", str(challenger_wins).lower())
    client.set_model_version_tag(DEV_MODEL, chall_version, "ab_delta_pr_auc", f"{delta_pr_auc:.5f}")
    client.set_model_version_tag(DEV_MODEL, chall_version, "ab_verdict", verdict_reason[:200])
except Exception as e:
    print(f"ℹ️ Could not write model version tags: {e}")

print("=" * 72)
print(f"  SHADOW A/B GATE VERDICT ({ab_run_id})")
print("=" * 72)
print(f"  Champion   v{champ_version}: PR-AUC={m_champ['pr_auc']:.4f} | ROC-AUC={m_champ['roc_auc']:.4f} | Recall={m_champ['recall']:.4f} | Prec={m_champ['precision']:.4f}")
print(f"  Challenger v{chall_version}: PR-AUC={m_chall['pr_auc']:.4f} | ROC-AUC={m_chall['roc_auc']:.4f} | Recall={m_chall['recall']:.4f} | Prec={m_chall['precision']:.4f}")
print(f"  ΔPR-AUC = {delta_pr_auc:+.4f} (95% CI [{ci_lo:+.4f}, {ci_hi:+.4f}]) | McNemar p={mcnemar_p:.4g}")
print(f"  Shadow RT: {shadow_note}")
print(f"  CHALLENGER WINS? => {challenger_wins} ({verdict_reason})")
print("=" * 72)
display(summary_row)

# Publish task values for Databricks Workflows ConditionTask
try:
    dbutils.jobs.taskValues.set(key="ab_run_id", value=ab_run_id)
    dbutils.jobs.taskValues.set(key="challenger_wins", value="true" if challenger_wins else "false")
    dbutils.jobs.taskValues.set(key="champion_version", value=champ_version)
    dbutils.jobs.taskValues.set(key="challenger_version", value=chall_version)
    dbutils.jobs.taskValues.set(key="delta_pr_auc", value=round(delta_pr_auc, 5))
    dbutils.jobs.taskValues.set(key="verdict_reason", value=verdict_reason)
    print("✓ Task values published for Databricks Workflow.")
except Exception as e:
    print(f"ℹ️ Task values skipped (interactive run): {e}")
