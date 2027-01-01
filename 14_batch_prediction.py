# Databricks notebook source
# MAGIC %md
# MAGIC # Batch Fraud Prediction — ML + FR001–FR015 Rule Engine (100% of Silver)
# MAGIC
# MAGIC Scores every transaction in `workspace.default.transactions_silver` using **both**:
# MAGIC 1. Registered `@pit_challenger` RandomForest model (47 ML features, point-in-time safe).
# MAGIC 2. Weighted **FR001–FR015 combined rule engine** (`fraud_rule_config`).
# MAGIC
# MAGIC Writes combined explainable outputs (`ml_fraud_probability`, `rule_risk_score`, `triggered_rule_ids`, `ml_decision`, `rule_decision`, `final_decision`) to `workspace.default.fraud_batch_predictions` and evaluates performance against evaluation-only `is_fraud` and `fraud_scenario_label`.
# MAGIC

# COMMAND ----------

# MAGIC %pip install databricks-feature-engineering scikit-learn==1.6.1 --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import os, sys
import numpy as np
import pandas as pd
import mlflow, mlflow.artifacts
from mlflow import MlflowClient
from pyspark.sql import functions as F
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")
dbutils.widgets.text("catalog_name", "workspace", "Catalog Name")
dbutils.widgets.text("schema_name", "default", "Schema Name")
dbutils.widgets.text("model_catalog", "workspace", "Model Registry Catalog")
dbutils.widgets.text("model_schema", "default", "Model Registry Schema")
dbutils.widgets.text("model_alias", "champion", "Model Alias (champion / pit_challenger)")
dbutils.widgets.text("holdout_fraction", "0.20", "OOT Holdout Fraction Flagged is_holdout=True")
dbutils.widgets.text("frontend_dir", "/Workspace/Users/akanksha.mhase@hoonartek.com/frontend", "Frontend dir (fraud_features.py)")
catalog = dbutils.widgets.get("catalog_name").strip()
schema = dbutils.widgets.get("schema_name").strip()
model_catalog = dbutils.widgets.get("model_catalog").strip()
model_schema = dbutils.widgets.get("model_schema").strip()
MODEL_ALIAS = dbutils.widgets.get("model_alias").strip()
holdout_fraction = float(dbutils.widgets.get("holdout_fraction"))
frontend_dir = dbutils.widgets.get("frontend_dir").strip()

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
RULE_CONFIG_TABLE = f"{catalog}.{schema}.fraud_rule_config"
MODEL_NAME = f"{model_catalog}.{model_schema}.fraud_transaction_binary_classifier"
PREDICTIONS_TABLE = f"{catalog}.{schema}.fraud_batch_predictions"

PIT_FEATURE_TABLE = f"{catalog}.{schema}.customer_rolling_features_pit"
CUSTOMER_FEATURE_TABLE = f"{catalog}.{schema}.transactions_fraud_detection_customer_features"
fe = FeatureEngineeringClient()
mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
try:
    model_version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version
except Exception:
    if MODEL_ALIAS == "champion":
        print(f"ℹ️ @{MODEL_ALIAS} not set yet; falling back to @pit_challenger.")
        MODEL_ALIAS = "pit_challenger"
        model_version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version
    else:
        raise
MODEL_URI = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
print(f"✓ Scoring with {MODEL_NAME}@{MODEL_ALIAS} (v{model_version}) + FR001-FR015 rule engine")


# COMMAND ----------

silver_pd = spark.table(SILVER_TABLE).toPandas()
rule_cfg = spark.table(RULE_CONFIG_TABLE).toPandas().to_dict(orient="records") if spark.catalog.tableExists(RULE_CONFIG_TABLE) else ff.DEFAULT_RULE_CONFIG

# Build the exact same point-in-time FeatureLookup frame used in notebook 06 (zero double-counting!)
ROLLING_FEATURES = list(ff.ROLLING_FEATURE_COLUMNS)
PROFILE_COLS = ["account_age_days", "customer_avg_balance", "customer_risk_score", "customer_home_state"]
REQUEST_COLS = [c for c in ff.FEATURE_COLUMNS if c not in ROLLING_FEATURES and c not in PROFILE_COLS and c not in ("amount_to_avg_ratio", "transaction_hour", "is_weekend")]

silver_spark = spark.table(SILVER_TABLE)
scoring_keys = silver_spark.select(
    "transaction_id",
    "customer_id",
    F.to_timestamp("transaction_timestamp").alias("transaction_timestamp"),
    *[c for c in REQUEST_COLS if c in silver_spark.columns],
)
pit_lookups = [
    FeatureLookup(table_name=PIT_FEATURE_TABLE, lookup_key="customer_id", timestamp_lookup_key="transaction_timestamp", feature_names=ROLLING_FEATURES),
    FeatureLookup(table_name=CUSTOMER_FEATURE_TABLE, lookup_key="customer_id", feature_names=PROFILE_COLS),
]
features_pdf = fe.create_training_set(df=scoring_keys, feature_lookups=pit_lookups, label=None).load_df().toPandas()

# Load registered model raw pyfunc (gracefully supports non-FE models too) and align order to silver_pd
local_dir = mlflow.artifacts.download_artifacts(MODEL_URI)
spec_matches = [os.path.join(r, f) for r, _, fs in os.walk(local_dir) for f in fs if f == "feature_spec.yaml"]
if spec_matches and os.path.exists(os.path.join(os.path.dirname(spec_matches[0]), "raw_model")):
    model = mlflow.pyfunc.load_model(os.path.join(os.path.dirname(spec_matches[0]), "raw_model"))
else:
    model = mlflow.pyfunc.load_model(MODEL_URI)

features_pdf["ml_fraud_probability"] = np.asarray(model.predict(features_pdf.drop(columns=["transaction_id"], errors="ignore")), dtype=float)
prob_map = dict(zip(features_pdf["transaction_id"].astype(str), features_pdf["ml_fraud_probability"].astype(float)))

# Evaluate FR001-FR015 rule engine on full standardized Silver rows
combined_rows = []
for row in silver_pd.to_dict(orient="records"):
    tid = str(row["transaction_id"])
    prob = float(prob_map.get(tid, 0.0))
    ml_v = ff.classify_probability(prob)
    reval = ff.evaluate_fraud_rules(row, rule_config=rule_cfg)
    comb = ff.combine_ml_and_rule_decision(prob, ml_v, reval)
    combined_rows.append({
        "transaction_id": tid,
        "customer_id": str(row["customer_id"]),
        "transaction_timestamp": str(row["transaction_timestamp"]),
        "transaction_amount": float(row["transaction_amount"]),
        "ml_fraud_probability": round(prob, 4),
        "rule_risk_score": int(reval["rule_risk_score"]),
        "rule_risk_band": reval["rule_risk_band"],
        "triggered_rule_ids": reval["triggered_rule_summary"],
        "ml_decision": comb["ml_decision"],
        "rule_decision": comb["rule_decision"],
        "final_decision": comb["final_decision"],
        "final_verdict": comb["final_verdict"],
        "is_fraud": int(row["is_fraud"]) if "is_fraud" in row else None,
        "fraud_scenario_label": str(row.get("fraud_scenario_label", "UNKNOWN")),
        "model_alias": MODEL_ALIAS,
        "model_version": str(model_version),
    })

out_pd = pd.DataFrame(combined_rows)
out_pd["_ts"] = pd.to_datetime(out_pd["transaction_timestamp"], errors="coerce")
out_pd = out_pd.sort_values("_ts").reset_index(drop=True)
split_idx = int(len(out_pd) * (1.0 - holdout_fraction))
out_pd["is_holdout"] = False
out_pd.loc[split_idx:, "is_holdout"] = True
out_pd = out_pd.drop(columns=["_ts"])
spark.createDataFrame(out_pd).write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(PREDICTIONS_TABLE)
print(f"✓ Wrote {len(out_pd):,} combined ML + rule predictions to {PREDICTIONS_TABLE}.")
display(out_pd.sort_values(["rule_risk_score", "ml_fraud_probability"], ascending=False).head(15))


# COMMAND ----------

# Evaluation (uses is_fraud & fraud_scenario_label ONLY after scoring!)
if "is_fraud" in out_pd.columns and out_pd["is_fraud"].notna().all():
    y_true = out_pd["is_fraud"].astype(int)
    p = out_pd["ml_fraud_probability"].astype(float)
    ml_pred = (p >= 0.5).astype(int)
    comb_pred = out_pd["final_verdict"].isin(["FRAUD", "SUSPICIOUS"]).astype(int)

    print("ML-only metrics (note: 100% of Silver includes training window; use NB06 holdout for unbiased eval):")
    print(f"  ROC-AUC={roc_auc_score(y_true, p):.4f} | PR-AUC={average_precision_score(y_true, p):.4f} | F1={f1_score(y_true, ml_pred, zero_division=0):.4f} | Recall={recall_score(y_true, ml_pred, zero_division=0):.4f} | Precision={precision_score(y_true, ml_pred, zero_division=0):.4f}")
    print("\nCombined (ML + FR001-FR015 flag >= SUSPICIOUS):")
    print(f"  Recall={recall_score(y_true, comb_pred, zero_division=0):.4f} | Precision={precision_score(y_true, comb_pred, zero_division=0):.4f} | F1={f1_score(y_true, comb_pred, zero_division=0):.4f}")

    print("\nDetection rate by fraud_scenario_label:")
    scen_summary = out_pd.groupby("fraud_scenario_label").agg(
        txns=("transaction_id", "count"),
        avg_ml_prob=("ml_fraud_probability", "mean"),
        avg_rule_score=("rule_risk_score", "mean"),
        flagged_pct=("final_verdict", lambda s: (s.isin(["FRAUD", "SUSPICIOUS"]).mean() * 100.0)),
    ).round(2)
    display(scen_summary)
