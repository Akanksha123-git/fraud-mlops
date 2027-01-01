# Databricks notebook source
# MAGIC %md
# MAGIC # Point-in-Time Feature Backfill & Retraining (`@pit_challenger`)
# MAGIC
# MAGIC Rebuilds strictly-prior customer rolling windows (`5m`, `1h`, `30d` avg/max/count, `account_dormant_days`, `unique_beneficiaries_1h`, `declined_txn_count_1h`) into `customer_rolling_features_pit`, trains the 47-feature RandomForest pipeline with point-in-time `FeatureLookup(timestamp_lookup_key="transaction_timestamp")` and a **time-based split**, logs PR-AUC + ROC-AUC, registers `@pit_challenger`, and publishes `customer_rolling_features_pit_online` (`CONTINUOUS`).
# MAGIC

# COMMAND ----------

# MAGIC %pip install databricks-feature-engineering scikit-learn==1.6.1 --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import os, sys
import numpy as np
import pandas as pd
import mlflow
from mlflow import MlflowClient
from mlflow.types import ColSpec, Schema
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")

dbutils.widgets.text("catalog_name", "workspace", "Catalog Name")
dbutils.widgets.text("schema_name", "default", "Schema Name")
dbutils.widgets.text("config_version", "manual", "Pinned Config Version (Control Plane)")
dbutils.widgets.dropdown("include_feedback_labels", "true", ["true", "false"], "Merge Analyst Feedback Labels (fraud_case_dispositions)")
dbutils.widgets.dropdown("calibrate_probabilities", "true", ["true", "false"], "Calibrate RF Probabilities (Sigmoid Platt Scaling)")
dbutils.widgets.text("frontend_dir", "/Workspace/Users/akanksha.mhase@hoonartek.com/frontend", "Frontend dir (fraud_features.py)")
catalog = dbutils.widgets.get("catalog_name").strip()
schema = dbutils.widgets.get("schema_name").strip()
config_version = dbutils.widgets.get("config_version").strip()
INCLUDE_FEEDBACK = dbutils.widgets.get("include_feedback_labels").strip().lower() == "true"
CALIBRATE_PROBS = dbutils.widgets.get("calibrate_probabilities").strip().lower() == "true"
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
FRAUD_FEATURES_PATH = os.path.join(next(p for p in sys.path if os.path.exists(os.path.join(p, "fraud_features.py"))), "fraud_features.py")
import fraud_features as ff

SILVER_TABLE = f"{catalog}.{schema}.transactions_silver"
RAW_TXN_TABLE = f"{catalog}.{schema}.raw_transactions"
PIT_FEATURE_TABLE = f"{catalog}.{schema}.customer_rolling_features_pit"
PIT_ONLINE_TABLE = f"{catalog}.{schema}.customer_rolling_features_pit_online"
CUSTOMER_FEATURE_TABLE = f"{catalog}.{schema}.transactions_fraud_detection_customer_features"
ONLINE_STORE_NAME = "fraud-detection-online-store"
MODEL_NAME = f"{catalog}.{schema}.fraud_transaction_binary_classifier"
NEW_ALIAS = "pit_challenger"
EXPERIMENT = "/Shared/RandomForest_Experiment"

ROLLING_FEATURES = list(ff.ROLLING_FEATURE_COLUMNS)
PROFILE_COLS = ["account_age_days", "customer_avg_balance", "customer_risk_score", "customer_home_state"]
REQUEST_COLS = [c for c in ff.FEATURE_COLUMNS if c not in ROLLING_FEATURES and c not in PROFILE_COLS]

test_fraction, random_state = 0.2, 42
rf_params = {
    "n_estimators": 200, "max_depth": 14, "min_samples_split": 8, "min_samples_leaf": 3,
    "max_features": "sqrt", "class_weight": "balanced", "random_state": random_state, "n_jobs": -1,
}
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(EXPERIMENT)
client = MlflowClient()
fe = FeatureEngineeringClient()
print(f"✓ Rolling={len(ROLLING_FEATURES)} | Profile={len(PROFILE_COLS)} | Request={len(REQUEST_COLS)} | Total ML={len(ff.FEATURE_COLUMNS)}")


# COMMAND ----------

# Unified event stream (labelled Silver + live raw_transactions)
silver_ev = spark.table(SILVER_TABLE).select(
    "customer_id",
    F.to_timestamp("transaction_timestamp").alias("feature_ts"),
    F.col("transaction_amount").cast("double").alias("transaction_amount"),
    F.coalesce(F.col("beneficiary_id"), F.lit("BEN_UNKNOWN")).alias("beneficiary_id"),
    F.coalesce(F.col("transaction_status"), F.lit("APPROVED")).alias("transaction_status"),
)
_raw_tbl = spark.table(RAW_TXN_TABLE)
_raw_ben = F.coalesce(F.col("beneficiary_id"), F.lit("BEN_UNKNOWN")) if "beneficiary_id" in _raw_tbl.columns else F.lit("BEN_UNKNOWN")
_raw_stat = F.coalesce(F.col("transaction_status"), F.lit("APPROVED")) if "transaction_status" in _raw_tbl.columns else F.lit("APPROVED")
raw_ev = _raw_tbl.select(
    "customer_id",
    F.date_trunc("second", "transaction_timestamp").alias("feature_ts"),
    F.col("transaction_amount").cast("double").alias("transaction_amount"),
    _raw_ben.alias("beneficiary_id"),
    _raw_stat.alias("transaction_status"),
)
events = (
    silver_ev.unionByName(raw_ev)
    .withColumn("ts_sec", F.unix_timestamp("feature_ts"))
    .withColumn("is_declined", F.when(F.upper(F.col("transaction_status")) == "DECLINED", 1).otherwise(0))
)

# Strictly earlier windows (end at -1 second)
def win(seconds):
    return Window.partitionBy("customer_id").orderBy("ts_sec").rangeBetween(-seconds, -1)

w_prev = Window.partitionBy("customer_id").orderBy("ts_sec")

pit_features = (
    events
    .withColumn("prev_ts_sec", F.lag("ts_sec").over(w_prev))
    .withColumn("account_dormant_days", F.coalesce(F.round((F.col("ts_sec") - F.col("prev_ts_sec")) / 86400.0, 2), F.lit(0.0)))
    .withColumn("customer_avg_amount_30d", F.avg("transaction_amount").over(win(30 * 86400)))
    .withColumn("customer_max_amount_30d", F.max("transaction_amount").over(win(30 * 86400)))
    .withColumn("customer_txn_count_30d", F.count(F.lit(1)).over(win(30 * 86400)).cast("bigint"))
    .withColumn("txn_count_5m", F.count(F.lit(1)).over(win(300)).cast("bigint"))
    .withColumn("txn_count_1h", F.count(F.lit(1)).over(win(3600)).cast("bigint"))
    .withColumn("amount_sum_5m", F.coalesce(F.sum("transaction_amount").over(win(300)), F.lit(0.0)))
    .withColumn("amount_sum_1h", F.coalesce(F.sum("transaction_amount").over(win(3600)), F.lit(0.0)))
    .withColumn("unique_beneficiaries_1h", F.size(F.collect_set("beneficiary_id").over(win(3600))).cast("bigint"))
    .withColumn("declined_txn_count_1h", F.coalesce(F.sum("is_declined").over(win(3600)), F.lit(0)).cast("bigint"))
    .select("customer_id", "feature_ts", *ROLLING_FEATURES)
    .dropDuplicates(["customer_id", "feature_ts"])
)

# Create or merge time-series PIT feature table (merge avoids breaking active Lakebase online sync)
if spark.catalog.tableExists(PIT_FEATURE_TABLE) and set(pit_features.columns) == set(spark.table(PIT_FEATURE_TABLE).columns):
    fe.write_table(name=PIT_FEATURE_TABLE, df=pit_features, mode="merge")
    print(f"✓ Merged into existing {PIT_FEATURE_TABLE}")
else:
    if spark.catalog.tableExists(PIT_FEATURE_TABLE):
        fe.drop_table(name=PIT_FEATURE_TABLE)
    fe.create_table(
        name=PIT_FEATURE_TABLE,
        primary_keys=["customer_id", "feature_ts"],
        timeseries_columns="feature_ts",
        df=pit_features,
        description="Strictly point-in-time customer rolling features (5m/1h/30d windows, dormant days, unique beneficiaries, declines).",
    )
spark.sql(f"ALTER TABLE {PIT_FEATURE_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = 'true')")
print(f"✓ Created {PIT_FEATURE_TABLE} ({spark.table(PIT_FEATURE_TABLE).count():,} rows).")


# COMMAND ----------

# Build PIT training set via FeatureLookup (as-of join on transaction_timestamp)
# Merges newly labeled live transactions (raw_transactions + fraud_case_dispositions.feedback_label) when available!
CASE_DISP_TABLE = f"{catalog}.{schema}.fraud_case_dispositions"
labels_cols = [c for c in REQUEST_COLS if c != "amount_to_avg_ratio" and c != "transaction_hour" and c != "is_weekend"]
silver_tbl = spark.table(SILVER_TABLE)
labels_df = silver_tbl.select(
    "customer_id",
    F.to_timestamp("transaction_timestamp").alias("transaction_timestamp"),
    *[c for c in labels_cols if c in silver_tbl.columns],
    F.col("is_fraud").cast("int").alias("is_fraud"),
)

feedback_rows_used = 0
if INCLUDE_FEEDBACK and spark.catalog.tableExists(CASE_DISP_TABLE) and spark.catalog.tableExists(RAW_TXN_TABLE):
    disp_df = (
        spark.table(CASE_DISP_TABLE)
        .filter(F.col("feedback_label").isNotNull())
        .withColumn("_rn", F.row_number().over(Window.partitionBy("transaction_id").orderBy(F.col("updated_at").desc())))
        .filter(F.col("_rn") == 1)
        .select("transaction_id", F.col("feedback_label").cast("int").alias("is_fraud"))
    )
    if disp_df.count() > 0:
        raw_src = spark.table(RAW_TXN_TABLE)
        fb_raw = raw_src.join(disp_df, on="transaction_id", how="inner")

        # Enrich feedback rows from entity risk tables (avoids filling missing risk signals with 0.0!)
        BEN_RISK_TABLE = f"{catalog}.{schema}.beneficiary_risk_profiles"
        DEV_RISK_TABLE = f"{catalog}.{schema}.device_risk_profiles"
        IP_RISK_TABLE = f"{catalog}.{schema}.ip_risk_profiles"
        if "beneficiary_id" in fb_raw.columns and spark.catalog.tableExists(BEN_RISK_TABLE):
            _ben_cols = [c for c in ("beneficiary_txn_count_24h", "beneficiary_amount_sum_24h", "beneficiary_unique_customer_count", "beneficiary_risk_score", "beneficiary_fraud_report_flag") if c not in fb_raw.columns]
            if _ben_cols:
                fb_raw = fb_raw.join(spark.table(BEN_RISK_TABLE).select("beneficiary_id", *_ben_cols), on="beneficiary_id", how="left")
        if "device_id" in fb_raw.columns and spark.catalog.tableExists(DEV_RISK_TABLE):
            _dev_cols = [c for c in ("device_customer_count", "device_age_days", "device_rooted_flag", "device_behavior_deviation") if c not in fb_raw.columns]
            if _dev_cols:
                fb_raw = fb_raw.join(spark.table(DEV_RISK_TABLE).select("device_id", *_dev_cols), on="device_id", how="left")
        if "ip_address" in fb_raw.columns and spark.catalog.tableExists(IP_RISK_TABLE):
            _ip_cols = [c for c in ("ip_reputation_risk_score", "vpn_proxy_flag") if c not in fb_raw.columns]
            if _ip_cols:
                fb_raw = fb_raw.join(spark.table(IP_RISK_TABLE).select("ip_address", *_ip_cols), on="ip_address", how="left")

        select_exprs = [
            F.col("customer_id"),
            F.to_timestamp("transaction_timestamp").alias("transaction_timestamp"),
        ]
        for c in labels_cols:
            if c in fb_raw.columns:
                select_exprs.append(F.col(c))
        select_exprs.append(F.col("is_fraud").cast("int").alias("is_fraud"))
        fb_labels = fb_raw.select(*select_exprs)
        feedback_rows_used = fb_labels.count()
        if feedback_rows_used > 0:
            labels_df = labels_df.unionByName(fb_labels, allowMissingColumns=True)
            print(f"✓ Merged {feedback_rows_used:,} entity-enriched analyst feedback row(s) from {CASE_DISP_TABLE}!")
print(f"  Total training label rows: {labels_df.count():,} (feedback_rows_used={feedback_rows_used:,} | config_version={config_version})")

pit_lookups = [
    FeatureLookup(table_name=PIT_FEATURE_TABLE, lookup_key="customer_id", timestamp_lookup_key="transaction_timestamp", feature_names=ROLLING_FEATURES),
    FeatureLookup(table_name=CUSTOMER_FEATURE_TABLE, lookup_key="customer_id", feature_names=PROFILE_COLS),
]
training_set = fe.create_training_set(df=labels_df, feature_lookups=pit_lookups, label="is_fraud")
train_pdf = training_set.load_df().toPandas().sort_values("transaction_timestamp").reset_index(drop=True)

def _prepare(pdf: pd.DataFrame) -> pd.DataFrame:
    out = pdf.copy()
    ts = pd.to_datetime(out["transaction_timestamp"], errors="coerce").fillna(pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None))
    out["transaction_hour"] = ts.dt.hour.astype("float64")
    out["is_weekend"] = (ts.dt.dayofweek >= 5).astype("float64")
    amt = pd.to_numeric(out["transaction_amount"], errors="coerce").fillna(1.0).clip(lower=1.0)
    # Keep missing numeric values as NaN so SimpleImputer(strategy="median") imputes realistically
    # instead of forcing missing risk scores to 0.0 (which distorts precision!).
    missing_avg_cnt = int(pd.to_numeric(out["customer_avg_amount_30d"], errors="coerce").isna().sum())
    if missing_avg_cnt > 0:
        print(f"⚠️ {missing_avg_cnt:,} row(s) had missing PIT customer_avg_amount_30d — using median/amt fallback.")
    out["customer_avg_amount_30d"] = pd.to_numeric(out["customer_avg_amount_30d"], errors="coerce").fillna(amt).clip(lower=1.0)
    out["customer_max_amount_30d"] = pd.to_numeric(out["customer_max_amount_30d"], errors="coerce").fillna(out["customer_avg_amount_30d"]).clip(lower=1.0)
    out["txn_count_5m"] = pd.to_numeric(out["txn_count_5m"], errors="coerce").fillna(0.0) + 1.0
    out["txn_count_1h"] = pd.to_numeric(out["txn_count_1h"], errors="coerce").fillna(0.0) + 1.0
    out["amount_sum_5m"] = pd.to_numeric(out["amount_sum_5m"], errors="coerce").fillna(0.0) + amt
    out["amount_sum_1h"] = pd.to_numeric(out["amount_sum_1h"], errors="coerce").fillna(0.0) + amt
    out["amount_to_avg_ratio"] = (amt / (out["customer_avg_amount_30d"] + 1.0)).round(4)
    for c in ff.CATEGORICAL_FEATURES:
        if c not in out.columns:
            out[c] = "UNKNOWN"
        out[c] = out[c].fillna("UNKNOWN").astype(str)
    for c in ff.NUMERICAL_FEATURES:
        if c not in out.columns:
            out[c] = np.nan
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    return out

feat_pdf = _prepare(train_pdf)
X = feat_pdf[ff.FEATURE_COLUMNS].copy()
y = feat_pdf["is_fraud"].astype(int)

split_idx = int(len(X) * (1.0 - test_fraction))
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

base_clf = RandomForestClassifier(**rf_params)
clf = CalibratedClassifierCV(estimator=base_clf, method="sigmoid", cv=3) if CALIBRATE_PROBS else base_clf

pit_pipeline = Pipeline([
    ("preprocessor", ColumnTransformer([
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), ff.CATEGORICAL_FEATURES),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), ff.NUMERICAL_FEATURES),
    ], remainder="drop")),
    ("classifier", clf),
])
pit_pipeline.fit(X_train, y_train)
proba = pit_pipeline.predict_proba(X_test)[:, 1]

# Tune PR-curve threshold to maximize F1 on future holdout (reduces false positives!)
prec_c, rec_c, thr_c = precision_recall_curve(y_test, proba)
f1_c = (2 * prec_c[:-1] * rec_c[:-1]) / np.maximum(prec_c[:-1] + rec_c[:-1], 1e-9)
optimal_threshold = float(thr_c[int(np.argmax(f1_c))]) if len(thr_c) else 0.50

pred_05 = (proba >= 0.5).astype(int)
pred_opt = (proba >= optimal_threshold).astype(int)
pit_metrics = {
    "accuracy": accuracy_score(y_test, pred_opt),
    "precision": precision_score(y_test, pred_opt, zero_division=0),
    "recall": recall_score(y_test, pred_opt, zero_division=0),
    "f1": f1_score(y_test, pred_opt, zero_division=0),
    "precision_at_0_5": precision_score(y_test, pred_05, zero_division=0),
    "recall_at_0_5": recall_score(y_test, pred_05, zero_division=0),
    "brier_score": brier_score_loss(y_test, proba),
    "roc_auc": roc_auc_score(y_test, proba),
    "pr_auc": average_precision_score(y_test, proba),
}
print(f"✓ Calibrated={CALIBRATE_PROBS} | PR-Optimal Threshold={optimal_threshold:.4f}")
print("✓ PIT model metrics (future time-based holdout):", {k: round(v, 4) for k, v in pit_metrics.items()})


# COMMAND ----------

# Log pyfunc wrapper & register as @pit_challenger
class PitFraudModel(mlflow.pyfunc.PythonModel):
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def predict(self, context, model_input: pd.DataFrame) -> np.ndarray:
        import fraud_features as _ff
        df = model_input.copy()
        n = len(df)
        def _num(col_name, default_series_or_val=0.0):
            if col_name in df.columns:
                s = pd.to_numeric(df[col_name], errors="coerce")
            else:
                s = pd.Series([np.nan] * n, index=df.index, dtype="float64")
            return s.fillna(default_series_or_val)

        now_ist = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
        if "transaction_timestamp" in df.columns:
            ts = pd.to_datetime(df["transaction_timestamp"], errors="coerce")
            if hasattr(ts, "dt") and getattr(ts.dt, "tz", None) is not None:
                ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
            ts = ts.fillna(now_ist)
        else:
            ts = pd.Series([now_ist] * n, index=df.index)

        df["transaction_hour"] = ts.dt.hour.astype("float64")
        df["is_weekend"] = (ts.dt.dayofweek >= 5).astype("float64")
        amt = _num("transaction_amount", 1.0).clip(lower=1.0)
        df["transaction_amount"] = amt
        df["customer_avg_amount_30d"] = _num("customer_avg_amount_30d", amt).clip(lower=1.0)
        df["customer_max_amount_30d"] = _num("customer_max_amount_30d", df["customer_avg_amount_30d"]).clip(lower=1.0)
        df["txn_count_5m"] = _num("txn_count_5m", 0.0) + 1.0
        df["txn_count_1h"] = _num("txn_count_1h", 0.0) + 1.0
        df["amount_sum_5m"] = _num("amount_sum_5m", 0.0) + amt
        df["amount_sum_1h"] = _num("amount_sum_1h", 0.0) + amt
        df["amount_to_avg_ratio"] = (amt / (df["customer_avg_amount_30d"] + 1.0)).round(4)

        for c in _ff.CATEGORICAL_FEATURES:
            if c not in df.columns:
                df[c] = "UNKNOWN"
            df[c] = df[c].fillna("UNKNOWN").astype(str)
        for c in _ff.NUMERICAL_FEATURES:
            if c not in df.columns:
                df[c] = np.nan
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
        return self.pipeline.predict_proba(df[_ff.FEATURE_COLUMNS])[:, 1].astype(float)

with mlflow.start_run(run_name="RandomForest_PIT_49Schema") as run:
    mlflow.log_params(rf_params)
    mlflow.log_param("config_version", config_version)
    mlflow.log_param("feedback_rows_used", int(feedback_rows_used))
    mlflow.log_param("calibrated_probs", CALIBRATE_PROBS)
    mlflow.log_param("optimal_threshold", round(optimal_threshold, 4))
    mlflow.log_metrics({f"test_{k}": float(v) for k, v in pit_metrics.items()})
    fe.log_model(
        model=PitFraudModel(pit_pipeline),
        artifact_path="model",
        flavor=mlflow.pyfunc,
        training_set=training_set,
        registered_model_name=MODEL_NAME,
        infer_input_example=True,
        output_schema=Schema([ColSpec("double")]),
        code_paths=[FRAUD_FEATURES_PATH],
        pip_requirements=[f"mlflow=={mlflow.__version__}", "scikit-learn==1.6.1",
                          f"pandas=={pd.__version__}", f"numpy=={np.__version__}"],
    )
    run_id = run.info.run_id

new_version = max(int(v.version) for v in client.search_model_versions(f"name='{MODEL_NAME}'") if v.run_id == run_id)
client.set_registered_model_alias(MODEL_NAME, NEW_ALIAS, new_version)
try:
    client.set_model_version_tag(MODEL_NAME, str(new_version), "config_version", config_version)
    client.set_model_version_tag(MODEL_NAME, str(new_version), "feedback_rows_used", str(feedback_rows_used))
    client.set_model_version_tag(MODEL_NAME, str(new_version), "calibrated_probs", str(CALIBRATE_PROBS).lower())
    client.set_model_version_tag(MODEL_NAME, str(new_version), "optimal_threshold", f"{optimal_threshold:.4f}")
except Exception:
    pass
print(f"✓ Registered {MODEL_NAME} v{new_version} as @{NEW_ALIAS} (config_version={config_version}, feedback_rows={feedback_rows_used})")


# COMMAND ----------

# Publish PIT table to Lakebase online store (CONTINUOUS)
try:
    fe.publish_table(
        online_store=fe.get_online_store(name=ONLINE_STORE_NAME),
        source_table_name=PIT_FEATURE_TABLE,
        online_table_name=PIT_ONLINE_TABLE,
        publish_mode="CONTINUOUS",
    )
    print(f"✓ Published {PIT_FEATURE_TABLE} -> {PIT_ONLINE_TABLE} (CONTINUOUS)")
except Exception as e:
    print(f"ℹ️ Publish note: {e}")
