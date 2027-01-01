# Databricks notebook source
# MAGIC %md
# MAGIC # Model Training - Random Forest Fraud Classifier (47 ML Features, Time-Based Split)
# MAGIC
# MAGIC ## Purpose
# MAGIC Trains an end-to-end `sklearn.pipeline.Pipeline` (`ColumnTransformer` + `RandomForestClassifier`) using Unity Catalog `FeatureLookup` on the **49-feature schema** (47 model-ready features; raw entity keys `device_id`, `ip_address` and all leakage/target columns excluded).
# MAGIC
# MAGIC ## Key Improvements
# MAGIC - **Time-based train/test split** (oldest 80% train, newest 20% test) to prevent future leakage on time-ordered banking data.
# MAGIC - **Imbalance-aware evaluation**: reports **PR-AUC (`average_precision_score`)**, ROC-AUC, Precision, Recall, F1, and Accuracy (dataset fraud rate ~5.78%).
# MAGIC - **Float-cast numerical inputs** to avoid MLflow integer-null signature warnings.
# MAGIC - Logs aligned SHAP importances and registers `workspace.default.fraud_transaction_binary_classifier`.
# MAGIC

# COMMAND ----------

# MAGIC %pip install databricks-feature-engineering scikit-learn==1.6.1 matplotlib seaborn shap --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")

import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

dbutils.widgets.text("catalog_name", "workspace", "Catalog Name")
dbutils.widgets.text("schema_name", "default", "Schema Name")
dbutils.widgets.text("frontend_dir", "/Workspace/Users/akanksha.mhase@hoonartek.com/frontend", "Frontend dir (fraud_features.py)")
catalog_name = dbutils.widgets.get("catalog_name").strip()
schema_name = dbutils.widgets.get("schema_name").strip()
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

feature_table_name = f"{catalog_name}.{schema_name}.transactions_fraud_detection_offline_features"
model_name = f"{catalog_name}.{schema_name}.fraud_transaction_binary_classifier"
experiment_name = "/Shared/RandomForest_Experiment"
target_column = "is_fraud"
primary_keys = ["transaction_id"]

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(experiment_name)
fe = FeatureEngineeringClient()

test_fraction = 0.2
random_state = 42
top_n_features = 20

rf_params = {
    "n_estimators": 200,
    "max_depth": 14,
    "min_samples_split": 8,
    "min_samples_leaf": 3,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "random_state": random_state,
    "n_jobs": -1,
}
print(f"✓ Feature table: {feature_table_name} | Model: {model_name} | ML features: {len(ff.FEATURE_COLUMNS)}")


# COMMAND ----------

# Load training dataset strictly via FeatureLookup (exclude targets, PII, IDs, leakage)
ft_spark = spark.table(feature_table_name)
labels_spark = ft_spark.select("transaction_id", "transaction_timestamp", target_column)

feature_columns = [c for c in ff.FEATURE_COLUMNS if c in ft_spark.columns]
categorical_cols = [c for c in ff.CATEGORICAL_FEATURES if c in feature_columns]
numerical_cols = [c for c in ff.NUMERICAL_FEATURES if c in feature_columns]
assert not set(feature_columns).intersection(set(ff.LEAKAGE_COLUMNS + ff.ENTITY_ID_FEATURES)), "Leakage or raw ID found in ML features!"

training_set = fe.create_training_set(
    df=labels_spark,
    feature_lookups=[FeatureLookup(table_name=feature_table_name, lookup_key=primary_keys, feature_names=feature_columns)],
    label=target_column,
    exclude_columns=["transaction_id"],
)
dataset_df = training_set.load_df().toPandas()
dataset_df["_ts"] = pd.to_datetime(dataset_df["transaction_timestamp"], errors="coerce")
dataset_df = dataset_df.sort_values("_ts").reset_index(drop=True)

X = dataset_df[feature_columns].copy()
for c in categorical_cols:
    X[c] = X[c].fillna("missing").astype(str)
for c in numerical_cols:
    X[c] = pd.to_numeric(X[c], errors="coerce").astype("float64")
y = pd.to_numeric(dataset_df[target_column], errors="coerce").fillna(0).astype(int)

# Time-based split (no future leakage!)
split_idx = int(len(X) * (1.0 - test_fraction))
X_train, X_test = X.iloc[:split_idx].copy(), X.iloc[split_idx:].copy()
y_train, y_test = y.iloc[:split_idx].copy(), y.iloc[split_idx:].copy()

print(f"✓ Time-based split: Train={len(X_train):,} ({dataset_df['_ts'].iloc[0]} -> {dataset_df['_ts'].iloc[split_idx-1]}) | fraud={y_train.mean():.4f}")
print(f"                    Test ={len(X_test):,} ({dataset_df['_ts'].iloc[split_idx]} -> {dataset_df['_ts'].iloc[-1]}) | fraud={y_test.mean():.4f}")
print(f"  Features ({len(feature_columns)}): {len(categorical_cols)} categorical + {len(numerical_cols)} numerical")


# COMMAND ----------

# Build & train end-to-end Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), categorical_cols),
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numerical_cols),
    ],
    remainder="drop",
)

model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(**rf_params)),
])
model_pipeline.fit(X_train, y_train)
print("✓ End-to-end RandomForest Pipeline trained.")


# COMMAND ----------

# Evaluate on holdout future test window
y_pred = model_pipeline.predict(X_test)
y_pred_proba = model_pipeline.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_pred_proba)
pr_auc = average_precision_score(y_test, y_pred_proba)

print(f"  Accuracy:  {accuracy:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1 Score:  {f1:.4f}")
print(f"  ROC-AUC:   {roc_auc:.4f}")
print(f"  PR-AUC:    {pr_auc:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# COMMAND ----------

# Aligned SHAP feature importances
transformed_names = categorical_cols + numerical_cols
X_test_t = pd.DataFrame(model_pipeline.named_steps["preprocessor"].transform(X_test), columns=transformed_names, index=X_test.index)

explainer = shap.TreeExplainer(model_pipeline.named_steps["classifier"])
raw_shap = explainer.shap_values(X_test_t)
if isinstance(raw_shap, list):
    shap_fraud = np.asarray(raw_shap[1])
elif getattr(raw_shap, "ndim", 0) == 3:
    shap_fraud = raw_shap[:, :, 1]
else:
    shap_fraud = np.asarray(raw_shap)

feature_importance = pd.DataFrame({
    "feature": transformed_names,
    "importance": np.abs(shap_fraud).mean(axis=0),
}).sort_values("importance", ascending=False).reset_index(drop=True)

print(f"Top {top_n_features} Features by Mean |SHAP|:")
print(feature_importance.head(top_n_features).to_string(index=False))

plt.figure(figsize=(10, 7))
sns.barplot(data=feature_importance.head(top_n_features), x="importance", y="feature")
plt.title("Top 20 Feature Importances (47-Feature RandomForest, Mean |SHAP|)")
plt.tight_layout()
plt.show()


# COMMAND ----------

# Log Pipeline, Metrics, Signature & SHAP Plot to MLflow / Unity Catalog
with mlflow.start_run(run_name="RandomForest_49Schema_TimeSplit") as run:
    mlflow_run_id = run.info.run_id
    mlflow.log_params(rf_params)
    mlflow.log_param("split_type", "time_based")
    mlflow.log_param("test_fraction", test_fraction)
    mlflow.log_param("num_features", len(feature_columns))
    mlflow.log_param("feature_columns", ",".join(feature_columns))

    mlflow.log_metrics({
        "accuracy": accuracy, "precision": precision, "recall": recall,
        "f1_score": f1, "roc_auc": roc_auc, "pr_auc": pr_auc,
    })

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_fraud, X_test_t, max_display=top_n_features, show=False)
    plt.tight_layout()
    mlflow.log_figure(plt.gcf(), "shap_summary_plot.png")
    plt.close()

    signature = infer_signature(X_train.head(5), model_pipeline.predict_proba(X_train.head(5)))
    mlflow.sklearn.log_model(
        sk_model=model_pipeline,
        artifact_path="model",
        signature=signature,
        input_example=X_train.head(5),
        pyfunc_predict_fn="predict_proba",
        registered_model_name=model_name,
    )

print(f"✓ Model registered to '{model_name}' (Run ID: {mlflow_run_id})")


# COMMAND ----------

# Persist dashboard monitoring tables
kpi_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"],
    "Value": [float(accuracy), float(precision), float(recall), float(f1), float(roc_auc), float(pr_auc)],
})
results_df = pd.DataFrame({
    "fraud_probability": y_pred_proba.astype(float),
    "prediction": y_pred.astype(int),
    "actual": y_test.values.astype(int),
})
spark.createDataFrame(results_df[["fraud_probability"]]).write.mode("overwrite").saveAsTable(f"{catalog_name}.{schema_name}.fraud_probability_distribution")
spark.createDataFrame(results_df).write.mode("overwrite").saveAsTable(f"{catalog_name}.{schema_name}.fraud_model_predictions")
spark.createDataFrame(feature_importance).write.mode("overwrite").saveAsTable(f"{catalog_name}.{schema_name}.fraud_feature_importance")
spark.createDataFrame(kpi_df).write.mode("overwrite").saveAsTable(f"{catalog_name}.{schema_name}.fraud_model_metrics")
print(f"✓ Saved dashboard monitoring tables under {catalog_name}.{schema_name}.")
