# Databricks notebook source
# MAGIC %md
# MAGIC # Model Serving Endpoint Deployment (`fraud_detection_endpoint_pit`)
# MAGIC
# MAGIC Deploys (or updates) `fraud_detection_endpoint_pit` to serve `@pit_challenger` (47 ML features via Lakebase online lookup) and runs a smoke test using the new `CUST00061`-style banking payload.
# MAGIC

# COMMAND ----------

# MAGIC %pip install databricks-sdk mlflow scikit-learn==1.6.1 --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import time
import mlflow
from mlflow.tracking import MlflowClient
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    AutoCaptureConfigInput,
    EndpointCoreConfigInput,
    ServedEntityInput,
)

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")
dbutils.widgets.text("catalog_name", "workspace", "Catalog Name")
dbutils.widgets.text("schema_name", "default", "Schema Name")
dbutils.widgets.text("model_alias", "pit_challenger", "Model Alias (champion / pit_challenger)")
dbutils.widgets.text("endpoint_name", "fraud_detection_endpoint_pit", "Serving Endpoint Name")
dbutils.widgets.dropdown("enable_inference_table", "false", ["false", "true"], "Enable AutoCapture Inference Table")
catalog = dbutils.widgets.get("catalog_name").strip()
schema = dbutils.widgets.get("schema_name").strip()
MODEL_ALIAS = dbutils.widgets.get("model_alias").strip()
ENDPOINT_NAME = dbutils.widgets.get("endpoint_name").strip()
ENABLE_INF_TABLE = dbutils.widgets.get("enable_inference_table").strip().lower() == "true"

MODEL_NAME = f"{catalog}.{schema}.fraud_transaction_binary_classifier"

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
w = WorkspaceClient()

try:
    mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
except Exception:
    if MODEL_ALIAS == "champion":
        print(f"ℹ️ @{MODEL_ALIAS} not set yet; falling back to @pit_challenger.")
        MODEL_ALIAS = "pit_challenger"
        mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    else:
        raise
served_version = str(mv.version)
print(f"✓ Resolved {MODEL_NAME}@{MODEL_ALIAS} -> v{served_version}")


# COMMAND ----------

entity_prefix = MODEL_ALIAS.replace("_", "-")
served_entity = ServedEntityInput(
    name=f"{entity_prefix}-v{served_version}",
    entity_name=MODEL_NAME,
    entity_version=served_version,
    workload_size="Small",
    scale_to_zero_enabled=True,
)
auto_capture = (
    AutoCaptureConfigInput(
        catalog_name=catalog,
        schema_name=schema,
        table_name_prefix=f"{ENDPOINT_NAME}_payload",
        enabled=True,
    )
    if ENABLE_INF_TABLE
    else None
)
existing = {ep.name for ep in w.serving_endpoints.list()}
if ENDPOINT_NAME not in existing:
    print(f"🚀 Creating '{ENDPOINT_NAME}' -> v{served_version} (inference_table={ENABLE_INF_TABLE})...")
    cfg_kwargs = {"name": ENDPOINT_NAME, "served_entities": [served_entity]}
    if auto_capture is not None:
        cfg_kwargs["auto_capture_config"] = auto_capture
    ep = w.serving_endpoints.create_and_wait(
        name=ENDPOINT_NAME,
        config=EndpointCoreConfigInput(**cfg_kwargs),
    )
else:
    print(f"🔄 Updating '{ENDPOINT_NAME}' -> v{served_version} (inference_table={ENABLE_INF_TABLE})...")
    upd_kwargs = {"name": ENDPOINT_NAME, "served_entities": [served_entity]}
    if auto_capture is not None:
        upd_kwargs["auto_capture_config"] = auto_capture
    ep = w.serving_endpoints.update_config_and_wait(**upd_kwargs)
print("✓ Endpoint READY:", ep.state)


# COMMAND ----------

# Smoke test with a new-schema payload (uses CUST00061 format from india_banking_fraud_realistic_5000.csv)
sample_cust = spark.table(f"{catalog}.{schema}.transactions_fraud_detection_customer_features").select("customer_id").limit(1).first()["customer_id"]
sample_payload = [{
    "customer_id": sample_cust,
    "transaction_timestamp": "2026-12-20T02:15:00",
    "transaction_amount": 250000.0,
    "transaction_type": "IMPS",
    "transaction_channel": "Mobile",
    "merchant_category_code": "P2P_TRANSFER",
    "transaction_status": "APPROVED",
    "beneficiary_new_flag": 1,
    "beneficiary_age_days": 1,
    "beneficiary_txn_count_24h": 3,
    "beneficiary_amount_sum_24h": 250000.0,
    "beneficiary_unique_customer_count": 7,
    "beneficiary_risk_score": 0.85,
    "beneficiary_fraud_report_flag": 1,
    "device_age_days": 1,
    "new_device_flag": 1,
    "device_customer_count": 1,
    "sim_change_last_7d_flag": 1,
    "device_rooted_flag": 0,
    "device_behavior_deviation": 0.82,
    "ip_reputation_risk_score": 0.88,
    "vpn_proxy_flag": 1,
    "transaction_origin_state": "Delhi",
    "geo_distance_km": 1410.0,
    "geo_velocity_kmph": 1200.0,
    "failed_login_attempts_1h": 1,
    "failed_otp_attempts_1h": 3,
    "failed_pin_attempts_1h": 0,
    "authentication_method": "OTP",
    "mfa_success_flag": 1,
    "password_reset_last_24h_flag": 1,
    "account_access_change_flag": 1,
}]

t0 = time.perf_counter()
resp = w.serving_endpoints.query(name=ENDPOINT_NAME, dataframe_records=sample_payload)
lat = (time.perf_counter() - t0) * 1000.0
print(f"✓ {ENDPOINT_NAME} responded in {lat:.1f} ms | customer={sample_cust} | P(fraud)={resp.predictions}")
