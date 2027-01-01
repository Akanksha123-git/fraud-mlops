# Databricks notebook source
# MAGIC %md
# MAGIC # Promote Winning Challenger → Prod `@champion` (Shared Unity Catalog + Auto-Rollback)
# MAGIC
# MAGIC Databricks-native deployment notebook (no Git/GitHub Actions required) that safely promotes a winning
# MAGIC **Dev `@pit_challenger`** into **Prod `@champion`**:
# MAGIC 1. Verifies the immutable UC tag `ab_gate_passed=true` (unless `skip_gate_check=true`).
# MAGIC 2. **Cross-catalog safety**:
# MAGIC    - If `dev_catalog.dev_schema == prod_catalog.prod_schema`: promotes the exact validated UC model version.
# MAGIC    - If `dev_catalog.dev_schema != prod_catalog.prod_schema` (separate catalogs in shared UC): loads the trained `raw_model` artifact from Dev and **re-logs it via `fe.log_model` bound to PROD's PIT feature tables** so Prod serving NEVER reads Dev tables!
# MAGIC 3. Saves current Prod `@champion` as **`@previous_champion`** (1-click rollback).
# MAGIC 4. Promotes the new version as Prod **`@champion`** with full lineage tags.
# MAGIC 5. Deploys/updates the Prod serving endpoint (**100% `@champion`** + optional `AutoCaptureConfigInput` Inference Table).
# MAGIC 6. Runs a live **smoke test** — if it fails and `auto_rollback=true`, automatically restores **`@previous_champion` → `@champion`**!
# MAGIC 7. Logs the promotion audit record to `{prod_catalog}.{prod_schema}.model_promotion_history`.
# MAGIC

# COMMAND ----------

# MAGIC %pip install databricks-feature-engineering databricks-sdk mlflow scikit-learn==1.6.1 --quiet
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import os
import sys
import time
import uuid
import numpy as np
import pandas as pd
import mlflow
import mlflow.artifacts
from mlflow import MlflowClient
from mlflow.types import ColSpec, Schema
from pyspark.sql import functions as F
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    AutoCaptureConfigInput,
    EndpointCoreConfigInput,
    Route,
    ServedEntityInput,
    TrafficConfig,
)

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")

dbutils.widgets.text("dev_catalog", "fraud_dev", "Dev Catalog (Source Challenger)")
dbutils.widgets.text("dev_schema", "default", "Dev Schema (Source Challenger)")
dbutils.widgets.text("prod_catalog", "fraud_prod", "Prod Catalog (Target Champion)")
dbutils.widgets.text("prod_schema", "default", "Prod Schema (Target Champion)")
dbutils.widgets.text("config_table", "fraud_prod.default.mlops_use_case_config", "YAML Config Delta Table")
dbutils.widgets.text("config_version", "ACTIVE", "Pinned Config Version (or ACTIVE)")
dbutils.widgets.dropdown("load_from_yaml", "true", ["true", "false"], "Auto-Load Governance Settings from YAML?")
dbutils.widgets.text("model_base_name", "fraud_transaction_binary_classifier", "UC Model Base Name")
dbutils.widgets.text("challenger_alias", "pit_challenger", "Source Challenger Alias")
dbutils.widgets.text("champion_alias", "champion", "Target Champion Alias")
dbutils.widgets.text("previous_champion_alias", "previous_champion", "Rollback Backup Alias")
dbutils.widgets.text("prod_endpoint_name", "fraud_detection_endpoint_pit", "Prod Serving Endpoint Name")
dbutils.widgets.dropdown("enable_inference_table", "true", ["true", "false"], "Enable AutoCapture Inference Table")
dbutils.widgets.dropdown("auto_rollback", "true", ["true", "false"], "Auto-Rollback on Smoke Test Failure")
dbutils.widgets.dropdown("skip_gate_check", "false", ["false", "true"], "Skip ab_gate_passed Tag Check (Override)")
dbutils.widgets.dropdown("rollout_mode", "direct", ["direct", "canary"], "Rollout Mode (direct 100% or canary 10->50->100%)")
dbutils.widgets.text("canary_traffic_pct", "10", "Canary Traffic % (10, 50, or 100)")
dbutils.widgets.text("max_smoke_latency_ms", "15000", "Max Allowed Smoke Test Latency (ms)")
dbutils.widgets.text("approved_by", "databricks-workflow", "Approver / Triggered By")
dbutils.widgets.text("frontend_dir", "/Workspace/Users/akanksha.mhase@hoonartek.com/frontend", "Frontend dir (fraud_features.py)")

dev_catalog = dbutils.widgets.get("dev_catalog").strip()
dev_schema = dbutils.widgets.get("dev_schema").strip()
prod_catalog = dbutils.widgets.get("prod_catalog").strip()
prod_schema = dbutils.widgets.get("prod_schema").strip()
config_table = dbutils.widgets.get("config_table").strip()
config_version_req = dbutils.widgets.get("config_version").strip()
use_yaml = dbutils.widgets.get("load_from_yaml").strip().lower() == "true"
model_base = dbutils.widgets.get("model_base_name").strip()
chall_alias = dbutils.widgets.get("challenger_alias").strip()
champ_alias = dbutils.widgets.get("champion_alias").strip()
prev_alias = dbutils.widgets.get("previous_champion_alias").strip()
prod_endpoint = dbutils.widgets.get("prod_endpoint_name").strip()
enable_inf_table = dbutils.widgets.get("enable_inference_table").strip().lower() == "true"
auto_rollback = dbutils.widgets.get("auto_rollback").strip().lower() == "true"
skip_gate_check = dbutils.widgets.get("skip_gate_check").strip().lower() == "true"
rollout_mode = dbutils.widgets.get("rollout_mode").strip().lower()
canary_pct = max(1, min(100, int(float(dbutils.widgets.get("canary_traffic_pct") or "100"))))
max_smoke_latency_ms = float(dbutils.widgets.get("max_smoke_latency_ms") or "15000")
approved_by = dbutils.widgets.get("approved_by").strip()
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
            auto_rollback = bool(cfg_get(_ycfg, "governance.auto_rollback", auto_rollback))
            enable_inf_table = bool(cfg_get(_ycfg, "schedules.enable_inference_table", enable_inf_table))
            print(f"✓ Loaded YAML config '{resolved_cfg_ver}' (auto_rollback={auto_rollback}, enable_inference_table={enable_inf_table})")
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
FRAUD_FEATURES_PATH = os.path.join(next(p for p in sys.path if os.path.exists(os.path.join(p, "fraud_features.py"))), "fraud_features.py")
import fraud_features as ff

DEV_MODEL = f"{dev_catalog}.{dev_schema}.{model_base}"
PROD_MODEL = f"{prod_catalog}.{prod_schema}.{model_base}"
SAME_REGISTRY = (DEV_MODEL == PROD_MODEL)
HISTORY_TABLE = f"{prod_catalog}.{prod_schema}.model_promotion_history"
PROD_SILVER = f"{prod_catalog}.{prod_schema}.transactions_silver"
PROD_PIT_TABLE = f"{prod_catalog}.{prod_schema}.customer_rolling_features_pit"
PROD_CUST_TABLE = f"{prod_catalog}.{prod_schema}.transactions_fraud_detection_customer_features"

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()
fe = FeatureEngineeringClient()
w = WorkspaceClient()

promo_id = f"PROMO-{uuid.uuid4().hex[:8].upper()}"
promo_ts = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%d %H:%M:%S")
print(f"✓ Promotion Run: {promo_id} | {DEV_MODEL}@{chall_alias} -> {PROD_MODEL}@{champ_alias} (same_registry={SAME_REGISTRY})")


# COMMAND ----------

# 1. Verify Challenger & AB Gate Tag
chall_mv = client.get_model_version_by_alias(DEV_MODEL, chall_alias)
src_version = str(chall_mv.version)
tags = chall_mv.tags or {}
ab_run_id = tags.get("ab_run_id", "MANUAL")
gate_passed = str(tags.get("ab_gate_passed", "")).lower() == "true"

if not skip_gate_check and not gate_passed:
    raise RuntimeError(
        f"Promotion blocked: {DEV_MODEL} v{src_version} does not have UC tag ab_gate_passed=true "
        f"(found tags: {tags}). Run 19_ab_testing_evaluation first or set skip_gate_check=true."
    )

# Resolve previous Prod champion for rollback safety
prev_champ_version = None
try:
    prev_mv = client.get_model_version_by_alias(PROD_MODEL, champ_alias)
    prev_champ_version = str(prev_mv.version)
except Exception:
    prev_champ_version = None
print(f"  Source Challenger : {DEV_MODEL} v{src_version} (ab_run_id={ab_run_id}, gate_passed={gate_passed})")
print(f"  Current Champion  : {PROD_MODEL} v{prev_champ_version or 'NONE'}")


# COMMAND ----------

# 2. Register into Prod UC (direct if same registry; re-bound to Prod PIT tables if cross-catalog)
if SAME_REGISTRY:
    new_prod_version = src_version
    print(f"✓ Same UC registry — promoting v{new_prod_version} in place.")
else:
    print(f"🔄 Cross-catalog promotion in shared UC: re-binding raw_model to {PROD_PIT_TABLE} & {PROD_CUST_TABLE}...")
    local_dir = mlflow.artifacts.download_artifacts(f"models:/{DEV_MODEL}@{chall_alias}")
    spec_matches = [os.path.join(r, f) for r, _, fs in os.walk(local_dir) for f in fs if f == "feature_spec.yaml"]
    if not spec_matches:
        raise RuntimeError(f"Expected feature_spec.yaml + raw_model in {DEV_MODEL}@{chall_alias}.")
    raw_dir = os.path.join(os.path.dirname(spec_matches[0]), "raw_model")
    raw_pyfunc = mlflow.pyfunc.load_model(raw_dir)

    # Extract underlying PythonModel so it can be re-logged cleanly against PROD training_set schema
    wrapped_model = raw_pyfunc.unwrap_python_model()

    ROLLING_FEATURES = list(ff.ROLLING_FEATURE_COLUMNS)
    PROFILE_COLS = ["account_age_days", "customer_avg_balance", "customer_risk_score", "customer_home_state"]
    REQUEST_COLS = [c for c in ff.FEATURE_COLUMNS if c not in ROLLING_FEATURES and c not in PROFILE_COLS and c not in ("amount_to_avg_ratio", "transaction_hour", "is_weekend")]
    prod_keys = spark.table(PROD_SILVER).select(
        "customer_id",
        F.to_timestamp("transaction_timestamp").alias("transaction_timestamp"),
        *[c for c in REQUEST_COLS if c in spark.table(PROD_SILVER).columns],
        F.col("is_fraud").cast("int").alias("is_fraud"),
    ).limit(50)  # tiny schema sample solely to bind FeatureLookup lineage to PROD tables!
    prod_ts = fe.create_training_set(
        df=prod_keys,
        feature_lookups=[
            FeatureLookup(table_name=PROD_PIT_TABLE, lookup_key="customer_id", timestamp_lookup_key="transaction_timestamp", feature_names=ROLLING_FEATURES),
            FeatureLookup(table_name=PROD_CUST_TABLE, lookup_key="customer_id", feature_names=PROFILE_COLS),
        ],
        label="is_fraud",
    )

    mlflow.set_experiment("/Shared/Fraud_Prod_Promotion")
    with mlflow.start_run(run_name=f"Promote_{promo_id}_from_v{src_version}") as run:
        mlflow.log_params({
            "source_model": DEV_MODEL,
            "source_version": src_version,
            "ab_run_id": ab_run_id,
            "approved_by": approved_by,
        })
        fe.log_model(
            model=wrapped_model,
            artifact_path="model",
            flavor=mlflow.pyfunc,
            training_set=prod_ts,
            registered_model_name=PROD_MODEL,
            infer_input_example=True,
            output_schema=Schema([ColSpec("double")]),
            code_paths=[FRAUD_FEATURES_PATH],
            pip_requirements=[
                f"mlflow=={mlflow.__version__}",
                "scikit-learn==1.6.1",
                f"pandas=={pd.__version__}",
                f"numpy=={np.__version__}",
            ],
        )
        run_id = run.info.run_id
    new_prod_version = str(max(int(v.version) for v in client.search_model_versions(f"name='{PROD_MODEL}'") if v.run_id == run_id))
    print(f"✓ Registered {PROD_MODEL} v{new_prod_version} bound to Prod feature tables.")

# Stamp immutable lineage tags (preserves ab_gate_passed so Dev -> Staging -> Prod chain passes cleanly!)
for tk, tv in {
    "promoted_from_model": DEV_MODEL,
    "promoted_from_version": src_version,
    "ab_run_id": ab_run_id,
    "ab_gate_passed": str(gate_passed).lower(),
    "ab_delta_pr_auc": tags.get("ab_delta_pr_auc", ""),
    "approved_by": approved_by,
    "promoted_at_ist": promo_ts,
    "deployment_mode": "shadow_verified",
}.items():
    try:
        client.set_model_version_tag(PROD_MODEL, new_prod_version, tk, str(tv)[:250])
    except Exception:
        pass


# COMMAND ----------

# 3. Backup @previous_champion & Promote @champion ONLY on full 100% rollout
is_canary_stage = (rollout_mode == "canary" and canary_pct < 100 and prev_champ_version and prev_champ_version != new_prod_version)

if prev_champ_version and prev_champ_version != new_prod_version:
    client.set_registered_model_alias(PROD_MODEL, prev_alias, prev_champ_version)
    print(f"✓ Backed up previous champion: {PROD_MODEL} v{prev_champ_version} -> @{prev_alias}")

if is_canary_stage:
    print(f"🐤 Canary stage ({canary_pct}% new v{new_prod_version} / {100 - canary_pct}% stable v{prev_champ_version}) — @{champ_alias} stays on v{prev_champ_version} until 100% stage!")
else:
    client.set_registered_model_alias(PROD_MODEL, champ_alias, new_prod_version)
    print(f"✓ Promoted: {PROD_MODEL} v{new_prod_version} -> @{champ_alias} (100% rollout)")


def _deploy_endpoint(version_str: str, entity_prefix: str = "champion", stable_version: str = "", traffic_pct: int = 100):
    auto_cap = None
    if enable_inf_table:
        auto_cap = AutoCaptureConfigInput(
            catalog_name=prod_catalog,
            schema_name=prod_schema,
            table_name_prefix=f"{prod_endpoint}_payload",
            enabled=True,
        )
    new_entity = ServedEntityInput(
        name=f"{entity_prefix}-v{version_str}",
        entity_name=PROD_MODEL,
        entity_version=str(version_str),
        workload_size="Small",
        scale_to_zero_enabled=True,
    )
    if stable_version and stable_version != str(version_str) and 0 < traffic_pct < 100:
        stable_entity = ServedEntityInput(
            name=f"champion-stable-v{stable_version}",
            entity_name=PROD_MODEL,
            entity_version=str(stable_version),
            workload_size="Small",
            scale_to_zero_enabled=True,
        )
        served_list = [stable_entity, new_entity]
        traffic_cfg = TrafficConfig(
            routes=[
                Route(served_model_name=stable_entity.name, traffic_percentage=100 - traffic_pct),
                Route(served_model_name=new_entity.name, traffic_percentage=traffic_pct),
            ]
        )
        print(f"🐤 Updating '{prod_endpoint}' -> CANARY {100 - traffic_pct}% v{stable_version} / {traffic_pct}% v{version_str}")
    else:
        served_list = [new_entity]
        traffic_cfg = TrafficConfig(
            routes=[Route(served_model_name=new_entity.name, traffic_percentage=100)]
        )
        print(f"🔄 Updating '{prod_endpoint}' -> 100% v{version_str}")

    existing = {ep.name for ep in w.serving_endpoints.list()}
    if prod_endpoint not in existing:
        cfg_kwargs = {"name": prod_endpoint, "served_entities": served_list, "traffic_config": traffic_cfg}
        if auto_cap is not None:
            cfg_kwargs["auto_capture_config"] = auto_cap
        return w.serving_endpoints.create_and_wait(name=prod_endpoint, config=EndpointCoreConfigInput(**cfg_kwargs))
    upd_kwargs = {"name": prod_endpoint, "served_entities": served_list, "traffic_config": traffic_cfg}
    if auto_cap is not None:
        upd_kwargs["auto_capture_config"] = auto_cap
    return w.serving_endpoints.update_config_and_wait(**upd_kwargs)


def _smoke_test():
    sample_cust = spark.table(PROD_CUST_TABLE).select("customer_id").limit(1).first()["customer_id"]
    payload = [{
        "customer_id": sample_cust,
        "transaction_timestamp": pd.Timestamp.now(tz="Asia/Kolkata").strftime("%Y-%m-%dT%H:%M:%S"),
        "transaction_amount": 25000.0,
        "transaction_type": "IMPS",
        "transaction_channel": "Mobile",
        "merchant_category_code": "P2P_TRANSFER",
        "transaction_status": "APPROVED",
        "beneficiary_new_flag": 0, "beneficiary_age_days": 120,
        "beneficiary_txn_count_24h": 1, "beneficiary_amount_sum_24h": 25000.0,
        "beneficiary_unique_customer_count": 1, "beneficiary_risk_score": 0.1,
        "beneficiary_fraud_report_flag": 0, "device_age_days": 300,
        "new_device_flag": 0, "device_customer_count": 1, "sim_change_last_7d_flag": 0,
        "device_rooted_flag": 0, "device_behavior_deviation": 0.1,
        "ip_reputation_risk_score": 0.1, "vpn_proxy_flag": 0,
        "transaction_origin_state": "Maharashtra", "geo_distance_km": 0.0,
        "geo_velocity_kmph": 0.0, "failed_login_attempts_1h": 0,
        "failed_otp_attempts_1h": 0, "failed_pin_attempts_1h": 0,
        "authentication_method": "OTP", "mfa_success_flag": 1,
        "password_reset_last_24h_flag": 0, "account_access_change_flag": 0,
    }]
    t0 = time.perf_counter()
    resp = w.serving_endpoints.query(name=prod_endpoint, dataframe_records=payload)
    lat_ms = (time.perf_counter() - t0) * 1000.0
    prob = float(resp.predictions[0])
    assert 0.0 <= prob <= 1.0, f"Invalid probability {prob}"
    assert lat_ms <= max_smoke_latency_ms, f"Latency {lat_ms:.1f} ms exceeded max {max_smoke_latency_ms} ms"
    return prob, lat_ms


# 4. Deploy & Smoke Test (with Auto-Rollback)
deploy_status = "CANARY_OK" if is_canary_stage else "SUCCESS"
smoke_prob = None
smoke_latency_ms = None
rollback_performed = False
error_msg = ""

try:
    if is_canary_stage:
        _deploy_endpoint(new_prod_version, entity_prefix="challenger-canary", stable_version=prev_champ_version, traffic_pct=canary_pct)
    else:
        _deploy_endpoint(new_prod_version, entity_prefix="champion", stable_version="", traffic_pct=100)
    smoke_prob, smoke_latency_ms = _smoke_test()
    print(f"✓ Smoke test passed ({deploy_status})! P(fraud)={smoke_prob:.4f} | latency={smoke_latency_ms:.1f} ms")
except Exception as e:
    error_msg = str(e)[:400]
    deploy_status = "FAILED"
    print(f"❌ Deployment / smoke test failed: {error_msg}")
    if auto_rollback and prev_champ_version:
        print(f"↩️ Rolling back {prod_endpoint} -> 100% {PROD_MODEL}@{champ_alias} v{prev_champ_version}...")
        client.set_registered_model_alias(PROD_MODEL, champ_alias, prev_champ_version)
        _deploy_endpoint(prev_champ_version, entity_prefix="champion-rollback", stable_version="", traffic_pct=100)
        rollback_performed = True
        deploy_status = "ROLLED_BACK"
        print("✓ Rollback completed.")

# 5. Audit History
hist_row = pd.DataFrame([{
    "promo_id": promo_id,
    "promo_ts": promo_ts,
    "dev_model": DEV_MODEL,
    "source_challenger_version": src_version,
    "prod_model": PROD_MODEL,
    "new_champion_version": new_prod_version,
    "previous_champion_version": prev_champ_version or "NONE",
    "prod_endpoint_name": prod_endpoint,
    "ab_run_id": ab_run_id,
    "approved_by": approved_by,
    "deploy_status": deploy_status,
    "rollback_performed": bool(rollback_performed),
    "smoke_test_prob": round(float(smoke_prob), 5) if smoke_prob is not None else None,
    "smoke_test_latency_ms": round(float(smoke_latency_ms), 2) if smoke_latency_ms is not None else None,
    "error_msg": error_msg,
}])
spark.createDataFrame(hist_row).write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(HISTORY_TABLE)
display(hist_row)

if deploy_status not in ("SUCCESS", "CANARY_OK"):
    raise RuntimeError(f"Promotion {promo_id} ended with status={deploy_status}: {error_msg}")

try:
    dbutils.jobs.taskValues.set(key="promo_id", value=promo_id)
    dbutils.jobs.taskValues.set(key="new_champion_version", value=new_prod_version)
    dbutils.jobs.taskValues.set(key="previous_champion_version", value=prev_champ_version or "NONE")
    dbutils.jobs.taskValues.set(key="deploy_status", value=deploy_status)
except Exception:
    pass
