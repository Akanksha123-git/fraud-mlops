"""
CI Unit Tests — Fraud Features, Rule Engine, YAML Config, Control Plane & Notebook Syntax.

Executed in GitHub Actions CI (`unit_tests`) before any Databricks deploy or promotion.
Run locally: pytest tests/test_fraud_features_and_config.py -v
"""

from __future__ import annotations

import ast
import glob
import os
import sys
import types

import pytest
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in ("frontend", "control_panel", "config"):
    p = os.path.join(REPO_ROOT, sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import fraud_features as ff
import mlops_config_validator as mcv
import yaml_config_loader as ycl


# ---------------------------------------------------------------------------
# 1. Feature Schema & Zero-Leakage Guarantees
# ---------------------------------------------------------------------------
def test_49_feature_schema_and_no_leakage():
    assert len(ff.ALL_49_FEATURES) == 49
    assert len(ff.FEATURE_COLUMNS) == 47  # 2 entity IDs excluded from ML
    assert not set(ff.FEATURE_COLUMNS).intersection(set(ff.LEAKAGE_COLUMNS))
    assert not set(ff.FEATURE_COLUMNS).intersection(set(ff.ENTITY_ID_FEATURES))
    assert not set(ff.FEATURE_COLUMNS).intersection(set(ff.TARGET_COLUMNS))


def test_geo_distance_helpers():
    assert ff.distance_between_states_km("Maharashtra", "Maharashtra") == 0.0
    d = ff.distance_between_states_km("Maharashtra", "Delhi")
    assert 1000.0 < d < 1500.0


def test_parse_endpoint_prediction_variants():
    assert ff.parse_endpoint_prediction(0.85) == ("FRAUD", 0.85)
    assert ff.parse_endpoint_prediction(0.50) == ("SUSPICIOUS", 0.50)
    assert ff.parse_endpoint_prediction(0.10) == ("LEGITIMATE", 0.10)
    assert ff.parse_endpoint_prediction([0.2, 0.8]) == ("FRAUD", 0.8)
    assert ff.parse_endpoint_prediction({"probability_of_fraud": 0.42}) == ("SUSPICIOUS", 0.42)


# ---------------------------------------------------------------------------
# 2. FR001-FR015 Combined Rule Engine Tests
# ---------------------------------------------------------------------------
def test_genuine_transaction_low_risk():
    txn = {
        "transaction_amount": 2500.0,
        "customer_avg_amount_30d": 5000.0,
        "amount_to_avg_ratio": 0.5,
        "transaction_status": "APPROVED",
        "merchant_category_code": "GROCERY",
        "transaction_hour": 13,
        "is_weekend": 0,
        "customer_risk_score": 0.1,
        "beneficiary_new_flag": 0,
        "beneficiary_age_days": 200,
        "beneficiary_risk_score": 0.05,
        "beneficiary_fraud_report_flag": 0,
        "beneficiary_unique_customer_count": 1,
        "new_device_flag": 0,
        "device_age_days": 500,
        "sim_change_last_7d_flag": 0,
        "ip_reputation_risk_score": 0.05,
        "vpn_proxy_flag": 0,
        "transaction_origin_state": "Maharashtra",
        "customer_home_state": "Maharashtra",
        "geo_distance_km": 0.0,
        "geo_velocity_kmph": 0.0,
        "failed_login_attempts_1h": 0,
        "failed_otp_attempts_1h": 0,
        "failed_pin_attempts_1h": 0,
        "mfa_success_flag": 1,
        "password_reset_last_24h_flag": 0,
        "account_access_change_flag": 0,
        "txn_count_5m": 1,
        "txn_count_1h": 1,
        "amount_sum_5m": 2500.0,
        "amount_sum_1h": 2500.0,
        "unique_beneficiaries_1h": 1,
        "declined_txn_count_1h": 0,
    }
    res = ff.evaluate_fraud_rules(txn)
    assert res["rule_risk_score"] < 25
    assert res["rule_risk_band"] == "LOW"
    comb = ff.combine_ml_and_rule_decision(0.08, "LEGITIMATE", res)
    assert comb["final_verdict"] == "LEGITIMATE"
    assert comb["final_decision"] == "PROCEED"


def test_sim_swap_account_takeover_critical():
    txn = {
        "transaction_amount": 250000.0,
        "customer_avg_amount_30d": 10000.0,
        "amount_to_avg_ratio": 25.0,
        "transaction_status": "APPROVED",
        "merchant_category_code": "P2P_TRANSFER",
        "transaction_hour": 2,
        "is_weekend": 0,
        "customer_risk_score": 0.3,
        "beneficiary_new_flag": 1,
        "beneficiary_age_days": 1,
        "beneficiary_risk_score": 0.88,
        "beneficiary_fraud_report_flag": 1,
        "beneficiary_unique_customer_count": 8,
        "new_device_flag": 1,
        "device_age_days": 1,
        "sim_change_last_7d_flag": 1,
        "ip_reputation_risk_score": 0.90,
        "vpn_proxy_flag": 1,
        "transaction_origin_state": "Delhi",
        "customer_home_state": "Maharashtra",
        "geo_distance_km": 1410.0,
        "geo_velocity_kmph": 1200.0,
        "failed_login_attempts_1h": 2,
        "failed_otp_attempts_1h": 3,
        "failed_pin_attempts_1h": 0,
        "mfa_success_flag": 1,
        "password_reset_last_24h_flag": 1,
        "account_access_change_flag": 1,
        "txn_count_5m": 6,
        "txn_count_1h": 8,
        "amount_sum_5m": 250000.0,
        "amount_sum_1h": 250000.0,
        "unique_beneficiaries_1h": 5,
        "declined_txn_count_1h": 0,
    }
    res = ff.evaluate_fraud_rules(txn)
    assert res["rule_risk_score"] >= 75
    assert res["rule_risk_band"] == "CRITICAL"
    assert "FR003" in res["triggered_rule_ids"]
    assert "FR004" in res["triggered_rule_ids"]
    assert "FR012" in res["triggered_rule_ids"]


# ---------------------------------------------------------------------------
# 3. YAML Config Validator & Control Plane Job Dispatch Tests
# ---------------------------------------------------------------------------
def test_fraud_yaml_valid_and_deterministic_hash():
    yaml_path = os.path.join(REPO_ROOT, "config", "fraud_detection.yaml")
    with open(yaml_path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    ok, errs, cfg = mcv.validate_config_yaml(raw)
    assert ok, errs
    assert cfg["environments"]["dev_catalog"] == "fraud_dev"
    assert cfg["environments"]["staging_catalog"] == "fraud_staging"
    assert cfg["environments"]["prod_catalog"] == "fraud_prod"
    v1, _ = mcv.compute_config_version(raw)
    v2, _ = mcv.compute_config_version(raw)
    assert v1 == v2 and v1.startswith("cfg-")


def test_invalid_yaml_rejected():
    bad = """
use_case: {name: test}
environments: {dev_catalog: d, dev_schema: s, staging_catalog: st, staging_schema: s, staging_endpoint_name: e, prod_catalog: p, prod_schema: s, prod_endpoint_name: ep, model_base_name: m, champion_alias: c, challenger_alias: ch}
data_and_labels: {}
drift_thresholds: {psi_warn: 0.30, psi_crit: 0.10, js_warn: 0.1, js_crit: 0.2, min_critical_features_for_retrain: 3, pr_auc_drop_threshold: 0.05}
ab_gates: {max_latency_ratio: 1.2, max_error_rate: 0.01, min_pr_auc_gain: 0.005}
jobs: {}
governance: {allowed_agent_actions: [INVALID_ACTION]}
"""
    ok, errs, _ = mcv.validate_config_yaml(bad)
    assert not ok
    assert any("psi_warn" in e for e in errs)
    assert any("INVALID_ACTION" in e for e in errs)


def test_control_plane_uses_job_parameters_not_notebook_params():
    yaml_path = os.path.join(REPO_ROOT, "config", "fraud_detection.yaml")
    raw = open(yaml_path, encoding="utf-8").read()
    _, _, cfg = mcv.validate_config_yaml(raw)
    ver, _ = mcv.compute_config_version(raw)

    captured = {}

    class MockJobs:
        def list(self, name):
            return [types.SimpleNamespace(job_id=77)]

        def run_now(self, **kwargs):
            captured.update(kwargs)
            return types.SimpleNamespace(run_id=888)

    class MockW:
        jobs = MockJobs()

    store = mcv.ControlPlaneStore(MockW(), "wh-test", "fraud_prod", "default", "mlops_config")
    store.get_active_config = lambda: (ver, raw, cfg)
    store.run_sql = lambda *a, **k: None

    res = store.approve_and_execute(
        {"proposal_id": "PROP-UNIT", "action_type": "PROMOTE_TO_STAGING", "target_params_json": "{}"},
        approver="ci@bank.demo",
    )
    assert res["status"] == "EXECUTED"
    assert "job_parameters" in captured
    assert "notebook_params" not in captured
    assert captured["job_parameters"]["config_version"] == ver


def test_yaml_config_loader_fallback():
    yaml_path = os.path.join(REPO_ROOT, "config", "fraud_detection.yaml")
    ver, cfg = ycl.load_yaml_config(spark=None, config_table="", fallback_yaml_paths=[yaml_path])
    assert ver.startswith("file:")
    assert ycl.cfg_get(cfg, "drift_thresholds.psi_crit", None) == 0.20


# ---------------------------------------------------------------------------
# 4. Syntax & YAML Gate Across Entire Repository
# ---------------------------------------------------------------------------
def test_all_python_files_parse_cleanly():
    py_files = glob.glob(os.path.join(REPO_ROOT, "**", "*.py"), recursive=True)
    assert len(py_files) >= 22
    for path in py_files:
        src = open(path, encoding="utf-8").read()
        clean = "\n".join("" if l.lstrip().startswith("# MAGIC") else l for l in src.splitlines())
        ast.parse(clean, filename=path)


def test_all_yaml_files_parse_cleanly():
    yaml_files = [
        os.path.join(REPO_ROOT, "config", "fraud_detection.yaml"),
        os.path.join(REPO_ROOT, "control_panel", "app.yaml"),
        os.path.join(REPO_ROOT, "frontend", "app.yaml"),
        os.path.join(REPO_ROOT, "databricks.yml"),
        os.path.join(REPO_ROOT, ".gitlab-ci.yml"),
        os.path.join(REPO_ROOT, ".github", "workflows", "mlops.yml"),
        os.path.join(REPO_ROOT, ".github", "workflows", "train-dev-challenger.yml"),
        os.path.join(REPO_ROOT, ".github", "workflows", "rollback.yml"),
    ]
    for path in yaml_files:
        if os.path.exists(path):
            parsed = yaml.safe_load(open(path, encoding="utf-8").read())
            assert isinstance(parsed, dict), f"Invalid YAML root in {path}"
