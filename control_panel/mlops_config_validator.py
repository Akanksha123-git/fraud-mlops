"""
Metadata-Driven Config Validator, Human Approval Queue & Safe Job Launcher.

Replaces Git YAML with versioned configs in Unity Catalog (`mlops_use_case_config` + UC Volume)
and enforces the human-in-the-loop approval gate (`mlops_action_proposals`) before launching
any Lakeflow Job or rollback action.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml

try:
    from zoneinfo import ZoneInfo
    IST_TZ = ZoneInfo("Asia/Kolkata")
except Exception:
    IST_TZ = timezone(timedelta(hours=5, minutes=30))

REQUIRED_TOP_KEYS = [
    "use_case",
    "environments",
    "data_and_labels",
    "drift_thresholds",
    "ab_gates",
    "jobs",
    "governance",
]

ALLOWED_ACTIONS = {
    "RUN_DRIFT_CHECK",
    "RETRAIN_CHALLENGER",
    "PROMOTE_TO_STAGING",
    "PROMOTE_CHALLENGER",
    "ROLLBACK_CHAMPION",
    "UPDATE_CONFIG_THRESHOLD",
}


def now_ist_str() -> str:
    return datetime.now(timezone.utc).astimezone(IST_TZ).strftime("%Y-%m-%d %H:%M:%S")


def compute_config_version(yaml_text: str) -> Tuple[str, str]:
    digest = hashlib.sha256((yaml_text or "").encode("utf-8")).hexdigest()[:12]
    return f"cfg-{digest}", digest


def validate_config_yaml(yaml_text: str) -> Tuple[bool, List[str], Optional[Dict[str, Any]]]:
    """Validate use-case YAML strictly before saving or launching any job."""
    errors: List[str] = []
    if not (yaml_text or "").strip():
        return False, ["YAML content is empty."], None
    try:
        cfg = yaml.safe_load(yaml_text)
    except Exception as e:
        return False, [f"YAML syntax error: {e}"], None

    if not isinstance(cfg, dict):
        return False, ["Root YAML element must be a mapping."], None

    for key in REQUIRED_TOP_KEYS:
        if key not in cfg or not isinstance(cfg[key], dict):
            errors.append(f"Missing required section: '{key}'")

    if errors:
        return False, errors, cfg

    # Environments checks (3-tier: dev -> staging -> prod)
    env = cfg["environments"]
    for req in (
        "dev_catalog", "dev_schema",
        "staging_catalog", "staging_schema", "staging_endpoint_name",
        "prod_catalog", "prod_schema", "prod_endpoint_name",
        "model_base_name", "champion_alias", "challenger_alias",
    ):
        if not str(env.get(req, "")).strip():
            errors.append(f"environments.{req} must be non-empty.")

    # Drift threshold checks
    dt = cfg["drift_thresholds"]
    psi_w = float(dt.get("psi_warn", -1))
    psi_c = float(dt.get("psi_crit", -1))
    if not (0.0 < psi_w < psi_c < 2.0):
        errors.append("drift_thresholds must satisfy 0 < psi_warn < psi_crit < 2.0.")
    js_w = float(dt.get("js_warn", -1))
    js_c = float(dt.get("js_crit", -1))
    if not (0.0 < js_w < js_c <= 1.0):
        errors.append("drift_thresholds must satisfy 0 < js_warn < js_crit <= 1.0.")
    if int(dt.get("min_critical_features_for_retrain", 0)) < 1:
        errors.append("drift_thresholds.min_critical_features_for_retrain must be >= 1.")
    if not (0.0 < float(dt.get("pr_auc_drop_threshold", 0)) < 1.0):
        errors.append("drift_thresholds.pr_auc_drop_threshold must be in (0, 1).")

    # A/B gate checks
    ab = cfg["ab_gates"]
    if float(ab.get("max_latency_ratio", 0)) < 1.0:
        errors.append("ab_gates.max_latency_ratio must be >= 1.0.")
    if not (0.0 <= float(ab.get("max_error_rate", -1)) <= 0.5):
        errors.append("ab_gates.max_error_rate must be in [0, 0.5].")
    if float(ab.get("min_pr_auc_gain", -1)) < 0.0:
        errors.append("ab_gates.min_pr_auc_gain must be >= 0.0.")

    # Governance allowed actions
    gov_actions = cfg["governance"].get("allowed_agent_actions", [])
    if not isinstance(gov_actions, list) or not gov_actions:
        errors.append("governance.allowed_agent_actions must be a non-empty list.")
    else:
        unknown = [a for a in gov_actions if a not in ALLOWED_ACTIONS]
        if unknown:
            errors.append(f"Unknown governance.allowed_agent_actions: {unknown}")

    return len(errors) == 0, errors, cfg


def load_local_default_yaml() -> str:
    """Load local config/fraud_detection.yaml fallback when UC table isn't initialized yet."""
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "config", "fraud_detection.yaml"),
        os.path.join(os.path.dirname(here), "config", "fraud_detection.yaml"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
    return ""


class ControlPlaneStore:
    """Unity Catalog + Lakeflow Jobs backend for the Agentic MLOps Control Panel."""

    def __init__(self, w, warehouse_id: str, catalog: str = "workspace", schema: str = "default", volume_name: str = "mlops_config"):
        self.w = w
        self.warehouse_id = warehouse_id
        self.catalog = catalog
        self.schema = schema
        self.volume_name = volume_name

    @property
    def fq_config(self) -> str:
        return f"{self.catalog}.{self.schema}.mlops_use_case_config"

    @property
    def fq_proposals(self) -> str:
        return f"{self.catalog}.{self.schema}.mlops_action_proposals"

    @property
    def fq_history(self) -> str:
        return f"{self.catalog}.{self.schema}.mlops_run_history"

    @property
    def volume_path(self) -> str:
        return f"/Volumes/{self.catalog}/{self.schema}/{self.volume_name}"

    def run_sql(self, statement: str, params: Optional[Dict[str, Any]] = None, row_limit: int = 200) -> pd.DataFrame:
        from databricks.sdk.service.sql import StatementParameterListItem, StatementState

        if self.w is None or not self.warehouse_id:
            raise RuntimeError("Databricks credentials and SQL Warehouse ID are required.")

        plist = []
        for k, v in (params or {}).items():
            if v is None:
                plist.append(StatementParameterListItem(name=k, value=None))
            elif isinstance(v, bool):
                plist.append(StatementParameterListItem(name=k, value=str(v).lower(), type="BOOLEAN"))
            elif isinstance(v, int):
                plist.append(StatementParameterListItem(name=k, value=str(v), type="INT"))
            elif isinstance(v, float):
                plist.append(StatementParameterListItem(name=k, value=str(v), type="DOUBLE"))
            else:
                plist.append(StatementParameterListItem(name=k, value=str(v)))

        res = self.w.statement_execution.execute_statement(
            warehouse_id=self.warehouse_id,
            statement=statement,
            parameters=plist or None,
            wait_timeout="30s",
            row_limit=row_limit,
        )
        deadline = time.time() + 90
        while res.status and res.status.state in (StatementState.PENDING, StatementState.RUNNING) and time.time() < deadline:
            time.sleep(1.0)
            res = self.w.statement_execution.get_statement(res.statement_id)
        if not res.status or res.status.state != StatementState.SUCCEEDED:
            msg = getattr(getattr(res.status, "error", None), "message", None) or f"SQL state={getattr(res.status, 'state', None)}"
            raise RuntimeError(str(msg)[:500])
        cols = [c.name for c in res.manifest.schema.columns] if (res.manifest and res.manifest.schema and res.manifest.schema.columns) else []
        rows = (res.result.data_array if res.result and res.result.data_array else []) or []
        return pd.DataFrame(rows, columns=cols) if cols else pd.DataFrame()

    # ---- Config Versioning ----
    def get_active_config(self) -> Tuple[str, str, Dict[str, Any]]:
        """Returns (config_version, yaml_content, parsed_dict)."""
        try:
            df = self.run_sql(
                f"SELECT config_version, yaml_content FROM {self.fq_config} "
                "WHERE status = 'ACTIVE' ORDER BY created_at DESC LIMIT 1"
            )
            if not df.empty:
                ver = str(df.iloc[0]["config_version"])
                txt = str(df.iloc[0]["yaml_content"])
                return ver, txt, yaml.safe_load(txt) or {}
        except Exception:
            pass
        fallback = load_local_default_yaml()
        ver, _ = compute_config_version(fallback)
        return ver, fallback, yaml.safe_load(fallback) if fallback else {}

    def list_config_versions(self, limit: int = 20) -> pd.DataFrame:
        return self.run_sql(
            f"SELECT config_version, use_case_name, status, created_by, created_at, change_note, volume_path "
            f"FROM {self.fq_config} ORDER BY created_at DESC LIMIT {int(limit)}"
        )

    def save_config_version(self, yaml_text: str, created_by: str, change_note: str) -> Tuple[str, List[str]]:
        ok, errs, parsed = validate_config_yaml(yaml_text)
        if not ok or parsed is None:
            raise ValueError("Validation failed: " + " | ".join(errs))
        cfg_version, cfg_hash = compute_config_version(yaml_text)
        use_case_name = str(parsed["use_case"].get("name", "banking_fraud_detection"))
        now_ts = now_ist_str()
        snap_path = f"{self.volume_path}/fraud_detection_{cfg_version}.yaml"

        # Upload active & versioned snapshot to UC Volume (best-effort if Volume exists)
        try:
            self.w.files.upload(f"{self.volume_path}/fraud_detection.yaml", io.BytesIO(yaml_text.encode("utf-8")), overwrite=True)
            self.w.files.upload(snap_path, io.BytesIO(yaml_text.encode("utf-8")), overwrite=True)
        except Exception:
            pass

        self.run_sql(
            f"UPDATE {self.fq_config} SET status = 'SUPERSEDED' WHERE use_case_name = :uc AND status = 'ACTIVE'",
            {"uc": use_case_name},
        )
        self.run_sql(
            f"INSERT INTO {self.fq_config} "
            "(config_version, use_case_name, yaml_content, config_hash, status, created_by, created_at, change_note, volume_path) "
            "VALUES (:ver, :uc, :yaml, :h, 'ACTIVE', :by, :ts, :note, :vp)",
            {
                "ver": cfg_version,
                "uc": use_case_name,
                "yaml": yaml_text,
                "h": cfg_hash,
                "by": created_by,
                "ts": now_ts,
                "note": (change_note or "Updated via Control Panel")[:300],
                "vp": snap_path,
            },
        )
        return cfg_version, []

    # ---- Proposals (Agent -> Human Approval Queue) ----
    def create_proposal(
        self,
        action_type: str,
        title: str,
        reason: str,
        evidence_summary: str,
        target_params: Optional[Dict[str, Any]],
        proposed_by: str,
        config_version: str,
    ) -> str:
        act = str(action_type).strip().upper()
        if act not in ALLOWED_ACTIONS:
            raise ValueError(f"Unsupported action_type '{act}'. Allowed: {sorted(ALLOWED_ACTIONS)}")
        pid = f"PROP-{uuid.uuid4().hex[:8].upper()}"
        now_ts = now_ist_str()
        self.run_sql(
            f"INSERT INTO {self.fq_proposals} "
            "(proposal_id, created_at, proposed_by, action_type, title, reason, evidence_summary, "
            "target_params_json, config_version, status, approved_by, approved_at, approval_note, "
            "executed_job_id, executed_run_id, execution_error) "
            "VALUES (:pid, :ts, :pby, :act, :title, :reason, :ev, :params, :cv, 'PENDING', '', '', '', '', '', '')",
            {
                "pid": pid,
                "ts": now_ts,
                "pby": proposed_by,
                "act": act,
                "title": str(title)[:180],
                "reason": str(reason)[:1000],
                "ev": str(evidence_summary)[:1500],
                "params": json.dumps(target_params or {}, default=str),
                "cv": config_version,
            },
        )
        return pid

    def list_proposals(self, status_filter: Optional[str] = None, limit: int = 50) -> pd.DataFrame:
        where = ""
        params: Dict[str, Any] = {}
        if status_filter and status_filter != "ALL":
            where = "WHERE status = :st"
            params["st"] = status_filter
        return self.run_sql(
            f"SELECT * FROM {self.fq_proposals} {where} ORDER BY created_at DESC LIMIT {int(limit)}",
            params,
        )

    def reject_proposal(self, proposal_id: str, approver: str, note: str = "") -> None:
        self.run_sql(
            f"UPDATE {self.fq_proposals} SET status = 'REJECTED', approved_by = :by, approved_at = :ts, approval_note = :note "
            "WHERE proposal_id = :pid AND status = 'PENDING'",
            {"pid": proposal_id, "by": approver, "ts": now_ist_str(), "note": (note or "Rejected by reviewer")[:300]},
        )

    def record_run_trace(
        self,
        triggered_by: str,
        trigger_source: str,
        proposal_id: str,
        action_type: str,
        config_version: str,
        job_name: str = "",
        job_id: str = "",
        job_run_id: str = "",
        ab_run_id: str = "",
        promo_id: str = "",
        model_version: str = "",
        status: str = "SUBMITTED",
        notes: str = "",
    ) -> str:
        tid = f"TRACE-{uuid.uuid4().hex[:8].upper()}"
        self.run_sql(
            f"INSERT INTO {self.fq_history} "
            "(trace_id, started_at, triggered_by, trigger_source, proposal_id, action_type, config_version, "
            "job_name, job_id, job_run_id, ab_run_id, promo_id, model_version, status, notes) "
            "VALUES (:tid, :ts, :tby, :tsrc, :pid, :act, :cv, :jn, :jid, :jrid, :abid, :pmid, :mv, :st, :notes)",
            {
                "tid": tid,
                "ts": now_ist_str(),
                "tby": triggered_by,
                "tsrc": trigger_source,
                "pid": proposal_id,
                "act": action_type,
                "cv": config_version,
                "jn": job_name,
                "jid": str(job_id),
                "jrid": str(job_run_id),
                "abid": ab_run_id,
                "pmid": promo_id,
                "mv": str(model_version),
                "st": status,
                "notes": str(notes)[:400],
            },
        )
        return tid

    def list_run_history(self, limit: int = 50) -> pd.DataFrame:
        return self.run_sql(f"SELECT * FROM {self.fq_history} ORDER BY started_at DESC LIMIT {int(limit)}")

    def find_job_id(self, job_name: str) -> Optional[int]:
        matches = list(self.w.jobs.list(name=job_name))
        return int(matches[0].job_id) if matches else None

    def approve_and_execute(self, proposal_row: Dict[str, Any], approver: str, note: str = "") -> Dict[str, Any]:
        """Validate config, record human approval, and dispatch the exact Databricks action."""
        if not str(approver or "").strip():
            raise ValueError("Human approver identity is required before executing any proposal.")

        pid = str(proposal_row["proposal_id"])
        act = str(proposal_row["action_type"]).upper()
        target_params = json.loads(proposal_row.get("target_params_json") or "{}")

        cfg_ver, yaml_txt, cfg = self.get_active_config()
        ok, errs, _ = validate_config_yaml(yaml_txt)
        if not ok:
            err_msg = "Config validation failed: " + " | ".join(errs)
            self.run_sql(
                f"UPDATE {self.fq_proposals} SET status = 'FAILED', approved_by = :by, approved_at = :ts, "
                "approval_note = :note, execution_error = :err WHERE proposal_id = :pid",
                {"pid": pid, "by": approver, "ts": now_ist_str(), "note": note[:300], "err": err_msg[:400]},
            )
            raise RuntimeError(err_msg)

        env = cfg["environments"]
        jobs_cfg = cfg["jobs"]
        exec_job_id = ""
        exec_run_id = ""
        job_name = ""
        result_note = ""

        try:
            if act in ("RUN_DRIFT_CHECK", "RETRAIN_CHALLENGER", "PROMOTE_TO_STAGING", "PROMOTE_CHALLENGER"):
                job_key_map = {
                    "RUN_DRIFT_CHECK": "drift_monitor_job_name",
                    "RETRAIN_CHALLENGER": "challenger_train_ab_job_name",
                    "PROMOTE_TO_STAGING": "staging_promotion_job_name",
                    "PROMOTE_CHALLENGER": "prod_promotion_job_name",
                }
                job_name = jobs_cfg[job_key_map[act]]
                jid = self.find_job_id(job_name)
                if jid is None:
                    raise RuntimeError(f"Lakeflow Job '{job_name}' not found. Run 21_setup_cicd_and_monitoring_jobs first.")
                # Multi-task Lakeflow Jobs require `job_parameters` (NOT `notebook_params`!)
                run_waiter = self.w.jobs.run_now(
                    job_id=jid,
                    job_parameters={"config_version": cfg_ver, **{k: str(v) for k, v in target_params.items()}},
                )
                exec_job_id = str(jid)
                exec_run_id = str(run_waiter.run_id)
                result_note = f"Triggered Lakeflow Job '{job_name}' (run_id={exec_run_id}, config={cfg_ver})"

            elif act == "ROLLBACK_CHAMPION":
                from databricks.sdk.service.serving import ServedEntityInput
                prod_model = f"{env['prod_catalog']}.{env['prod_schema']}.{env['model_base_name']}"
                prev_alias = env.get("previous_champion_alias", "previous_champion")
                champ_alias = env.get("champion_alias", "champion")
                prod_ep = env["prod_endpoint_name"]

                # Resolve & set UC model alias via version-resilient UC REST API
                prev_info = self.w.api_client.do(
                    "GET",
                    f"/api/2.1/unity-catalog/models/{prod_model}/aliases/{prev_alias}",
                )
                prev_ver = str(prev_info["version"])
                self.w.api_client.do(
                    "PUT",
                    f"/api/2.1/unity-catalog/models/{prod_model}/aliases/{champ_alias}",
                    body={"version_num": int(prev_ver)},
                )
                self.w.serving_endpoints.update_config(
                    name=prod_ep,
                    served_entities=[
                        ServedEntityInput(
                            name=f"champion-rollback-v{prev_ver}",
                            entity_name=prod_model,
                            entity_version=prev_ver,
                            workload_size="Small",
                            scale_to_zero_enabled=True,
                        )
                    ],
                )
                exec_run_id = f"ROLLBACK-v{prev_ver}"
                result_note = f"Restored {prod_model}@{champ_alias} -> v{prev_ver} and rolling out on '{prod_ep}'"

            elif act == "UPDATE_CONFIG_THRESHOLD":
                updated = yaml.safe_load(yaml_txt)
                dt = updated.setdefault("drift_thresholds", {})
                ab = updated.setdefault("ab_gates", {})
                for k, v in target_params.items():
                    if k in dt:
                        dt[k] = v
                    elif k in ab:
                        ab[k] = v
                new_yaml = yaml.safe_dump(updated, sort_keys=False)
                new_ver, _ = self.save_config_version(new_yaml, approver, f"Approved proposal {pid}: {proposal_row.get('title', '')}")
                cfg_ver = new_ver
                exec_run_id = new_ver
                result_note = f"Created ACTIVE config version {new_ver}"

            self.run_sql(
                f"UPDATE {self.fq_proposals} SET status = 'EXECUTED', approved_by = :by, approved_at = :ts, "
                "approval_note = :note, executed_job_id = :jid, executed_run_id = :rid, execution_error = '' "
                "WHERE proposal_id = :pid",
                {"pid": pid, "by": approver, "ts": now_ist_str(), "note": (note or "Approved")[:300], "jid": exec_job_id, "rid": exec_run_id},
            )
            trace_id = self.record_run_trace(
                triggered_by=approver,
                trigger_source="agent_proposal_approved",
                proposal_id=pid,
                action_type=act,
                config_version=cfg_ver,
                job_name=job_name,
                job_id=exec_job_id,
                job_run_id=exec_run_id,
                status="SUBMITTED",
                notes=result_note,
            )
            return {"status": "EXECUTED", "trace_id": trace_id, "job_id": exec_job_id, "run_id": exec_run_id, "message": result_note}

        except Exception as e:
            err_msg = str(e)[:450]
            self.run_sql(
                f"UPDATE {self.fq_proposals} SET status = 'FAILED', approved_by = :by, approved_at = :ts, "
                "approval_note = :note, execution_error = :err WHERE proposal_id = :pid",
                {"pid": pid, "by": approver, "ts": now_ist_str(), "note": (note or "Approved")[:300], "err": err_msg},
            )
            self.record_run_trace(
                triggered_by=approver,
                trigger_source="agent_proposal_approved",
                proposal_id=pid,
                action_type=act,
                config_version=cfg_ver,
                job_name=job_name,
                status="FAILED",
                notes=err_msg,
            )
            raise
