"""
MLOps Control Plane Agent (Separate from Fraud Analyst Copilot).

Reviews data drift, model drift, Shadow A/B verdicts, active YAML config, UC model aliases,
and Lakeflow Job run history. STRICTLY PROPOSE-ONLY: submits `PENDING` action proposals
into `mlops_action_proposals` for human approval in the Control Panel UI.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from mlops_config_validator import ALLOWED_ACTIONS, ControlPlaneStore, now_ist_str

AGENT_MODEL = os.getenv("AGENT_MODEL", "system.ai.llama-4-maverick")
MAX_STEPS = 8
MAX_TOOL_CHARS = 10000

_FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|merge|drop|alter|create|grant|revoke|truncate|copy|optimize|vacuum|refresh|call|"
    r"restore|msck|set|reset|cache|uncache|add|load|unset|execute|declare)\b",
    re.IGNORECASE,
)

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "get_use_case_config",
        "description": "Read the active versioned YAML config (`mlops_use_case_config`), including drift thresholds, A/B gates, environments, and allowed actions.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_drift_summary",
        "description": "Get latest data drift (`data_drift_metrics`) and model drift (`model_drift_metrics`) status, top drifting features, score PSI, and PR-AUC/Recall deltas.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_ab_status",
        "description": "Get latest Champion vs Challenger Shadow A/B evaluation (`ab_test_summary`) and recent real-time shadow stats (`ab_test_realtime_logs`).",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_model_versions",
        "description": "Inspect active Unity Catalog aliases (@champion, @pit_challenger, @previous_champion) and promotion tags for the fraud model.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "get_job_runs",
        "description": "List recent Databricks Lakeflow Job runs for the 3 MLOps CI/CD jobs (Drift Monitor, Challenger Train & Shadow Gate, Prod Promotion).",
        "parameters": {"type": "object", "properties": {"limit_per_job": {"type": "integer", "description": "default 5"}}}}},
    {"type": "function", "function": {
        "name": "get_run_history",
        "description": "Read the control plane traceability log (`mlops_run_history`) and pending/past action proposals (`mlops_action_proposals`).",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "run_sql",
        "description": "Run ONE read-only SELECT / WITH query against the monitoring, A/B, promotion, or control-plane tables.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "propose_action",
        "description": (
            "Submit a PENDING action proposal to the Human Approval Queue (`mlops_action_proposals`). "
            "NEVER executes directly — a human must click Approve & Launch in the Control Panel UI. "
            "Allowed action_type values: RUN_DRIFT_CHECK, RETRAIN_CHALLENGER, PROMOTE_TO_STAGING, PROMOTE_CHALLENGER, "
            "ROLLBACK_CHAMPION, UPDATE_CONFIG_THRESHOLD."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action_type": {"type": "string", "enum": sorted(ALLOWED_ACTIONS)},
                "title": {"type": "string", "description": "Short action title, e.g. 'Retrain Challenger after PSI breach'"},
                "reason": {"type": "string", "description": "Why this action is recommended right now"},
                "evidence_summary": {"type": "string", "description": "Exact metrics, feature names, run IDs, and versions supporting the proposal"},
                "target_params": {"type": "object", "description": "Optional notebook/threshold overrides (e.g. {'psi_crit': 0.25})"},
            },
            "required": ["action_type", "title", "reason", "evidence_summary"],
        }}},
]


def _validate_ro_sql(query: str) -> str:
    q = (query or "").strip().rstrip(";").strip()
    if not q or ";" in q:
        raise ValueError("Provide a single read-only SELECT / WITH query.")
    no_str = re.sub(r"'(?:[^'\\]|\\.)*'", "''", q)
    if not re.match(r"^\s*(select|with)\b", no_str, re.IGNORECASE):
        raise ValueError("Only SELECT / WITH statements are allowed.")
    bad = _FORBIDDEN_SQL.search(no_str)
    if bad:
        raise ValueError(f"Forbidden SQL keyword '{bad.group(1)}' — agent SQL is read-only.")
    return q


def _trunc(obj: Any) -> str:
    s = json.dumps(obj, default=str)
    return s if len(s) <= MAX_TOOL_CHARS else s[:MAX_TOOL_CHARS] + "... [truncated]"


class MLOpsControlAgent:
    """Tool-calling MLOps Control Plane Agent (propose-only, human-approved execution)."""

    def __init__(self, store: ControlPlaneStore, user: str):
        self.store = store
        self.w = store.w
        self.user = user
        self.cat = store.catalog
        self.sch = store.schema

    def _fq(self, tbl: str) -> str:
        return f"{self.cat}.{self.sch}.{tbl}"

    def _tool_get_config(self) -> Dict[str, Any]:
        ver, txt, parsed = self.store.get_active_config()
        return {"config_version": ver, "parsed_config": parsed}

    def _tool_get_drift(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        try:
            df = self.store.run_sql(
                f"SELECT run_id, run_ts, feature_name, feature_type, primary_metric_name, primary_metric_value, "
                f"drift_status, baseline_mean, current_mean FROM {self._fq('data_drift_metrics')} "
                f"WHERE run_ts = (SELECT MAX(run_ts) FROM {self._fq('data_drift_metrics')}) "
                "ORDER BY primary_metric_value DESC LIMIT 20"
            )
            out["data_drift_top20"] = df.to_dict(orient="records")
        except Exception as e:
            out["data_drift_error"] = str(e)[:250]
        try:
            mdf = self.store.run_sql(
                f"SELECT run_id, run_ts, scope, metric_name, baseline_value, metric_value, delta_value, drift_status, note "
                f"FROM {self._fq('model_drift_metrics')} "
                f"WHERE run_ts = (SELECT MAX(run_ts) FROM {self._fq('model_drift_metrics')}) LIMIT 30"
            )
            out["model_drift_latest"] = mdf.to_dict(orient="records")
        except Exception as e:
            out["model_drift_error"] = str(e)[:250]
        return out

    def _tool_get_ab(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        try:
            ab = self.store.run_sql(f"SELECT * FROM {self._fq('ab_test_summary')} ORDER BY eval_ts DESC LIMIT 5")
            out["ab_test_summary"] = ab.to_dict(orient="records")
        except Exception as e:
            out["ab_summary_error"] = str(e)[:250]
        try:
            sh = self.store.run_sql(
                f"SELECT COUNT(*) AS samples, ROUND(AVG(agreement)*100, 2) AS agree_pct, "
                f"ROUND(AVG(champion_latency_ms), 1) AS avg_champ_ms, ROUND(AVG(challenger_latency_ms), 1) AS avg_chall_ms, "
                f"SUM(CASE WHEN COALESCE(shadow_error,'') <> '' THEN 1 ELSE 0 END) AS shadow_errors "
                f"FROM {self._fq('ab_test_realtime_logs')}"
            )
            out["shadow_realtime_stats"] = sh.to_dict(orient="records")
        except Exception as e:
            out["shadow_logs_error"] = str(e)[:250]
        return out

    def _tool_get_models(self) -> Dict[str, Any]:
        _, _, cfg = self.store.get_active_config()
        env = cfg.get("environments", {})
        base = env.get("model_base_name", "fraud_transaction_binary_classifier")
        targets = [
            ("dev", f"{env.get('dev_catalog', self.cat)}.{env.get('dev_schema', self.sch)}.{base}", env.get("challenger_alias", "pit_challenger")),
            ("staging", f"{env.get('staging_catalog', self.cat)}.{env.get('staging_schema', self.sch)}.{base}", env.get("staging_alias", "staging_candidate")),
            ("prod", f"{env.get('prod_catalog', self.cat)}.{env.get('prod_schema', self.sch)}.{base}", env.get("champion_alias", "champion")),
            ("prod_rollback", f"{env.get('prod_catalog', self.cat)}.{env.get('prod_schema', self.sch)}.{base}", env.get("previous_champion_alias", "previous_champion")),
        ]
        aliases: Dict[str, Any] = {}
        for label, mname, al in targets:
            try:
                info = self.w.api_client.do("GET", f"/api/2.1/unity-catalog/models/{mname}/aliases/{al}")
                aliases[label] = {
                    "model_name": mname,
                    "alias": al,
                    "version": str(info.get("version")),
                    "run_id": info.get("run_id"),
                    "status": info.get("status"),
                    "tags": info.get("tags", []),
                }
            except Exception as e:
                aliases[label] = {"model_name": mname, "alias": al, "note": str(e)[:140]}
        return {"environments": aliases}

    def _tool_get_job_runs(self, limit_per_job: int = 5) -> Dict[str, Any]:
        _, _, cfg = self.store.get_active_config()
        jobs_cfg = cfg.get("jobs", {})
        out: Dict[str, Any] = {}
        for key, jname in jobs_cfg.items():
            try:
                jid = self.store.find_job_id(jname)
                if jid is None:
                    out[key] = {"job_name": jname, "note": "Job not created yet"}
                    continue
                runs = list(self.w.jobs.list_runs(job_id=jid, limit=max(1, min(int(limit_per_job), 10))))
                out[key] = {
                    "job_name": jname,
                    "job_id": jid,
                    "runs": [
                        {
                            "run_id": r.run_id,
                            "life_cycle": str(getattr(r.state, "life_cycle_state", "")),
                            "result": str(getattr(r.state, "result_state", "")),
                            "message": str(getattr(r.state, "state_message", ""))[:160],
                        }
                        for r in runs
                    ],
                }
            except Exception as e:
                out[key] = {"job_name": jname, "error": str(e)[:200]}
        return out

    def _tool_get_history(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        try:
            out["recent_proposals"] = self.store.list_proposals(limit=10).to_dict(orient="records")
        except Exception as e:
            out["proposals_error"] = str(e)[:200]
        try:
            out["recent_runs"] = self.store.list_run_history(limit=10).to_dict(orient="records")
        except Exception as e:
            out["run_history_error"] = str(e)[:200]
        return out

    def _tool_propose_action(self, args: Dict[str, Any]) -> Dict[str, Any]:
        ver, _, cfg = self.store.get_active_config()
        allowed = set(cfg.get("governance", {}).get("allowed_agent_actions", list(ALLOWED_ACTIONS)))
        act = str(args.get("action_type", "")).upper()
        if act not in allowed:
            return {"error": f"Action '{act}' is blocked by governance.allowed_agent_actions ({sorted(allowed)})."}
        pid = self.store.create_proposal(
            action_type=act,
            title=args.get("title", act),
            reason=args.get("reason", ""),
            evidence_summary=args.get("evidence_summary", ""),
            target_params=args.get("target_params") or {},
            proposed_by=f"mlops-agent ({AGENT_MODEL})",
            config_version=ver,
        )
        return {
            "proposal_id": pid,
            "status": "PENDING",
            "config_version": ver,
            "note": "Queued in Human Approval Queue (mlops_action_proposals). A human must click Approve & Launch in the Control Panel UI.",
        }

    def _dispatch(self, name: str, args: Dict[str, Any]) -> Any:
        if name == "get_use_case_config":
            return self._tool_get_config()
        if name == "get_drift_summary":
            return self._tool_get_drift()
        if name == "get_ab_status":
            return self._tool_get_ab()
        if name == "get_model_versions":
            return self._tool_get_models()
        if name == "get_job_runs":
            return self._tool_get_job_runs(args.get("limit_per_job", 5))
        if name == "get_run_history":
            return self._tool_get_history()
        if name == "run_sql":
            q = _validate_ro_sql(args.get("query", ""))
            df = self.store.run_sql(q, row_limit=100)
            return {"columns": list(df.columns), "rows": df.to_dict(orient="records")}
        if name == "propose_action":
            return self._tool_propose_action(args)
        return {"error": f"Unknown tool: {name}"}

    def _chat(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        url = f"{self.w.config.host.rstrip('/')}/ai-gateway/mlflow/v1/chat/completions"
        headers = {
            **self.w.config.authenticate(),
            "Content-Type": "application/json",
            "Databricks-Ai-Gateway-Request-Tags": json.dumps({"application": "fraud-mlops-control-plane"}),
        }
        body = {"model": AGENT_MODEL, "messages": messages, "tools": TOOL_SPECS, "max_tokens": 1600, "temperature": 0.1}
        resp = requests.post(url, headers=headers, json=body, timeout=120)
        if resp.status_code != 200:
            raise RuntimeError(f"Model service HTTP {resp.status_code}: {resp.text[:350]}")
        return resp.json()["choices"][0]["message"]

    def system_prompt(self) -> str:
        return (
            "You are the **MLOps Control Plane Agent** for a real-time Indian banking fraud detection platform on Databricks.\n"
            f"Current time: {now_ist_str()} IST | Operator: {self.user}\n"
            f"Catalog/Schema: `{self.cat}.{self.sch}` (shared Unity Catalog, zero Git — metadata YAML stored in `mlops_use_case_config`).\n\n"
            "Your 3-environment architecture (same workspace, separate Unity Catalogs — zero Git):\n"
            "- `fraud_dev` (`@pit_challenger`): trained on 49-feature PIT data + analyst feedback (`fraud_case_dispositions.feedback_label`).\n"
            "- `fraud_staging` (`@staging_candidate`): pre-prod validation & Shadow A/B (`ab_test_summary` + `ab_test_realtime_logs`).\n"
            "- `fraud_prod` (`@champion`): serves 100% of live traffic (zero user impact); `@previous_champion` kept for rollback.\n"
            "- Promotion flow: `RETRAIN_CHALLENGER` (Job 2) -> `PROMOTE_TO_STAGING` (Job 3A) -> `PROMOTE_CHALLENGER` (Job 3B to Prod).\n"
            "- Drift monitoring: `data_drift_metrics` (NB17) & `model_drift_metrics` (NB18).\n"
            "- Promotion audit: `model_promotion_history` (NB20, backs up `@previous_champion`, auto-rollback on smoke test failure).\n"
            "- Control plane tables: `mlops_use_case_config`, `mlops_action_proposals`, `mlops_run_history`.\n\n"
            "STRICT GOVERNANCE RULES:\n"
            "1. ALWAYS gather live evidence using your tools before recommending any action — NEVER invent metrics or run IDs.\n"
            "2. You CANNOT execute jobs, change thresholds, promote, or rollback directly. When an action is warranted (or requested), call `propose_action` to enqueue a **PENDING** proposal for human approval.\n"
            "3. Keep responses concise, structured with markdown tables, and explicitly state the `config_version`, key metrics, and whether human approval is required."
        )

    def respond(self, history: List[Dict[str, Any]], user_msg: str) -> Tuple[str, List[Dict[str, Any]]]:
        messages: List[Dict[str, Any]] = [{"role": "system", "content": self.system_prompt()}]
        for m in history[-16:]:
            if m.get("role") in ("user", "assistant") and m.get("content"):
                messages.append({"role": m["role"], "content": m["content"]})
        messages.append({"role": "user", "content": user_msg})

        trace: List[Dict[str, Any]] = []
        for _ in range(MAX_STEPS):
            msg = self._chat(messages)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return (msg.get("content") or "").strip() or "(no response)", trace
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tool_calls})
            for tc in tool_calls:
                name = tc.get("function", {}).get("name", "")
                try:
                    args = json.loads(tc.get("function", {}).get("arguments") or "{}")
                except Exception:
                    args = {}
                t0 = time.perf_counter()
                try:
                    result = self._dispatch(name, args)
                    ok = True
                except Exception as e:
                    result = {"error": str(e)[:450]}
                    ok = False
                trace.append({"tool": name, "args": args, "ok": ok, "ms": round((time.perf_counter() - t0) * 1000)})
                messages.append({"role": "tool", "tool_call_id": tc.get("id"), "content": _trunc(result)})
        return "Reached step limit — please narrow the request.", trace
