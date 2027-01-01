"""
Standalone Agentic MLOps Control Plane App (Separate from Fraud Analyst SOC App).

Implements the metadata-driven + agentic control plane architecture natively in Databricks (no Git):
- Versioned YAML config in Unity Catalog Volume + Delta (`mlops_use_case_config`)
- Tool-calling MLOps Agent (propose-only — strictly NEVER executes directly)
- Human Approval Queue (`mlops_action_proposals` -> Approve & Launch / Reject)
- Drift Monitoring, Shadow A/B (0-impact), and Promotion dashboards
- End-to-end Run Traceability (`mlops_run_history` + Lakeflow Jobs status)
"""

from __future__ import annotations

import html as html_lib
import json
import os
import sys
import uuid
from typing import Any, Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from mlops_agent import AGENT_MODEL, MLOpsControlAgent
from mlops_config_validator import (
    ALLOWED_ACTIONS,
    ControlPlaneStore,
    compute_config_version,
    load_local_default_yaml,
    now_ist_str,
    validate_config_yaml,
)

try:
    from databricks.sdk import WorkspaceClient
except Exception:
    WorkspaceClient = None

# ---------------------------------------------------------------------------
# Page Config & Dark Navy + Agentic Purple Theme
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Agentic MLOps Control Plane | Fraud Detection",
    page_icon="🎛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --cp-card: #0f2142;
        --cp-border: rgba(139, 92, 246, 0.28);
        --cp-blue-border: rgba(96, 165, 250, 0.24);
        --cp-text: #e6edf7;
        --cp-muted: #9fb0c8;
    }
    .stApp {
        background: radial-gradient(1000px 500px at 85% -10%, rgba(139, 92, 246, 0.16), transparent 60%),
                    radial-gradient(900px 460px at 10% -8%, rgba(59, 130, 246, 0.13), transparent 60%),
                    linear-gradient(180deg, #071225 0%, #050d1c 100%);
        color: var(--cp-text);
        font-family: "Inter", "Segoe UI", system-ui, sans-serif;
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { padding-top: 1.15rem; padding-bottom: 3rem; max-width: 1620px; }
    section[data-testid="stSidebar"] > div { background: linear-gradient(180deg, #0a1830 0%, #071225 100%); }
    section[data-testid="stSidebar"] { border-right: 1px solid var(--cp-blue-border); }
    .cp-banner {
        background: linear-gradient(135deg, #0d1f3f 0%, #172554 55%, #2e1065 100%);
        border: 1px solid var(--cp-border); border-radius: 16px;
        padding: 18px 22px; margin-bottom: 14px; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .cp-title { font-size: 1.55rem; font-weight: 780; color: #f8fafc; }
    .cp-sub { font-size: 0.84rem; color: #cbd5e1; margin-top: 3px; }
    .cp-pill {
        display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px; border-radius: 999px;
        font-size: 0.73rem; font-weight: 650; background: rgba(139, 92, 246, 0.18); color: #ede9fe;
        border: 1px solid rgba(167, 139, 250, 0.45); margin-left: 6px;
    }
    .cp-kpi {
        position: relative; overflow: hidden; height: 108px;
        background: linear-gradient(160deg, #10244c 0%, #0b1a35 100%);
        border: 1px solid var(--cp-blue-border); border-radius: 14px; padding: 13px 16px 12px 19px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
    }
    .cp-kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--kcol, #8b5cf6); }
    .cp-kpi-label { font-size: 0.70rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--cp-muted); font-weight: 650; }
    .cp-kpi-val { font-size: 1.70rem; font-weight: 780; color: var(--kvcol, #f8fafc); line-height: 1.18; margin-top: 4px; }
    .cp-kpi-sub { font-size: 0.73rem; color: var(--cp-muted); margin-top: 2px; }
    .cp-card {
        background: linear-gradient(160deg, #0f2142 0%, #0b1a35 100%);
        border: 1px solid var(--cp-blue-border); border-radius: 14px; padding: 14px 18px;
        margin-bottom: 10px; box-shadow: 0 6px 16px rgba(0, 0, 0, 0.25);
    }
    .cp-card.agent { border: 1px dashed rgba(167, 139, 250, 0.65); background: linear-gradient(160deg, #1e1b4b 0%, #0b1a35 100%); }
    .cp-badge { display: inline-flex; padding: 3px 10px; border-radius: 999px; font-size: 0.71rem; font-weight: 750; letter-spacing: 0.04em; }
    .b-pending { background: rgba(245, 158, 11, 0.2); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.55); }
    .b-ok { background: rgba(16, 185, 129, 0.2); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.55); }
    .b-fail { background: rgba(239, 68, 68, 0.2); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.55); }
    .b-purple { background: rgba(139, 92, 246, 0.22); color: #ddd6fe; border: 1px solid rgba(167, 139, 250, 0.55); }
    .stTabs [data-baseweb="tab-list"] { gap: 6px; background: rgba(11, 26, 53, 0.88); padding: 6px; border-radius: 12px; border: 1px solid var(--cp-border); }
    .stTabs [data-baseweb="tab"] { padding: 8px 15px; border-radius: 9px; color: #b6c4d9 !important; font-weight: 600; }
    .stTabs [aria-selected="true"] { background: linear-gradient(135deg, #7c3aed, #2563eb) !important; color: #fff !important; }
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


def esc(v: Any) -> str:
    return html_lib.escape("" if v is None else str(v))


def kpi_html(label: str, val: str, sub: str, color: str, val_color: str = "#f8fafc") -> str:
    return (
        f'<div class="cp-kpi" style="--kcol:{color};--kvcol:{val_color};">'
        f'<div class="cp-kpi-label">{esc(label)}</div>'
        f'<div class="cp-kpi-val">{esc(val)}</div>'
        f'<div class="cp-kpi-sub">{esc(sub)}</div></div>'
    )


def status_badge(status: str) -> str:
    u = str(status or "").upper()
    cls = "b-ok" if u in ("EXECUTED", "SUCCESS", "APPROVED", "ACTIVE", "STABLE", "CHALLENGER") else \
          "b-fail" if u in ("FAILED", "REJECTED", "CRITICAL", "ROLLED_BACK") else \
          "b-pending" if u in ("PENDING", "WARNING", "SUBMITTED") else "b-purple"
    return f'<span class="cp-badge {cls}">{esc(status)}</span>'


def current_operator() -> str:
    try:
        hdrs = st.context.headers
        for k in ("X-Forwarded-Email", "X-Forwarded-Preferred-Username", "X-Forwarded-User"):
            if hdrs.get(k):
                return str(hdrs.get(k))
    except Exception:
        pass
    return os.getenv("DEFAULT_OPERATOR", "mlops-operator@bank.demo")


def get_workspace_client(host: str = "", token: str = ""):
    if WorkspaceClient is None:
        return None
    try:
        from databricks.sdk.core import Config
        if host and token:
            return WorkspaceClient(config=Config(host=host, token=token, http_timeout_seconds=180))
        return WorkspaceClient(config=Config(http_timeout_seconds=180))
    except Exception:
        return None


def _demo_frames() -> Dict[str, pd.DataFrame]:
    ts = now_ist_str()
    rng = np.random.default_rng(11)
    bp = np.clip(rng.beta(1.2, 6.0, 50), 0.01, 0.99)
    cp = np.clip(bp + rng.normal(0.02, 0.05, 50), 0.01, 0.99)
    return {
        "data_drift": pd.DataFrame([
            {"run_id": "DDRIFT-DEMO", "run_ts": ts, "feature_name": "transaction_amount", "primary_metric_name": "PSI", "primary_metric_value": 0.25, "drift_status": "CRITICAL"},
            {"run_id": "DDRIFT-DEMO", "run_ts": ts, "feature_name": "beneficiary_risk_score", "primary_metric_name": "PSI", "primary_metric_value": 0.23, "drift_status": "CRITICAL"},
            {"run_id": "DDRIFT-DEMO", "run_ts": ts, "feature_name": "ip_reputation_risk_score", "primary_metric_name": "PSI", "primary_metric_value": 0.21, "drift_status": "CRITICAL"},
            {"run_id": "DDRIFT-DEMO", "run_ts": ts, "feature_name": "txn_count_5m", "primary_metric_name": "PSI", "primary_metric_value": 0.15, "drift_status": "WARNING"},
            {"run_id": "DDRIFT-DEMO", "run_ts": ts, "feature_name": "merchant_category_code", "primary_metric_name": "JS_DIVERGENCE", "primary_metric_value": 0.13, "drift_status": "WARNING"},
            {"run_id": "DDRIFT-DEMO", "run_ts": ts, "feature_name": "account_age_days", "primary_metric_name": "PSI", "primary_metric_value": 0.04, "drift_status": "STABLE"},
        ]),
        "model_drift": pd.DataFrame([
            {"run_id": "MDRIFT-DEMO", "run_ts": ts, "scope": "batch_oot", "metric_name": "pr_auc", "baseline_value": 0.88, "metric_value": 0.81, "delta_value": -0.07, "drift_status": "CRITICAL"},
            {"run_id": "MDRIFT-DEMO", "run_ts": ts, "scope": "batch_oot", "metric_name": "roc_auc", "baseline_value": 0.96, "metric_value": 0.92, "delta_value": -0.04, "drift_status": "WARNING"},
            {"run_id": "MDRIFT-DEMO", "run_ts": ts, "scope": "batch_oot", "metric_name": "recall", "baseline_value": 0.84, "metric_value": 0.77, "delta_value": -0.07, "drift_status": "CRITICAL"},
            {"run_id": "MDRIFT-DEMO", "run_ts": ts, "scope": "batch_oot", "metric_name": "precision", "baseline_value": 0.79, "metric_value": 0.76, "delta_value": -0.03, "drift_status": "WARNING"},
            {"run_id": "MDRIFT-DEMO", "run_ts": ts, "scope": "batch_oot", "metric_name": "f1", "baseline_value": 0.81, "metric_value": 0.765, "delta_value": -0.045, "drift_status": "WARNING"},
            {"run_id": "MDRIFT-DEMO", "run_ts": ts, "scope": "batch_oot", "metric_name": "score_psi", "baseline_value": 0.0, "metric_value": 0.22, "delta_value": 0.22, "drift_status": "CRITICAL"},
        ]),
        "ab_summary": pd.DataFrame([{
            "ab_run_id": "AB-DEMO-01", "eval_ts": ts, "champion_version": "2", "challenger_version": "3",
            "champ_pr_auc": 0.812, "chall_pr_auc": 0.874, "delta_pr_auc": 0.062,
            "delta_pr_auc_ci95_lo": 0.029, "delta_pr_auc_ci95_hi": 0.095,
            "champ_roc_auc": 0.924, "chall_roc_auc": 0.959,
            "champ_recall": 0.771, "chall_recall": 0.848,
            "champ_precision": 0.758, "chall_precision": 0.794,
            "champ_f1": 0.764, "chall_f1": 0.820,
            "mcnemar_p_value": 0.0031, "shadow_samples": 120,
            "shadow_error_rate": 0.0, "shadow_latency_ratio": 1.05,
            "shadow_agreement_rate": 0.93, "challenger_wins": True, "verdict_reason": "ALL_GATES_PASSED",
        }]),
        "shadow_logs": pd.DataFrame({
            "transaction_id": [f"SH-{i:04d}" for i in range(50)],
            "champion_prob": np.round(bp, 4),
            "challenger_prob": np.round(cp, 4),
            "agreement": (np.abs(bp - cp) < 0.15).astype(int),
        }),
        "proposals": pd.DataFrame([{
            "proposal_id": "PROP-DEMO01", "created_at": ts, "proposed_by": f"mlops-agent ({AGENT_MODEL})",
            "action_type": "RETRAIN_CHALLENGER", "title": "Retrain Challenger after 3 critical drift features",
            "reason": "transaction_amount, beneficiary_risk_score & ip_reputation_risk_score breached PSI >= 0.20 and PR-AUC dropped by 0.07.",
            "evidence_summary": "DDRIFT-DEMO (3 critical), MDRIFT-DEMO (score_psi=0.22, pr_auc=-0.07)",
            "target_params_json": json.dumps({"include_feedback_labels": "true"}),
            "config_version": compute_config_version(load_local_default_yaml())[0],
            "status": "PENDING", "approved_by": "", "approved_at": "", "approval_note": "",
            "executed_job_id": "", "executed_run_id": "", "execution_error": "",
        }]),
        "history": pd.DataFrame([{
            "trace_id": "TRACE-DEMO01", "started_at": ts, "triggered_by": "mlops-lead@bank.demo",
            "trigger_source": "agent_proposal_approved", "proposal_id": "PROP-INIT",
            "action_type": "RUN_DRIFT_CHECK", "config_version": compute_config_version(load_local_default_yaml())[0],
            "job_name": "Fraud MLOps - 1. Drift & Health Monitor", "job_id": "101", "job_run_id": "5501",
            "ab_run_id": "", "promo_id": "", "model_version": "2", "status": "SUCCESS", "notes": "Daily scheduled check",
        }]),
    }


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.session_state.setdefault("cp_chat", [])
st.session_state.setdefault("cp_demo_proposals", None)

with st.sidebar:
    st.header("🎛️ Control Plane Settings")
    running_in_apps = bool(os.getenv("DATABRICKS_APP_NAME") or os.getenv("DATABRICKS_HOST"))
    mode = st.radio(
        "Backend Mode",
        ["Local Preview Mode (No Databricks)", "Live Databricks Control Plane"],
        index=1 if running_in_apps else 0,
    )
    catalog = st.text_input("Prod / Control Catalog", value=os.getenv("MLOPS_CATALOG", "fraud_prod"))
    schema = st.text_input("Schema", value=os.getenv("MLOPS_SCHEMA", "default"))
    volume_name = st.text_input("Config UC Volume", value=os.getenv("MLOPS_CONFIG_VOLUME", "mlops_config"))
    warehouse_id = os.getenv("DATABRICKS_WAREHOUSE_ID", "")
    db_host = os.getenv("DATABRICKS_HOST", "")
    db_token = os.getenv("DATABRICKS_TOKEN", "")
    if mode == "Live Databricks Control Plane":
        with st.expander("Optional Auth / Warehouse", expanded=False):
            warehouse_id = st.text_input("SQL Warehouse ID", value=warehouse_id)
            db_host = st.text_input("Workspace URL", value=db_host)
            db_token = st.text_input("PAT Token", value=db_token, type="password")

    is_live = mode == "Live Databricks Control Plane"
    operator = current_operator()
    st.caption(f"Operator: `{operator}`")
    st.caption(f"Agent LLM: `{AGENT_MODEL}`")
    st.divider()
    st.markdown("**Safety Guarantee**\n- No Git required (YAML in UC Volume + Delta)\n- Agent is **propose-only**\n- Human approval required before any job launch or rollback\n- Prod serves **100% `@champion`** (0 user impact)")

# Initialize backend store or demo frames
w = get_workspace_client(db_host, db_token) if is_live else None
store = ControlPlaneStore(w, warehouse_id, catalog, schema, volume_name) if (is_live and w is not None and warehouse_id) else None
demo = _demo_frames()
if st.session_state.cp_demo_proposals is None:
    st.session_state.cp_demo_proposals = demo["proposals"].copy()

# Load active config
if store is not None:
    active_cfg_ver, active_yaml, active_cfg = store.get_active_config()
else:
    active_yaml = load_local_default_yaml()
    active_cfg_ver, _ = compute_config_version(active_yaml)
    active_cfg = yaml.safe_load(active_yaml) if active_yaml else {}

# Load live summary tables (graceful fallback if empty)
def _safe_sql(sql: str, fallback: pd.DataFrame) -> Tuple[pd.DataFrame, bool]:
    if store is None:
        return fallback, True
    try:
        df = store.run_sql(sql, row_limit=200)
        return df, False
    except Exception:
        return pd.DataFrame(), False

ddf, ddf_demo = _safe_sql(f"SELECT * FROM {catalog}.{schema}.data_drift_metrics ORDER BY run_ts DESC LIMIT 200", demo["data_drift"])
mdf, mdf_demo = _safe_sql(f"SELECT * FROM {catalog}.{schema}.model_drift_metrics ORDER BY run_ts DESC LIMIT 200", demo["model_drift"])
abdf, ab_demo = _safe_sql(f"SELECT * FROM {catalog}.{schema}.ab_test_summary ORDER BY eval_ts DESC LIMIT 30", demo["ab_summary"])
shdf, sh_demo = _safe_sql(f"SELECT * FROM {catalog}.{schema}.ab_test_realtime_logs ORDER BY ts_ist DESC LIMIT 200", demo["shadow_logs"])
propdf, prop_demo = _safe_sql(f"SELECT * FROM {catalog}.{schema}.mlops_action_proposals ORDER BY created_at DESC LIMIT 50", st.session_state.cp_demo_proposals)
histdf, hist_demo = _safe_sql(f"SELECT * FROM {catalog}.{schema}.mlops_run_history ORDER BY started_at DESC LIMIT 50", demo["history"])

# ---------------------------------------------------------------------------
# Header Banner & KPI Row
# ---------------------------------------------------------------------------
mode_lbl = "LIVE DATABRICKS" if is_live else "PREVIEW MODE"
st.markdown(
    f'<div class="cp-banner">'
    f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">'
    f'<div><div class="cp-title">🎛️ Agentic MLOps Control Plane</div>'
    f'<div class="cp-sub">Metadata-Driven YAML (UC Volume) · Tool-Calling MLOps Agent · Human Approval Gate · Shadow A/B · Lakeflow Jobs (No Git)</div></div>'
    f'<div><span class="cp-pill">{esc(mode_lbl)}</span>'
    f'<span class="cp-pill">fraud_dev → fraud_staging → fraud_prod</span>'
    f'<span class="cp-pill">Config {esc(active_cfg_ver)}</span></div></div></div>',
    unsafe_allow_html=True,
)

crit_n = int((ddf["drift_status"].astype(str) == "CRITICAL").sum()) if (not ddf.empty and "drift_status" in ddf.columns) else 0
dd_status = "CRITICAL" if crit_n >= 3 else "WARNING" if crit_n > 0 else "STABLE"
dd_col = "#ef4444" if dd_status == "CRITICAL" else "#f59e0b" if dd_status == "WARNING" else "#10b981"
pending_n = int((propdf["status"].astype(str) == "PENDING").sum()) if (not propdf.empty and "status" in propdf.columns) else 0
ab_latest = abdf.iloc[0] if not abdf.empty else None
ab_win = "CHALLENGER" if (ab_latest is not None and str(ab_latest.get("challenger_wins", "")).lower() in ("true", "1")) else "CHAMPION" if ab_latest is not None else "PENDING"
champ_v = str(ab_latest.get("champion_version", "-")) if ab_latest is not None else "-"

k1, k2, k3, k4, k5 = st.columns(5, gap="small")
k1.markdown(kpi_html("Active Config", active_cfg_ver, f"{catalog}.{schema}", "#8b5cf6"), unsafe_allow_html=True)
k2.markdown(kpi_html("Data Drift", dd_status, f"{crit_n} critical feature(s)", dd_col, dd_col), unsafe_allow_html=True)
k3.markdown(kpi_html("A/B Verdict", ab_win, f"ΔPR-AUC {float(ab_latest.get('delta_pr_auc', 0)):+.3f}" if ab_latest is not None else "No run yet", "#10b981" if ab_win == "CHALLENGER" else "#3b82f6"), unsafe_allow_html=True)
k4.markdown(kpi_html("Pending Approvals", str(pending_n), "Human gate queue", "#f59e0b" if pending_n else "#10b981", "#fcd34d" if pending_n else "#6ee7b7"), unsafe_allow_html=True)
k5.markdown(kpi_html("Prod Champion", f"v{champ_v}", "100% live traffic", "#38bdf8"), unsafe_allow_html=True)

st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 5 Control Plane Tabs
# ---------------------------------------------------------------------------
t_agent, t_approve, t_yaml, t_mon, t_trace = st.tabs([
    "🤖 MLOps Agent (Propose-Only)",
    f"✅ Approval Queue ({pending_n})",
    "📄 Config YAML (No Git)",
    "📊 Drift & Shadow A/B",
    "🧾 Run Traceability & Jobs",
])

# --- TAB 1: MLOps Control Plane Agent ---
with t_agent:
    st.markdown(
        '<div class="cp-card agent">'
        '<b>Phase 2 · MLOps Control Plane Agent</b> (separate from the Fraud Analyst chatbot) — '
        'reviews drift alerts, YAML thresholds, Shadow A/B verdicts, model versions & Lakeflow Job runs, '
        'and submits <b>PENDING proposals</b> to the Approval Queue. <i>It never executes production changes directly.</i>'
        '</div>',
        unsafe_allow_html=True,
    )
    qc1, qc2, qc3, qc4 = st.columns(4)
    quick_prompt = None
    if qc1.button("🔍 Check drift & recommend action", use_container_width=True):
        quick_prompt = "Check the latest data drift and model drift status. If drift breached thresholds, propose the right action."
    if qc2.button("⚖️ Compare Champion vs Challenger", use_container_width=True):
        quick_prompt = "Compare Champion vs Challenger from the latest A/B summary and shadow logs. Should we promote Challenger?"
    if qc3.button("🚀 Propose Retrain Challenger", use_container_width=True):
        quick_prompt = "Review the current status and propose RETRAIN_CHALLENGER with evidence from drift metrics."
    if qc4.button("🔄 Inspect Jobs & Model Aliases", use_container_width=True):
        quick_prompt = "List all UC model aliases (@champion, @pit_challenger, @previous_champion) and recent Lakeflow Job run statuses."

    chat_box = st.container(height=360)
    with chat_box:
        if not st.session_state.cp_chat:
            with st.chat_message("assistant", avatar="🎛️"):
                st.markdown(
                    "I'm your **MLOps Control Plane Agent**. I monitor your fraud model lifecycle and **propose** actions "
                    "into the **Human Approval Queue** (`mlops_action_proposals`). Ask a question or use a quick action above!"
                )
        for m in st.session_state.cp_chat:
            with st.chat_message(m["role"], avatar="🎛️" if m["role"] == "assistant" else "🧑"):
                st.markdown(m["content"])
                if m.get("trace"):
                    with st.expander(f"Tool trace ({len(m['trace'])} step(s))", expanded=False):
                        for tr in m["trace"]:
                            st.markdown(f"- **{tr['tool']}** · `{'ok' if tr['ok'] else 'error'}` · `{tr['ms']} ms`")

    user_q = st.chat_input("Ask MLOps Agent (e.g. 'Should we retrain or promote Challenger?')") or quick_prompt
    if user_q:
        st.session_state.cp_chat.append({"role": "user", "content": user_q, "trace": []})
        with st.spinner("MLOps Agent inspecting telemetry..."):
            if store is not None:
                try:
                    agent = MLOpsControlAgent(store, operator)
                    ans, tr = agent.respond(st.session_state.cp_chat[:-1], user_q)
                except Exception as e:
                    ans, tr = f"Error calling MLOps Agent: `{str(e)[:300]}`", []
            else:
                ans = (
                    f"**[Preview Mode]** Based on `DDRIFT-DEMO` (3 critical features: `transaction_amount`, "
                    f"`beneficiary_risk_score`, `ip_reputation_risk_score` all `PSI >= 0.21`) and `MDRIFT-DEMO` "
                    f"(`PR-AUC -0.07`, `score_psi = 0.22`), I recommend **retraining Challenger with feedback labels** "
                    f"using config `{active_cfg_ver}`.\n\n"
                    "Switch to **Live Databricks Control Plane** mode to query live Unity Catalog tables and enqueue real proposals."
                )
                tr = [{"tool": "get_drift_summary (preview)", "ok": True, "ms": 12}]
        st.session_state.cp_chat.append({"role": "assistant", "content": ans, "trace": tr})
        st.rerun()

# --- TAB 2: Human Approval Queue ---
with t_approve:
    st.subheader("Human-in-the-Loop Action Approval Queue")
    with st.expander("➕ Manually Queue an Action Proposal", expanded=False):
        mc1, mc2 = st.columns([1.2, 2.2])
        m_act = mc1.selectbox("Action Type", sorted(ALLOWED_ACTIONS))
        m_title = mc2.text_input("Proposal Title", value=f"Manual {m_act}")
        m_reason = st.text_area("Reason / Justification", placeholder="e.g., Observed spike in mule-account alerts after festival weekend.")
        m_params = st.text_input("Target Params (JSON)", value="{}")
        if st.button("Queue Proposal (PENDING)", type="primary"):
            try:
                p_dict = json.loads(m_params or "{}")
                if store is not None:
                    pid = store.create_proposal(m_act, m_title, m_reason, "Manual submission via Control Panel", p_dict, operator, active_cfg_ver)
                    st.success(f"Queued `{pid}` as `PENDING`.")
                    st.rerun()
                else:
                    pid = f"PROP-P{uuid.uuid4().hex[:6].upper()}"
                    new_r = pd.DataFrame([{
                        "proposal_id": pid, "created_at": now_ist_str(), "proposed_by": operator,
                        "action_type": m_act, "title": m_title, "reason": m_reason, "evidence_summary": "Preview manual entry",
                        "target_params_json": json.dumps(p_dict), "config_version": active_cfg_ver,
                        "status": "PENDING", "approved_by": "", "approved_at": "", "approval_note": "",
                        "executed_job_id": "", "executed_run_id": "", "execution_error": "",
                    }])
                    st.session_state.cp_demo_proposals = pd.concat([new_r, st.session_state.cp_demo_proposals], ignore_index=True)
                    st.success(f"[Preview] Queued `{pid}` as `PENDING`.")
                    st.rerun()
            except Exception as e:
                st.error(f"Could not queue proposal: {e}")

    if propdf.empty:
        st.info("No action proposals yet. Ask the **MLOps Agent** to check drift or queue one manually above.")
    else:
        for idx, row in propdf.iterrows():
            r = row.to_dict()
            pid = str(r.get("proposal_id", ""))
            st_lbl = str(r.get("status", "PENDING"))
            st.markdown(
                f'<div class="cp-card">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">'
                f'<div><b>{esc(pid)}</b> · <code>{esc(r.get("action_type", ""))}</code> · {esc(r.get("title", ""))}'
                f'<div style="font-size:.78rem;color:#9fb0c8;margin-top:3px;">Proposed by <code>{esc(r.get("proposed_by", ""))}</code> · Config <code>{esc(r.get("config_version", ""))}</code> · {esc(r.get("created_at", ""))}</div></div>'
                f'<div>{status_badge(st_lbl)}</div></div>'
                f'<div style="font-size:.84rem;color:#dbe7f7;margin-top:7px;"><b>Reason:</b> {esc(r.get("reason", ""))}</div>'
                f'<div style="font-size:.80rem;color:#9fb0c8;margin-top:3px;"><b>Evidence:</b> {esc(r.get("evidence_summary", ""))}</div>'
                f'<div style="font-size:.76rem;color:#a5b4fc;margin-top:3px;"><b>Params:</b> <code>{esc(r.get("target_params_json", "{}"))}</code></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if st_lbl == "PENDING":
                ac1, ac2, ac3 = st.columns([2.5, 1.0, 1.0])
                note = ac1.text_input("Approval / rejection note", key=f"note_{pid}", placeholder="Optional reviewer comment")
                if ac2.button("✅ Approve & Launch", key=f"app_{pid}", type="primary", use_container_width=True):
                    if store is not None:
                        try:
                            res = store.approve_and_execute(r, operator, note)
                            st.success(f"Executed `{pid}` → {res['message']} (trace `{res['trace_id']}`)")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Execution failed: {e}")
                    else:
                        mask = st.session_state.cp_demo_proposals["proposal_id"] == pid
                        st.session_state.cp_demo_proposals.loc[mask, ["status", "approved_by", "approved_at", "approval_note"]] = ["EXECUTED", operator, now_ist_str(), note or "Preview approval"]
                        st.success(f"[Preview] Approved `{pid}` by `{operator}`.")
                        st.rerun()
                if ac3.button("❌ Reject", key=f"rej_{pid}", use_container_width=True):
                    if store is not None:
                        store.reject_proposal(pid, operator, note)
                    else:
                        mask = st.session_state.cp_demo_proposals["proposal_id"] == pid
                        st.session_state.cp_demo_proposals.loc[mask, ["status", "approved_by", "approved_at", "approval_note"]] = ["REJECTED", operator, now_ist_str(), note or "Preview rejection"]
                    st.warning(f"Rejected `{pid}`.")
                    st.rerun()
            elif r.get("execution_error"):
                st.error(f"Execution error: {r['execution_error']}")

# --- TAB 3: Metadata YAML Config (No Git) ---
with t_yaml:
    st.subheader("Versioned Use-Case Config (`fraud_detection.yaml` in UC Volume + Delta)")
    st.caption("Replaces Git-based YAML. Every validated save creates an immutable SHA-256 `config_version` and snapshots it to Unity Catalog.")
    edited_yaml = st.text_area("Active YAML Configuration", value=active_yaml, height=430, key="yaml_editor")
    chg_note = st.text_input("Change Note", placeholder="e.g., Tightened min_pr_auc_gain from 0.005 to 0.01 after Q4 review.")
    yc1, yc2, yc3 = st.columns([1.2, 1.4, 2.4])
    if yc1.button("🧪 Validate YAML", use_container_width=True):
        ok, errs, _ = validate_config_yaml(edited_yaml)
        if ok:
            ver_p, _ = compute_config_version(edited_yaml)
            st.success(f"✓ Schema valid! Computed version: `{ver_p}`")
        else:
            st.error("Validation errors:\n- " + "\n- ".join(errs))
    if yc2.button("💾 Save New ACTIVE Version", type="primary", use_container_width=True):
        if store is None:
            ok, errs, _ = validate_config_yaml(edited_yaml)
            if ok:
                st.success(f"[Preview] Validated! Switch to Live Mode to persist to `{catalog}.{schema}.mlops_use_case_config`.")
            else:
                st.error("Validation errors:\n- " + "\n- ".join(errs))
        else:
            try:
                new_ver, _ = store.save_config_version(edited_yaml, operator, chg_note)
                st.success(f"Saved new ACTIVE config version `{new_ver}` to UC Volume & Delta!")
                st.rerun()
            except Exception as e:
                st.error(str(e))
    if store is not None:
        try:
            ver_df = store.list_config_versions(15)
            if not ver_df.empty:
                st.markdown("**Config Version History**")
                st.dataframe(ver_df, use_container_width=True, hide_index=True)
        except Exception:
            st.caption("Run `16_mlops_control_plane_setup` to initialize `mlops_use_case_config`.")

# --- TAB 4: Drift & Shadow A/B Charts ---
with t_mon:
    if ddf_demo or mdf_demo or ab_demo:
        st.warning("Showing preview charts. Switch to **Live Databricks Control Plane** after running `NB17`–`NB20`.")
    mc1, mc2 = st.columns(2, gap="medium")
    with mc1:
        if not ddf.empty:
            dp = ddf.copy()
            dp["primary_metric_value"] = pd.to_numeric(dp["primary_metric_value"], errors="coerce").fillna(0.0)
            latest_dr = dp.iloc[0]["run_id"]
            dp = dp[dp["run_id"] == latest_dr].head(12)
            ch = alt.Chart(dp).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("primary_metric_value:Q", title="PSI / JS Score"),
                y=alt.Y("feature_name:N", sort="-x", title="Feature"),
                color=alt.Color("drift_status:N", scale=alt.Scale(domain=["CRITICAL", "WARNING", "STABLE"], range=["#ef4444", "#f59e0b", "#10b981"])),
                tooltip=["feature_name", "primary_metric_value", "drift_status"],
            ).properties(height=270, title="Data Drift (Top Features)")
            st.altair_chart(ch + alt.Chart(pd.DataFrame({"x": [0.10]})).mark_rule(color="#f59e0b", strokeDash=[4, 4]).encode(x="x:Q") + alt.Chart(pd.DataFrame({"x": [0.20]})).mark_rule(color="#ef4444", strokeDash=[4, 4]).encode(x="x:Q"), use_container_width=True)
        else:
            st.caption("No data drift rows yet.")
    with mc2:
        if not mdf.empty:
            mp = mdf.copy()
            mp["metric_value"] = pd.to_numeric(mp["metric_value"], errors="coerce")
            mp["baseline_value"] = pd.to_numeric(mp["baseline_value"], errors="coerce")
            perf = mp[mp["metric_name"].isin(["pr_auc", "roc_auc", "recall", "precision", "f1"]) & mp["baseline_value"].notna()]
            if not perf.empty:
                lp = pd.melt(perf[["metric_name", "baseline_value", "metric_value"]], id_vars=["metric_name"], var_name="Window", value_name="Score")
                lp["Window"] = lp["Window"].map({"baseline_value": "Baseline", "metric_value": "Current"})
                st.altair_chart(alt.Chart(lp).mark_bar(cornerRadiusEnd=3).encode(
                    x="metric_name:N", xOffset="Window:N", y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("Window:N", scale=alt.Scale(domain=["Baseline", "Current"], range=["#3b82f6", "#f59e0b"])),
                    tooltip=["metric_name", "Window", "Score"],
                ).properties(height=270, title="Model Drift (Baseline vs Current)"), use_container_width=True)
        else:
            st.caption("No model drift rows yet.")

    if ab_latest is not None:
        ac_l, ac_r = st.columns(2, gap="medium")
        with ac_l:
            cmp = []
            for lbl, ck, chk in [("PR-AUC", "champ_pr_auc", "chall_pr_auc"), ("ROC-AUC", "champ_roc_auc", "chall_roc_auc"), ("Recall", "champ_recall", "chall_recall"), ("Precision", "champ_precision", "chall_precision"), ("F1", "champ_f1", "chall_f1")]:
                cmp.append({"Metric": lbl, "Model": "Champion", "Score": float(ab_latest.get(ck, 0))})
                cmp.append({"Metric": lbl, "Model": "Challenger", "Score": float(ab_latest.get(chk, 0))})
            st.altair_chart(alt.Chart(pd.DataFrame(cmp)).mark_bar(cornerRadiusEnd=3).encode(
                x="Metric:N", xOffset="Model:N", y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Model:N", scale=alt.Scale(domain=["Champion", "Challenger"], range=["#3b82f6", "#10b981"])),
                tooltip=["Metric", "Model", "Score"],
            ).properties(height=260, title="Champion vs Challenger (Batch OOT)"), use_container_width=True)
        with ac_r:
            if not shdf.empty:
                sp = shdf.copy()
                sp["champion_prob"] = pd.to_numeric(sp["champion_prob"], errors="coerce").fillna(0)
                sp["challenger_prob"] = pd.to_numeric(sp["challenger_prob"], errors="coerce").fillna(0)
                sc = alt.Chart(sp).mark_circle(size=65, opacity=0.8).encode(
                    x=alt.X("champion_prob:Q", scale=alt.Scale(domain=[0, 1]), title="Champion P(fraud)"),
                    y=alt.Y("challenger_prob:Q", scale=alt.Scale(domain=[0, 1]), title="Challenger P(fraud)"),
                    color=alt.Color("agreement:N", scale=alt.Scale(domain=[1, 0], range=["#10b981", "#f59e0b"])),
                ).properties(height=260, title="Shadow A/B RT Probabilities (0-Impact)")
                st.altair_chart(sc + alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color="#64748b", strokeDash=[4, 4]).encode(x="x:Q", y="y:Q"), use_container_width=True)

# --- TAB 5: Run Traceability & Lakeflow Jobs ---
with t_trace:
    st.subheader("Live Lakeflow Job Status")
    if store is not None:
        jobs_cfg = active_cfg.get("jobs", {})
        j_rows = []
        for k, jn in jobs_cfg.items():
            try:
                jid = store.find_job_id(jn)
                if jid:
                    runs = list(w.jobs.list_runs(job_id=jid, limit=1))
                    r0 = runs[0] if runs else None
                    j_rows.append({"Role": k, "Job Name": jn, "Job ID": jid, "Last Run ID": getattr(r0, "run_id", "-"), "Result": str(getattr(getattr(r0, "state", None), "result_state", "NO_RUNS"))})
                else:
                    j_rows.append({"Role": k, "Job Name": jn, "Job ID": "NOT CREATED", "Last Run ID": "-", "Result": "Run NB21"})
            except Exception as e:
                j_rows.append({"Role": k, "Job Name": jn, "Job ID": "ERR", "Last Run ID": "-", "Result": str(e)[:80]})
        st.dataframe(pd.DataFrame(j_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("Connect to **Live Databricks Control Plane** to view real-time Lakeflow Job runs.")

    st.subheader("End-to-End Traceability (`mlops_run_history`)")
    if not histdf.empty:
        st.dataframe(histdf, use_container_width=True, hide_index=True)
    else:
        st.caption("No traceability entries yet — approve a proposal or run a job to populate.")
