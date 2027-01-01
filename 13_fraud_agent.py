# Databricks notebook source
# MAGIC %md
# MAGIC # Fraud Agent (Fraud Copilot) — 49 Features, FR001–FR015 Rules & Lakebase Memory
# MAGIC
# MAGIC Runs the exact same `FraudCopilot` agent embedded in the Streamlit chatbot (`frontend/fraud_agent.py`), updated for:
# MAGIC - All **7 new Unity Catalog tables** (`fraud_rule_config`, `fraud_rule_results`, `customer_velocity_features`, `beneficiary_risk_profiles`, `device_risk_profiles`, `ip_risk_profiles`, `real_time_fraud_predictions`).
# MAGIC - New investigation tools: `get_rule_config`, `get_transaction_explanation`, and `get_entity_risk`.
# MAGIC - Supports both `CUST00061` (new 5-digit IDs) and `CUST_0041` (legacy IDs).
# MAGIC

# COMMAND ----------

# MAGIC %pip install -q "psycopg[binary]>=3.1.0"
# MAGIC dbutils.library.restartPython()
# MAGIC

# COMMAND ----------

import os, sys
from databricks.sdk import WorkspaceClient

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")
dbutils.widgets.text("frontend_dir", "/Workspace/Users/akanksha.mhase@hoonartek.com/frontend", "Frontend dir")
dbutils.widgets.text("warehouse_id", "4f4896ff1b50df39", "SQL Warehouse ID")
FRONTEND_DIR = dbutils.widgets.get("frontend_dir").strip()
WAREHOUSE_ID = dbutils.widgets.get("warehouse_id").strip()

_fa_candidates = [FRONTEND_DIR]
try:
    _nb_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
    _nb_dir = os.path.dirname(_nb_path if _nb_path.startswith("/Workspace") else f"/Workspace{_nb_path}")
    _fa_candidates.extend([os.path.join(_nb_dir, "frontend"), _nb_dir, os.path.join(os.path.dirname(_nb_dir), "frontend")])
except Exception:
    pass
_fa_candidates.extend([os.path.join(os.getcwd(), "frontend"), os.getcwd()])
_fa_found = next((p for p in _fa_candidates if p and os.path.exists(os.path.join(p, "fraud_agent.py"))), None)
if _fa_found is None:
    raise FileNotFoundError(
        "Could not find fraud_agent.py. Upload frontend/fraud_agent.py next to this notebook or set frontend_dir widget. Searched: "
        + ", ".join(dict.fromkeys(str(p) for p in _fa_candidates if p))
    )
if _fa_found not in sys.path:
    sys.path.insert(0, _fa_found)
import fraud_agent as fa

w = WorkspaceClient()
USER = w.current_user.me().user_name
agent = fa.FraudCopilot(w, WAREHOUSE_ID, USER, score_fn=None, feed_fn=None)
print(f"Model: {fa.AGENT_MODEL} | Embeddings: {fa.EMBED_MODEL} | User: {USER}")


# COMMAND ----------

def chat(prompt: str, session_id: str = None) -> str:
    if session_id is None:
        session_id = agent.store.create_session(USER, prompt)
    history = agent.store.load_messages(USER, session_id)
    seq = len(history) + 1
    agent.store.add_message(USER, session_id, seq, "user", prompt)
    answer, trace = agent.respond(history, prompt, session_id)
    agent.store.add_message(USER, session_id, seq + 1, "assistant", answer, trace)
    if not any(t["tool"] in ("save_memory", "forget_memory") for t in trace):
        agent.record_investigations(prompt, trace, session_id)
        agent.auto_memorize(prompt, answer, session_id)
        agent.record_chat_summary(session_id)
    print("Tools used:", [t["tool"] for t in trace])
    print(answer)
    return session_id


# COMMAND ----------

sid = chat("Which fraud rules (FR001-FR015) are currently active and what are their weights?")


# COMMAND ----------

chat("Show the top 5 highest-risk transactions with triggered FR rules and explain why CUST00061 was flagged.", session_id=sid)


# COMMAND ----------

chat("Which beneficiaries look like potential mule accounts based on unique customer count and risk score?", session_id=sid)
