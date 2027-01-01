# Databricks notebook source
# MAGIC %md
# MAGIC # Fraud Agent: Lakebase Memory Setup
# MAGIC
# MAGIC Creates the Lakebase Postgres storage for the Fraud Copilot agent (the chatbot in the `fraud-detection` app and notebook `13_fraud_agent`), following the Databricks pattern for [self-managed agent memory on Lakebase](https://docs.databricks.com/aws/en/oltp/projects/state-management/):
# MAGIC
# MAGIC | Memory type | Table | What it holds |
# MAGIC | --- | --- | --- |
# MAGIC | Short-term (one conversation) | `fraud_agent.sessions`, `fraud_agent.messages` | One row per chat (thread) and every user / assistant turn with the agent's tool trace. Reloaded as history on each turn. |
# MAGIC | Long-term (across conversations) | `fraud_agent.memories` | Durable facts per user (name, watched customers, preferences), `Investigated CUST_...` notes and one `Chat on ...` summary per chat, with a 1024-dim `pgvector` embedding (`system.ai.gte-large-en`) for semantic search. |
# MAGIC
# MAGIC Target: project `fraud-detection-online-store`, branch `production`, database `workspace`. Login uses short-lived OAuth tokens (no passwords). The app's service principal gets its own Postgres OAuth role and only DML grants on `fraud_agent`. Idempotent: safe to re-run.

# COMMAND ----------

# DBTITLE 1,Install Postgres driver
# MAGIC %pip install -q "psycopg[binary]>=3.1.0"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Configuration and Lakebase connection helper
import psycopg
from psycopg import sql
from databricks.sdk import WorkspaceClient

spark.conf.set("spark.sql.session.timeZone", "Asia/Kolkata")

LAKEBASE_ENDPOINT = "projects/fraud-detection-online-store/branches/production/endpoints/primary"
LAKEBASE_DB = "workspace"
AGENT_SCHEMA = "fraud_agent"
APP_NAME = "fraud-app"
EMBED_DIM = 1024  # system.ai.gte-large-en

w = WorkspaceClient()
ME = w.current_user.me().user_name
APP_SP = w.apps.get(APP_NAME).service_principal_client_id  # Postgres role name of the app's service principal
PG_HOST = w.api_client.do("GET", f"/api/2.0/postgres/{LAKEBASE_ENDPOINT}")["status"]["hosts"]["host"]

def pg_connect(autocommit: bool = False):
    """Connect as the current user with a 1-hour Lakebase OAuth token (never a PAT)."""
    token = w.api_client.do("POST", "/api/2.0/postgres/credentials", body={"endpoint": LAKEBASE_ENDPOINT})["token"]
    return psycopg.connect(host=PG_HOST, dbname=LAKEBASE_DB, user=ME, password=token,
                           sslmode="require", connect_timeout=15, autocommit=autocommit)

print(f"Lakebase host : {PG_HOST}\nDatabase      : {LAKEBASE_DB}\nLogin role    : {ME}\nApp SP role   : {APP_SP}")

# COMMAND ----------

# DBTITLE 1,Create pgvector, schema and memory tables
DDL = [
    "CREATE EXTENSION IF NOT EXISTS vector",
    f"CREATE SCHEMA IF NOT EXISTS {AGENT_SCHEMA}",
    # Short-term memory: one row per chat session (thread)
    f"""CREATE TABLE IF NOT EXISTS {AGENT_SCHEMA}.sessions (
        session_id  TEXT PRIMARY KEY,
        user_email  TEXT NOT NULL,
        title       TEXT,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at  TIMESTAMPTZ NOT NULL DEFAULT now())""",
    # Short-term memory: every turn of every session, with the agent's tool calls
    f"""CREATE TABLE IF NOT EXISTS {AGENT_SCHEMA}.messages (
        session_id  TEXT NOT NULL REFERENCES {AGENT_SCHEMA}.sessions(session_id) ON DELETE CASCADE,
        msg_seq     INT  NOT NULL,
        user_email  TEXT NOT NULL,
        role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
        content     TEXT,
        tool_trace  JSONB NOT NULL DEFAULT '[]'::jsonb,
        created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (session_id, msg_seq))""",
    # Long-term memory: durable facts + chat summaries, searchable by meaning
    f"""CREATE TABLE IF NOT EXISTS {AGENT_SCHEMA}.memories (
        memory_id          TEXT PRIMARY KEY,
        user_email         TEXT NOT NULL,
        memory             TEXT NOT NULL,
        source_session_id  TEXT,
        embedding          vector({EMBED_DIM}),
        created_at         TIMESTAMPTZ NOT NULL DEFAULT now())""",
    f"CREATE INDEX IF NOT EXISTS sessions_user_updated_idx ON {AGENT_SCHEMA}.sessions (user_email, updated_at DESC)",
    f"CREATE INDEX IF NOT EXISTS messages_user_created_idx ON {AGENT_SCHEMA}.messages (user_email, created_at DESC)",
    f"CREATE INDEX IF NOT EXISTS memories_user_created_idx ON {AGENT_SCHEMA}.memories (user_email, created_at DESC)",
    f"CREATE INDEX IF NOT EXISTS memories_embedding_hnsw ON {AGENT_SCHEMA}.memories USING hnsw (embedding vector_cosine_ops)",
]

with pg_connect(autocommit=True) as conn:
    for stmt in DDL:
        conn.execute(stmt)
        print("OK:", " ".join(stmt.split())[:90])

# COMMAND ----------

# DBTITLE 1,Create the app service principal's Postgres role and grant access
# Databricks identities need an OAuth role created with databricks_create_role (not CREATE ROLE ... LOGIN).
with pg_connect(autocommit=True) as conn:
    conn.execute("CREATE EXTENSION IF NOT EXISTS databricks_auth")
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (APP_SP,)).fetchone()
    if not exists:
        conn.execute("SELECT databricks_create_role(%s, 'SERVICE_PRINCIPAL')", (APP_SP,))
        print(f"Created OAuth role for app service principal {APP_SP}")
    else:
        print(f"Role {APP_SP} already exists")

    role, schema = sql.Identifier(APP_SP), sql.Identifier(AGENT_SCHEMA)
    conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(LAKEBASE_DB), role))
    conn.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(schema, role))
    conn.execute(sql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA {} TO {}").format(schema, role))
    conn.execute(sql.SQL("ALTER DEFAULT PRIVILEGES IN SCHEMA {} GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {}").format(schema, role))
    print("Granted CONNECT, USAGE and SELECT/INSERT/UPDATE/DELETE on fraud_agent to the app")

# COMMAND ----------

# DBTITLE 1,Verify tables, grants and timezone
import pandas as pd

with pg_connect() as conn:
    conn.read_only = True
    cols = pd.DataFrame(conn.execute(
        "SELECT table_name, column_name, data_type FROM information_schema.columns "
        "WHERE table_schema = %s ORDER BY table_name, ordinal_position", (AGENT_SCHEMA,)).fetchall(),
        columns=["table", "column", "type"])
    grants = pd.DataFrame(conn.execute(
        "SELECT table_name, string_agg(privilege_type, ', ' ORDER BY privilege_type) FROM information_schema.role_table_grants "
        "WHERE table_schema = %s AND grantee = %s GROUP BY table_name", (AGENT_SCHEMA, APP_SP)).fetchall(),
        columns=["table", "app_privileges"])
    counts = {t: conn.execute(sql.SQL("SELECT count(*) FROM {}.{}").format(sql.Identifier(AGENT_SCHEMA), sql.Identifier(t))).fetchone()[0]
              for t in ("sessions", "messages", "memories")}
    tz = conn.execute("SHOW timezone").fetchone()[0]

display(cols)
display(grants)
print("Row counts:", counts, "| session timezone:", tz)
assert set(grants["table"]) == {"sessions", "messages", "memories"}, "app grants missing"