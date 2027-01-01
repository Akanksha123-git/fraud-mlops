"""
Shared YAML Config Loader for Databricks Notebooks (17-21).

Replaces hardcoded widgets/Git YAML with metadata-driven configs stored in Unity Catalog:
1. Exact pinned `config_version` from `mlops_use_case_config` (when passed by Control Panel / Job)
2. Latest `ACTIVE` row from `mlops_use_case_config`
3. Fallback YAML file path (UC Volume `/Volumes/.../fraud_detection.yaml` or workspace `config/fraud_detection.yaml`)
4. Empty dict (caller keeps widget defaults)

Safe to reuse across any ML use case (Fraud, Churn, Credit Risk, etc.) — just point
`config_table` at that use case's config table!
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import yaml


def _discover_notebook_config_dir(dbutils_obj=None) -> List[str]:
    dirs: List[str] = []
    if dbutils_obj is not None:
        try:
            nb_path = dbutils_obj.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
            nb_dir = os.path.dirname(nb_path if nb_path.startswith("/Workspace") else f"/Workspace{nb_path}")
            dirs.extend([
                os.path.join(nb_dir, "config"),
                nb_dir,
                os.path.join(os.path.dirname(nb_dir), "config"),
            ])
        except Exception:
            pass
    dirs.extend([os.path.join(os.getcwd(), "config"), os.getcwd(), os.path.dirname(os.getcwd())])
    return [d for d in dict.fromkeys(dirs) if d]


def load_yaml_config(
    spark=None,
    config_table: str = "",
    config_version: str = "ACTIVE",
    fallback_yaml_paths: Optional[List[str]] = None,
    dbutils_obj=None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Load and parse metadata-driven YAML config.
    Returns (resolved_config_version, parsed_dict).
    """
    ver_req = str(config_version or "ACTIVE").strip()
    is_pinned = ver_req and ver_req.upper() not in ("ACTIVE", "MANUAL", "WORKFLOW-AUTO", "LATEST")

    # 1 & 2. Try Unity Catalog Delta config table
    if spark is not None and config_table:
        try:
            if spark.catalog.tableExists(config_table):
                if is_pinned:
                    safe_ver = ver_req.replace("'", "''")
                    df = spark.sql(
                        f"SELECT config_version, yaml_content FROM {config_table} "
                        f"WHERE config_version = '{safe_ver}' ORDER BY created_at DESC LIMIT 1"
                    )
                else:
                    df = spark.sql(
                        f"SELECT config_version, yaml_content FROM {config_table} "
                        "WHERE status = 'ACTIVE' ORDER BY created_at DESC LIMIT 1"
                    )
                rows = df.collect()
                if rows:
                    resolved_ver = str(rows[0]["config_version"])
                    parsed = yaml.safe_load(str(rows[0]["yaml_content"])) or {}
                    if isinstance(parsed, dict):
                        return resolved_ver, parsed
        except Exception as e:
            print(f"ℹ️ Could not read config table '{config_table}': {e}")

    # 3. Fallback to UC Volume or Workspace YAML file
    candidates = list(fallback_yaml_paths or [])
    for d in _discover_notebook_config_dir(dbutils_obj):
        candidates.append(os.path.join(d, "fraud_detection.yaml"))
    for p in dict.fromkeys(candidates):
        if p and os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as fh:
                    parsed = yaml.safe_load(fh.read()) or {}
                if isinstance(parsed, dict):
                    return f"file:{os.path.basename(p)}", parsed
            except Exception as e:
                print(f"ℹ️ Could not read fallback YAML '{p}': {e}")

    # 4. Graceful fallback to caller's widget defaults
    return "widget-defaults", {}


def cfg_get(cfg: Dict[str, Any], dotted_path: str, default: Any) -> Any:
    """Safely read nested YAML key like 'drift_thresholds.psi_crit' with default fallback."""
    cur: Any = cfg
    for part in dotted_path.split("."):
        if isinstance(cur, dict) and part in cur and cur[part] is not None:
            cur = cur[part]
        else:
            return default
    return cur
