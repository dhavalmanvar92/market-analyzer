from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import pandas as pd
import requests

from src.time_utils import now_ist


DATA_DIR = Path("data")


def _get_gist_config() -> tuple[str, str]:
    load_dotenv(override=False)
    token = os.getenv("GITHUB_TOKEN", "").strip()
    gist_id = os.getenv("GIST_ID", "").strip()
    if not token or not gist_id:
        try:
            import streamlit as st

            token = token or str(st.secrets.get("GITHUB_TOKEN", "")).strip()
            gist_id = gist_id or str(st.secrets.get("GIST_ID", "")).strip()
        except Exception:
            pass
    return token, gist_id


def is_cloud_sync_enabled() -> bool:
    token, gist_id = _get_gist_config()
    return bool(token and gist_id)


def _fetch_gist_files(token: str, gist_id: str) -> dict[str, str]:
    try:
        r = requests.get(
            f"https://api.github.com/gists/{gist_id}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            timeout=6,
        )
        if r.status_code == 200:
            files = r.json().get("files", {})
            return {fn: meta.get("content", "") for fn, meta in files.items() if isinstance(meta, dict)}
    except Exception:
        pass
    return {}


def _patch_gist_file(token: str, gist_id: str, filename: str, content: str) -> bool:
    try:
        r = requests.patch(
            f"https://api.github.com/gists/{gist_id}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            json={"files": {filename: {"content": content}}},
            timeout=6,
        )
        return r.status_code == 200
    except Exception:
        return False


def _session_cache_dict() -> dict[str, Any] | None:
    try:
        import streamlit as st

        if "_cloud_doc_cache" not in st.session_state:
            st.session_state["_cloud_doc_cache"] = {}
        return st.session_state["_cloud_doc_cache"]
    except Exception:
        return None


def load_json_doc(filename: str, default: Any) -> Any:
    """Load JSON document from session cache -> local disk -> GitHub Gist (if configured)."""
    scache = _session_cache_dict()
    if scache is not None and filename in scache:
        return scache[filename]

    local_path = DATA_DIR / filename
    if local_path.exists():
        try:
            val = json.loads(local_path.read_text(encoding="utf-8"))
            if scache is not None:
                scache[filename] = val
            return val
        except Exception:
            pass

    token, gist_id = _get_gist_config()
    if token and gist_id:
        files = _fetch_gist_files(token, gist_id)
        if filename in files and files[filename].strip():
            try:
                val = json.loads(files[filename])
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                local_path.write_text(json.dumps(val, indent=2), encoding="utf-8")
                if scache is not None:
                    scache[filename] = val
                return val
            except Exception:
                pass

    return default


def save_json_doc(filename: str, data: Any) -> None:
    """Save JSON document locally and sync to GitHub Gist (if configured)."""
    text = json.dumps(data, indent=2)
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        (DATA_DIR / filename).write_text(text, encoding="utf-8")
    except OSError:
        pass

    scache = _session_cache_dict()
    if scache is not None:
        scache[filename] = data

    token, gist_id = _get_gist_config()
    if token and gist_id:
        _patch_gist_file(token, gist_id, filename, text)


def export_all_user_data() -> str:
    """Export watchlist, saved predictions, F&O logs, tab snapshots, and preferences as one JSON backup."""
    bundle = {
        "watchlist.json": load_json_doc("watchlist.json", []),
        "prediction_log.json": load_json_doc("prediction_log.json", []),
        "fno_prediction_log.json": load_json_doc("fno_prediction_log.json", []),
        "user_prefs.json": load_json_doc("user_prefs.json", {}),
        "watchlist_live_snapshot.json": load_json_doc("watchlist_live_snapshot.json", {}),
        "screener_snapshot.json": load_json_doc("screener_snapshot.json", {}),
        "ipo_snapshot.json": load_json_doc("ipo_snapshot.json", {}),
        "fno_top5_snapshot.json": load_json_doc("fno_top5_snapshot.json", {}),
        "fno_frozen_5m.json": load_json_doc("fno_frozen_5m.json", {}),
    }
    return json.dumps(bundle, indent=2)


def import_all_user_data(raw_json: str) -> None:
    """Restore watchlist, saved predictions, F&O logs, tab snapshots, and preferences from a JSON backup."""
    bundle = json.loads(raw_json)
    if not isinstance(bundle, dict):
        raise ValueError("Invalid backup file format.")
    for key in (
        "watchlist.json",
        "prediction_log.json",
        "fno_prediction_log.json",
        "user_prefs.json",
        "watchlist_live_snapshot.json",
        "screener_snapshot.json",
        "ipo_snapshot.json",
        "fno_top5_snapshot.json",
        "fno_frozen_5m.json",
    ):
        if key in bundle:
            save_json_doc(key, bundle[key])


def save_df_snapshot(filename: str, df: pd.DataFrame, extra: dict[str, Any] | None = None) -> str:
    """Persist a DataFrame + optional metadata as JSON locally and to GitHub Gist."""
    ts = now_ist().strftime("%Y-%m-%d %H:%M:%S")
    payload = {
        "saved_at": ts,
        "rows": df.to_dict(orient="records") if df is not None and not df.empty else [],
        "extra": extra or {},
    }
    save_json_doc(filename, payload)
    return ts


def load_df_snapshot(filename: str) -> tuple[str | None, pd.DataFrame, dict[str, Any]]:
    """Load a persisted DataFrame snapshot from disk or GitHub Gist."""
    payload = load_json_doc(filename, {})
    if not isinstance(payload, dict) or not payload.get("rows"):
        return None, pd.DataFrame(), payload.get("extra", {}) if isinstance(payload, dict) else {}
    return payload.get("saved_at"), pd.DataFrame(payload["rows"]), payload.get("extra", {})
