from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
import os
from pathlib import Path
import pickle
import re
import threading
from typing import Any, Callable

from src.time_utils import now_ist


CACHE_DIR = Path("data/cache")
_LOCK = threading.Lock()
_ACTIVE_JOBS: set[str] = set()


def _safe_key(key: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", key)
    if len(cleaned) > 80:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        cleaned = f"{cleaned[:50]}_{digest}"
    return cleaned


def _cache_path(key: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{_safe_key(key)}.pkl"


def save_cache(key: str, payload: Any) -> datetime:
    """Atomically persist `(saved_at, payload)` to local disk cache (never crashes on OS limits)."""
    now = now_ist()
    try:
        path = _cache_path(key)
        tmp_path = path.with_suffix(".pkl.tmp")
        with tmp_path.open("wb") as f:
            pickle.dump({"saved_at": now, "payload": payload}, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, path)
    except OSError:
        pass
    return now


def load_cache(key: str) -> tuple[datetime | None, Any | None]:
    """Load `(saved_at, payload)` from disk cache, or `(None, None)` if absent/corrupt."""
    path = _cache_path(key)
    if not path.exists():
        return None, None
    try:
        with path.open("rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict) and "saved_at" in obj and "payload" in obj:
            return obj["saved_at"], obj["payload"]
    except Exception:
        return None, None
    return None, None


def is_stale(saved_at: datetime | None, max_age_minutes: int) -> bool:
    if saved_at is None:
        return True
    return (now_ist() - saved_at) >= timedelta(minutes=max(1, max_age_minutes))


def is_job_running(job_key: str) -> bool:
    with _LOCK:
        return job_key in _ACTIVE_JOBS


def trigger_background_refresh(
    job_key: str,
    fetch_fn: Callable[[], Any],
    cache_key: str,
) -> bool:
    """Run `fetch_fn` in a daemon thread and save its result to `cache_key` if not already running."""
    with _LOCK:
        if job_key in _ACTIVE_JOBS:
            return False
        _ACTIVE_JOBS.add(job_key)

    def _worker() -> None:
        try:
            result = fetch_fn()
            if result is not None:
                save_cache(cache_key, result)
        except Exception:
            pass
        finally:
            with _LOCK:
                _ACTIVE_JOBS.discard(job_key)

    t = threading.Thread(target=_worker, name=f"bg-{_safe_key(job_key)}", daemon=True)
    t.start()
    return True
