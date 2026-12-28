"""Shared plumbing for every script: config, logging, JSON files and HTTP GETs with retries."""
import functools
import json
import logging
import os
import sys
import threading
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT_DIR, "config.yaml")
MAX_RETRY_AFTER_SEC = 10
LOGGED_FAILURES_PER_SOURCE = 3
RETRY_STATUSES = (429, 500, 502, 503, 504)
OUTAGE_LIMIT = 40

_failures = {}
_outages = {}
_failures_lock = threading.Lock()


def get_logger(name):
    root = logging.getLogger("stocklist")
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s", "%H:%M:%S"))
        root.addHandler(handler)
        root.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())
        root.propagate = False
    return root.getChild(name)


log = get_logger("common")


def load_env():
    """Read a local .env file. Variables that are already set win."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(os.path.join(ROOT_DIR, ".env"), override=False)


@functools.lru_cache(maxsize=1)
def load_config():
    import yaml  # only the screener jobs need it

    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(path, default=None, strict=False):
    """Missing or empty file -> default. Unreadable file -> default, or an error when strict (ledgers)."""
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        return json.loads(text) if text else default
    except (OSError, ValueError) as exc:
        if strict:
            raise ValueError(f"{path} is unreadable; restore it from git before running again") from exc
        log.warning("%s is unreadable (%s); using the default", path, type(exc).__name__)
        return default


def save_text(path, text):
    """Write atomically, so an interrupted run never leaves a truncated file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def save_json(path, data, indent=2, separators=None):
    save_text(path, json.dumps(data, ensure_ascii=False, indent=indent, separators=separators))


def send_telegram(text):
    """Send plain text. Returns False when not configured or failed. Never raises."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text[:3900], "disable_web_page_preview": True},
            timeout=10,
        )
        resp.raise_for_status()
        return True
    except requests.RequestException as exc:
        note_failure("telegram", exc)  # logs no message: the URL contains the bot token
        return False


class _CappedRetry(Retry):
    def get_retry_after(self, response):
        wait = super().get_retry_after(response)
        return None if wait is None else min(wait, MAX_RETRY_AFTER_SEC)


@functools.lru_cache(maxsize=1)
def _session():
    # GET only: retrying an order POST could submit it twice.
    retry = _CappedRetry(
        total=3, backoff_factor=0.5, status_forcelist=RETRY_STATUSES,
        allowed_methods=frozenset(["GET"]), raise_on_status=False,
    )
    adapter = HTTPAdapter(pool_connections=8, pool_maxsize=40, max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def http_get(url, headers=None, timeout=10):
    """GET with retries on 429, 5xx and connection errors. Raises requests.RequestException on failure.
    After OUTAGE_LIMIT failures in a row a host is skipped, so an outage cannot use up the whole job time."""
    host = urlsplit(url).netloc
    if _outages.get(host, 0) >= OUTAGE_LIMIT:
        raise requests.ConnectionError(f"{host} skipped after repeated failures")
    try:
        resp = _session().get(url, headers=headers, timeout=timeout)
    except requests.RequestException:
        _note_outage(host, True)
        raise
    _note_outage(host, resp.status_code in RETRY_STATUSES)
    resp.raise_for_status()
    return resp


def _note_outage(host, failed):
    with _failures_lock:
        _outages[host] = _outages.get(host, 0) + 1 if failed else 0
        if _outages[host] == OUTAGE_LIMIT:
            log.error("%s failed %d times in a row; skipping it for the rest of this run", host, OUTAGE_LIMIT)


def note_failure(source, exc):
    """Count a failed fetch and log the first few. The message is left out because URLs can carry API keys."""
    with _failures_lock:
        _failures[source] = count = _failures.get(source, 0) + 1
    if count <= LOGGED_FAILURES_PER_SOURCE:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        log.warning("%s failed: %s%s", source, type(exc).__name__, f" (HTTP {status})" if status else "")


def failure_count(source):
    with _failures_lock:
        return _failures.get(source, 0)


def require_complete(source, total, max_failure_pct):
    """Stop before saving when too much is missing, so the previous snapshot stays in place."""
    failed = failure_count(source)
    pct = 100.0 * failed / total if total else 100.0
    log.info("%s: %d of %d failed (%.1f%%)", source, failed, total, pct)
    if pct > max_failure_pct:
        raise SystemExit(f"[ABORT] {source}: {pct:.1f}% failed (limit {max_failure_pct}%). Previous data kept.")
