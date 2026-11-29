"""
monitoring/loki.py

Sends each prediction record to Loki (Grafana Cloud's log store) and reads
records back for the drift check.

Why this exists: the API on Render writes logs/predictions.jsonl, but Render's
free tier deletes that file on every restart and nobody can open it. So the
record is ALSO sent to Loki as it is made. Loki keeps it for 14 days and the
drift check on the laptop reads it from there. The local file stays as it was.

Sending is OFF unless all three settings exist (so the laptop, docker compose
and CI are unchanged):

    LOKI_URL     https://logs-prod-028.grafana.net   (an address, not a secret)
    LOKI_USER    the Loki user number
    LOKI_TOKEN   a token that may only WRITE logs    (secret: Render settings only)

Reading (drift_check.py on the laptop) uses LOKI_READ_TOKEN, a separate token
that may only READ. Each part gets only the access it needs (least privilege):
if the Render token leaked, nobody could read the records with it.

How sending works
  - log_prediction() calls send_prediction(record): the record is put in a queue
    in memory and the request carries on. Nothing waits for the network.
  - One background thread takes records from the queue, groups them (up to 100,
    or whatever arrived within 2 seconds) and sends each group in one HTTPS POST.
  - If Loki is unreachable, the group is retried a few times and then dropped with
    a warning. A monitoring problem must never slow down or break a prediction.
  - If the queue is full (5,000 waiting), new records are dropped and counted.
  Uses only Python's standard library: no extra package in the image.

Labels (how records are found again), kept few on purpose:
    app="climate-api"   env="render" | "local"   kind="prediction"   model="m3"
The record itself is the same JSON line as in predictions.jsonl. No names, no IP
addresses: climate numbers, the answer and the model version only.
"""
import atexit
import base64
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from monitoring.logging_setup import get_logger

log = get_logger(__name__)

APP = "climate-api"
BATCH_SIZE = 100          # records per POST
BATCH_SECONDS = 2.0       # or whatever arrived in this time
QUEUE_SIZE = 5000         # records waiting; beyond this new ones are dropped
RETRIES = 3
TIMEOUT = 5               # seconds per HTTPS request

_queue = queue.Queue(maxsize=QUEUE_SIZE)
_thread = None
_thread_lock = threading.Lock()
stats = {"sent": 0, "dropped": 0, "failed_batches": 0}


def environment():
    """Where this API runs. Render sets RENDER=true by itself; APP_ENV overrides."""
    return os.getenv("APP_ENV") or ("render" if os.getenv("RENDER") else "local")


def _settings(token_var):
    url, user, token = os.getenv("LOKI_URL", ""), os.getenv("LOKI_USER", ""), os.getenv(token_var, "")
    if not (url and user and token):
        return None
    return url.rstrip("/"), user, token


def sending_enabled():
    return _settings("LOKI_TOKEN") is not None


def _auth_header(user, token):
    return "Basic " + base64.b64encode(f"{user}:{token}".encode()).decode()


# ------------------------------------------------------------------ sending
def send_prediction(record):
    """Queue one prediction record for Loki. Returns at once; never raises."""
    return _enqueue({"app": APP, "env": environment(), "kind": "prediction",
                     "model": str(record.get("model"))}, record)


def send_drift_result(result, env):
    """Queue one drift-check summary, labelled with the API it judged (env), so the
    shared Grafana dashboard can show it. Used by drift_check.py --publish, which runs
    on the laptop and therefore needs LOKI_TOKEN (a write token) there too."""
    return _enqueue({"app": APP, "env": env, "kind": "drift",
                     "model": str(result.get("model"))}, result)


def send_event(kind, env, model, record):
    """Queue any other monitoring record (for example kind="retrain": a retraining decision)."""
    return _enqueue({"app": APP, "env": env, "kind": kind, "model": str(model)}, record)


def send_drift_columns(result, env):
    """One small record per watched column (kind="drift_column"), so Grafana can show
    which inputs drifted: {"model", "column", "score", "threshold", "drifted_num"}."""
    ok = True
    for column, c in (result.get("columns") or {}).items():
        if c.get("score") is None:
            continue
        ok &= _enqueue({"app": APP, "env": env, "kind": "drift_column", "model": str(result.get("model"))},
                       {"model": result.get("model"), "column": column, "score": c["score"],
                        "threshold": c.get("threshold"), "method": c.get("method"),
                        "drifted_num": 1 if c.get("drifted") else 0})
    return ok


def _enqueue(labels, record):
    if not sending_enabled():
        return False
    try:
        line = json.dumps(record, separators=(",", ":"), default=str)
        _queue.put_nowait((labels, str(time.time_ns()), line))
    except queue.Full:
        stats["dropped"] += 1
        if stats["dropped"] % 100 == 1:
            log.warning("Loki queue is full: %d records dropped so far", stats["dropped"])
        return False
    except Exception as e:
        log.warning("could not queue a record for Loki: %s", e)
        return False
    _start_thread()
    return True


def _start_thread():
    global _thread
    with _thread_lock:
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(target=_worker, name="loki-sender", daemon=True)
            _thread.start()


def _worker():
    while True:
        batch = [_queue.get()]                    # waits for the first record
        deadline = time.monotonic() + BATCH_SECONDS
        while len(batch) < BATCH_SIZE:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            try:
                batch.append(_queue.get(timeout=left))
            except queue.Empty:
                break
        try:
            _post(batch)
        finally:
            for _ in batch:
                _queue.task_done()


def _body(batch):
    """Loki's JSON format: records grouped by their labels ("streams"); each value is
    [time in nanoseconds as TEXT, the line]."""
    streams = {}
    for labels, ts, line in batch:
        key = tuple(sorted(labels.items()))
        streams.setdefault(key, {"stream": labels, "values": []})["values"].append([ts, line])
    return json.dumps({"streams": list(streams.values())}).encode()


def _post(batch):
    settings = _settings("LOKI_TOKEN")
    if settings is None:
        return
    url, user, token = settings
    request = urllib.request.Request(
        url + "/loki/api/v1/push", data=_body(batch), method="POST",
        headers={"Content-Type": "application/json", "Authorization": _auth_header(user, token)})
    problem = None
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT):
                stats["sent"] += len(batch)
                return
        except urllib.error.HTTPError as e:
            problem = f"HTTP {e.code}"
            if e.code in (400, 401, 403):         # our mistake or a wrong token: retrying cannot help
                break
        except Exception as e:
            problem = f"{e.__class__.__name__}: {e}"
        time.sleep(0.5 * (attempt + 1))
    stats["failed_batches"] += 1
    stats["dropped"] += len(batch)
    log.warning("Loki did not accept %d records (%s); they stay only in the local file",
                len(batch), problem)


def flush(timeout=10.0):
    """Wait until everything queued so far has been sent (or given up on)."""
    end = time.monotonic() + timeout
    while _queue.unfinished_tasks and time.monotonic() < end:
        time.sleep(0.02)
    return _queue.unfinished_tasks == 0


atexit.register(flush, 3.0)       # on a normal shutdown, send what is still waiting


# ------------------------------------------------------------------ reading (drift check)
def fetch(kind="prediction", model=None, env="render", hours=24, limit=1000):
    """The newest `limit` records of one kind from the last `hours`, oldest first.
    Needs LOKI_URL, LOKI_USER and LOKI_READ_TOKEN."""
    settings = _settings("LOKI_READ_TOKEN")
    if settings is None:
        raise SystemExit("set LOKI_URL, LOKI_USER and LOKI_READ_TOKEN to read from Loki")
    url, user, token = settings
    selector = f'{{app="{APP}",env="{env}",kind="{kind}"' + (f',model="{model}"' if model else "") + "}"
    end_ns = time.time_ns()
    start_ns = end_ns - int(hours * 3600 * 1e9)
    records = []
    while len(records) < limit:
        params = urllib.parse.urlencode({
            "query": selector, "start": start_ns, "end": end_ns,
            "limit": min(1000, limit - len(records)), "direction": "backward"})
        request = urllib.request.Request(f"{url}/loki/api/v1/query_range?{params}",
                                         headers={"Authorization": _auth_header(user, token)})
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                data = json.loads(r.read())["data"]["result"]
        except urllib.error.HTTPError as e:
            raise SystemExit(f"Loki refused the read (HTTP {e.code}). Check LOKI_USER and LOKI_READ_TOKEN.")
        except urllib.error.URLError as e:
            raise SystemExit(f"cannot reach Loki at {url}: {e.reason}")
        page = sorted(((int(ts), line) for s in data for ts, line in s["values"]), reverse=True)
        if not page:
            break
        for ts, line in page:
            try:
                records.append((ts, json.loads(line)))
            except json.JSONDecodeError:
                continue
        end_ns = page[-1][0]                      # next page: older than the oldest one seen
        if len(page) < 1000:
            break
    records.sort(key=lambda r: r[0])
    return [rec for _, rec in records[-limit:]]
