"""
tests/test_monitoring_loki.py

The Loki sender and reader, tested against a small fake Loki running on this
computer (no internet, no real tokens).
"""
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from monitoring import loki
from monitoring import prediction_log as plog


class FakeLoki:
    def __init__(self):
        self.pushes, self.auth, self.status, self.stored = [], [], 204, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.auth.append(self.headers.get("Authorization"))
                if outer.status == 204:
                    outer.pushes.append(body)
                    for s in body["streams"]:
                        outer.stored += [(s["stream"], ts, line) for ts, line in s["values"]]
                self.send_response(outer.status)
                self.end_headers()

            def do_GET(self):
                q = parse_qs(urlparse(self.path).query)
                outer.auth.append(self.headers.get("Authorization"))
                outer.last_query = q["query"][0]
                end, limit = int(q["end"][0]), int(q["limit"][0])
                rows = sorted(((ts, line) for _, ts, line in outer.stored if int(ts) < end),
                              key=lambda r: int(r[0]), reverse=True)[:limit]
                out = {"status": "success", "data": {"resultType": "streams", "result": [
                    {"stream": {"app": "climate-api"}, "values": [list(r) for r in rows]}]}}
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(out).encode())

            def log_message(self, *a):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


@pytest.fixture
def fake(monkeypatch):
    f = FakeLoki()
    monkeypatch.setenv("LOKI_URL", f.url)
    monkeypatch.setenv("LOKI_USER", "123456")
    monkeypatch.setenv("LOKI_TOKEN", "write-token")
    monkeypatch.setenv("LOKI_READ_TOKEN", "read-token")
    monkeypatch.setenv("APP_ENV", "render")
    monkeypatch.setattr(loki, "BATCH_SECONDS", 0.05)
    monkeypatch.setattr(loki, "stats", {"sent": 0, "dropped": 0, "failed_batches": 0})
    yield f
    loki.flush(5)
    f.close()


def _record(model="m3", output=0.5, **inputs):
    return {"ts": "2026-11-29T00:00:00.000Z", "model": model, "version": "2", "endpoint": "/x",
            "inputs": inputs or {"co2_ppm": 420.0}, "output": output, "flags": {}, "latency_ms": 1.0,
            "status": "ok", "scenario": None}


def test_sending_is_off_without_the_three_settings(monkeypatch):
    for name in ("LOKI_URL", "LOKI_USER", "LOKI_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    assert loki.sending_enabled() is False
    assert loki.send_prediction(_record()) is False          # laptop / CI: nothing happens


def test_records_arrive_in_lokis_format_with_labels_and_login(fake):
    assert loki.send_prediction(_record("m3", 0.5)) is True
    assert loki.send_prediction(_record("m2", 2.1)) is True
    assert loki.flush(5)
    streams = [s for push in fake.pushes for s in push["streams"]]
    labels = {s["stream"]["model"]: s["stream"] for s in streams}
    assert labels["m3"] == {"app": "climate-api", "env": "render", "kind": "prediction", "model": "m3"}
    ts, line = [v for s in streams if s["stream"]["model"] == "m3" for v in s["values"]][0]
    assert isinstance(ts, str) and len(ts) == 19              # nanoseconds, as text
    assert json.loads(line)["output"] == 0.5
    assert fake.auth[0] == "Basic " + base64.b64encode(b"123456:write-token").decode()
    assert loki.stats["sent"] == 2 and loki.stats["dropped"] == 0


def test_many_records_go_in_few_requests(fake):
    for i in range(250):
        loki.send_prediction(_record(output=float(i)))
    assert loki.flush(10)
    assert len(fake.stored) == 250
    assert len(fake.pushes) <= 5                               # batches of up to 100, not 250 requests


def test_a_broken_loki_never_breaks_a_prediction(fake, tmp_path, monkeypatch):
    fake.status = 401                                          # e.g. a wrong token
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "p.jsonl"))
    rec = plog.log_prediction("m3", "2", "/predict/india_temperature", {"co2_ppm": 420.0}, 0.5)
    assert rec["output"] == 0.5                                # the request carries on
    assert loki.flush(5)
    assert (tmp_path / "p.jsonl").read_text().count("\n") == 1  # the local file still has it
    assert loki.stats["failed_batches"] == 1 and loki.stats["dropped"] == 1


def test_log_prediction_also_sends_to_loki(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "p.jsonl"))
    plog.log_prediction("m1", "2", "/predict/country_emissions", {"years_ahead": 5}, 100.0,
                        scenario="drift")
    assert loki.flush(5)
    sent = json.loads(fake.stored[0][2])
    assert sent["model"] == "m1" and sent["scenario"] == "drift" and sent["inputs"] == {"years_ahead": 5}


def test_fetch_reads_back_oldest_first_with_the_read_token(fake):
    for i in range(5):
        loki.send_prediction(_record(output=float(i)))
    assert loki.flush(5)
    records = loki.fetch(model="m3", limit=3)
    assert [r["output"] for r in records] == [2.0, 3.0, 4.0]   # the newest 3, oldest first
    assert fake.auth[-1] == "Basic " + base64.b64encode(b"123456:read-token").decode()
    assert fake.last_query == '{app="climate-api",env="render",kind="prediction",model="m3"}'


def test_fetch_needs_the_read_token(monkeypatch):
    monkeypatch.delenv("LOKI_READ_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="LOKI_READ_TOKEN"):
        loki.fetch()


def test_drift_result_is_published_under_the_api_it_judged(fake):
    from monitoring import drift_check
    result = {"model": "m3", "drift_share": 0.5, "drift_detected": True, "drift_detected_num": 1,
              "checked_at_unix": 1795933935.0,
              "columns": {"co2_ppm": {"score": 1.6, "threshold": 0.1, "drifted": True, "method": "W"},
                          "month": {"score": 0.07, "threshold": 0.1, "drifted": False, "method": "W"}}}
    assert drift_check.publish(result, "render").startswith("published")
    by_kind = {}
    for labels, _, line in fake.stored:
        by_kind.setdefault(labels["kind"], []).append((labels, json.loads(line)))
    labels, summary = by_kind["drift"][0]
    assert labels == {"app": "climate-api", "env": "render", "kind": "drift", "model": "m3"}
    assert summary["drift_share"] == 0.5
    columns = {rec["column"]: rec for _, rec in by_kind["drift_column"]}     # one record per column
    assert columns["co2_ppm"]["score"] == 1.6 and columns["co2_ppm"]["drifted_num"] == 1
    assert columns["month"]["drifted_num"] == 0


def test_publish_says_so_when_it_cannot(monkeypatch, fake):
    from monitoring import drift_check
    fake.status = 401
    assert drift_check.publish({"model": "m3"}, "render").startswith("NOT PUBLISHED")
    monkeypatch.delenv("LOKI_TOKEN")
    assert "LOKI_TOKEN" in drift_check.publish({"model": "m3"}, "render")


def test_retraining_decision_is_published_with_numbers_for_the_dashboard(fake):
    from monitoring import retrain_trigger
    row = {"ts": "t", "model": "m3", "trigger": "drift", "drift_share": 0.625, "drift_detected": True,
           "retraining_needed": 1, "action": "dry_run", "note": "would retrain; nothing was run"}
    assert retrain_trigger.publish(row, "render").startswith("published")
    labels, _, line = fake.stored[-1]
    assert labels == {"app": "climate-api", "env": "render", "kind": "retrain", "model": "m3"}
    sent = json.loads(line)
    assert sent["retraining_needed"] == 1 and sent["action_num"] == 1 and sent["retrained_num"] == 0
