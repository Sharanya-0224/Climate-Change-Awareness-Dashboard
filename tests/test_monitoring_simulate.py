"""
tests/test_monitoring_simulate.py

Phase 3 step A5: the traffic simulator, tested against a small stand-in API on
this computer (it only records what it is sent).
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from monitoring import simulate


@pytest.fixture
def api():
    got = []

    class Handler(BaseHTTPRequestHandler):
        def _answer(self, body=None):
            got.append({"method": self.command, "path": self.path, "body": body,
                        "scenario": self.headers.get("X-Scenario")})
            self.send_response(422 if body and body.get("bad") else 200)
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self):
            self._answer(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

        def do_GET(self):
            self._answer()

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}", got=got)
    server.shutdown()


@pytest.fixture
def fake_model(monkeypatch):
    def scenario_requests(scenario, n, seed=None):
        return ([("POST", "/predict/x", {"value": float(i), "bad": i == 0}) for i in range(n - 1)]
                + [("GET", "/rain/forecast", {"lat": 26.9, "lon": 75.8})])
    spec = SimpleNamespace(scenario_requests=scenario_requests)
    monkeypatch.setattr(simulate.model_specs, "get", lambda key: spec)
    return spec


def test_every_request_is_sent_with_its_scenario_label(api, fake_model):
    codes = simulate.run("m3", "drift", 5, api.url)
    assert codes == {200: 4, 422: 1}                              # answers are counted by status
    assert len(api.got) == 5 and {g["scenario"] for g in api.got} == {"drift"}
    assert api.got[1]["body"] == {"value": 1.0, "bad": False}     # POST: the body as JSON
    assert api.got[-1]["method"] == "GET"
    assert api.got[-1]["path"] == "/rain/forecast?lat=26.9&lon=75.8"   # GET: as query parameters


def test_an_unreachable_api_stops_the_run_with_a_clear_message(fake_model):
    with pytest.raises(SystemExit, match="Is the API running"):
        simulate.run("m3", "normal", 3, "http://127.0.0.1:9")


def test_command_line_reports_and_fails_only_if_nothing_was_answered(api, fake_model, capsys):
    assert simulate.main(["--model", "m3", "--scenario", "normal", "--n", "4", "--url", api.url]) == 0
    assert "sent 4 'normal' requests" in capsys.readouterr().out


def test_real_scenarios_are_sent_as_they_are(api, monkeypatch):
    """With the real climate scenarios (sample data): every request reaches the API."""
    from pathlib import Path
    sample = Path(__file__).resolve().parent / "sample_data"
    if not (sample / "m2_co2_growth.csv").exists():
        pytest.skip("tests/sample_data missing")
    monkeypatch.setenv("MONITORING_DATA_DIR", str(sample))
    codes = simulate.run("m2", "normal", 10, api.url, seed=1)
    assert codes == {200: 10}
    assert all(g["path"] == "/predict/co2_growth" and "nino34" in g["body"] for g in api.got)
