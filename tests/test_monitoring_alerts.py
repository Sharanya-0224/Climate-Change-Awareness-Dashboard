"""
tests/test_monitoring_alerts.py

The alert rules as code (monitoring/grafana/setup_alerts.py), tested against a small
stand-in for Grafana on this computer: it checks what is sent, not Grafana itself.
"""
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "monitoring" / "grafana" / "setup_alerts.py"
spec = importlib.util.spec_from_file_location("setup_alerts", SCRIPT)
alerts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(alerts)


@pytest.fixture
def grafana():
    state = {"calls": [], "rules": {}, "points": [], "folder": False}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body=None):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode() if body is not None else b"")

        def _handle(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n)) if n else None
            state["calls"].append((self.command, self.path, body, self.headers.get("Authorization")))
            path, method = self.path, self.command
            if path == "/api/datasources":
                return self._send(200, [{"name": "grafanacloud-x-prom", "type": "prometheus", "uid": "P1"},
                                        {"name": "grafanacloud-x-logs", "type": "loki", "uid": "L1"},
                                        {"name": "grafanacloud-usage", "type": "prometheus", "uid": "U1"}])
            if path.startswith("/api/folders"):
                if method == "POST":
                    state["folder"] = True
                return self._send(200 if state["folder"] else 404, {})
            if path == "/api/v1/provisioning/contact-points":
                if method == "POST":
                    state["points"].append(dict(body, uid="cp1"))
                    return self._send(202, body)
                return self._send(200, state["points"])
            if path.startswith("/api/v1/provisioning/contact-points/"):
                state["points"] = [dict(body, uid="cp1")]
                return self._send(202, body)
            if path == "/api/v1/provisioning/alert-rules":
                state["rules"][body["uid"]] = body
                return self._send(201, body)
            if path.startswith("/api/v1/provisioning/alert-rules/"):
                uid = path.rsplit("/", 1)[1]
                if method == "GET":
                    return self._send(200 if uid in state["rules"] else 404, state["rules"].get(uid))
                state["rules"][uid] = body
                return self._send(200, body)
            self._send(404, {})

        do_GET = do_POST = do_PUT = _handle

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state["client"] = alerts.Grafana(f"http://127.0.0.1:{server.server_port}", "secret-token")
    yield state
    server.shutdown()


def test_the_four_rules_and_their_limits():
    by_title = {r[1]: r for r in alerts.RULES}
    assert set(by_title) == {"Model drift", "API failing", "API down or partial", "Memory high"}
    assert by_title["API failing"][4:7] == ("gt", 0.10, "5m")
    assert by_title["API down or partial"][4:7] == ("lt", 4, "5m")
    assert by_title["Memory high"][5] == 0.8 * 512 * 1024 * 1024
    assert by_title["Model drift"][6] == "0s" and 'kind="drift"' in by_title["Model drift"][3]
    assert '5..' in by_title["API failing"][3] and "4.." not in by_title["API failing"][3]   # 5xx only


def test_first_run_creates_everything_and_sends_to_the_team(grafana):
    problems = alerts.apply(grafana["client"], ["a@example.com", "b@example.com"])
    assert problems == []
    assert grafana["points"][0]["settings"]["addresses"] == "a@example.com;b@example.com"
    assert set(grafana["rules"]) == {"climate-drift", "climate-api-failing", "climate-api-down",
                                     "climate-memory-high"}
    drift, memory = grafana["rules"]["climate-drift"], grafana["rules"]["climate-memory-high"]
    assert drift["data"][0]["datasourceUid"] == "L1" and drift["data"][0]["model"]["queryType"] == "instant"
    assert memory["data"][0]["datasourceUid"] == "P1"            # the stack's own Prometheus, not "usage"
    assert all(r["notification_settings"] == {"receiver": "climate-team"} for r in grafana["rules"].values())
    assert all(r["folderUID"] == "climate-mlops-alerts" and r["condition"] == "C"
               for r in grafana["rules"].values())
    assert all(call[3] == "Bearer secret-token" for call in grafana["calls"])


def test_running_again_updates_instead_of_duplicating(grafana):
    alerts.apply(grafana["client"], ["a@example.com"])
    alerts.apply(grafana["client"], ["a@example.com", "c@example.com"])
    assert len(grafana["points"]) == 1 and "c@example.com" in grafana["points"][0]["settings"]["addresses"]
    assert len(grafana["rules"]) == 4
    assert sum(1 for c in grafana["calls"] if c[0] == "PUT" and "alert-rules" in c[1]) == 4


def test_print_mode_sends_nothing_and_contains_no_real_addresses(capsys, monkeypatch):
    monkeypatch.delenv("ALERT_EMAILS", raising=False)
    assert alerts.main(["--print"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["contact_point"]["settings"]["addresses"] == "<ALERT_EMAILS>" and len(shown["rules"]) == 4


def test_missing_settings_are_reported(monkeypatch, capsys):
    for name in ("GRAFANA_URL", "GRAFANA_TOKEN", "ALERT_EMAILS"):
        monkeypatch.delenv(name, raising=False)
    assert alerts.main([]) == 2
    assert "GRAFANA_TOKEN" in capsys.readouterr().out


def test_rules_link_to_the_dashboard_without_grafanas_panel_annotation(grafana):
    """Grafana refused '__dashboardUid__' without '__panelId__' (seen on the real service)."""
    alerts.apply(grafana["client"], ["a@example.com"])
    for rule in grafana["rules"].values():
        assert "__dashboardUid__" not in rule["annotations"]
        assert rule["annotations"]["runbook_url"].endswith("/d/climate-mlops-prod")


def test_rules_wait_for_the_contact_point(grafana, monkeypatch, capsys):
    """If Grafana refuses the contact point (address not a member), no rule is attempted."""
    real = grafana["client"].call

    def refuse_contact(method, path, body=None):
        if method == "POST" and path.endswith("/contact-points"):
            return 400, '{"message":"not members of this organization"}'
        return real(method, path, body)
    monkeypatch.setattr(grafana["client"], "call", refuse_contact)
    problems = alerts.apply(grafana["client"], ["a@example.com"])
    assert problems == ["contact point (created)"] and grafana["rules"] == {}
    assert "invite" in capsys.readouterr().out
