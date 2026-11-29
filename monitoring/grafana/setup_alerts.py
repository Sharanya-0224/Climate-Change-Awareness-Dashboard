"""
monitoring/grafana/setup_alerts.py

Creates the alert rules in Grafana Cloud, from this file ("alerts as code"), so the
rules are written down, reviewed in Git and can be recreated at any time.

    export GRAFANA_URL=https://graywaffle3515.grafana.net
    read -s GRAFANA_TOKEN ; export GRAFANA_TOKEN          # a service-account token (Admin)
    export ALERT_EMAILS="first@example.com,second@example.com"
    python3 monitoring/grafana/setup_alerts.py --print    # show what would be sent, send nothing
    python3 monitoring/grafana/setup_alerts.py            # create or update everything

What it creates
  - a contact point "climate-team": the e-mail addresses in ALERT_EMAILS (they are read
    from the environment and never written into the repo). Grafana Cloud only accepts
    addresses of people who are members of the Grafana organisation: invite them first;
  - a folder "Climate MLOps alerts" with four rules, each sending to that contact point:

    rule                 fires when                                           for
    Model drift          a model's latest published drift check says DRIFT    at once
    API failing          more than 10% of answers are 5xx (the API broke)     5 minutes
    API down or partial  fewer than 4 models reported by the API              5 minutes
    Memory high          API memory above 80% of Render's 512 MB              5 minutes

The limits are our choices, from what is normal for this API (0% errors, about 200 MB)
and what would hurt (Render stops the service at 512 MB). "API failing" counts only 5xx:
a 4xx is a refused request (for example invalid inputs, or a robot trying random
addresses), which is not the API's fault.

An alert tells PEOPLE. It does not retrain anything: that is retrain_trigger.py.
Safe to run again: existing rules and the contact point are updated, not duplicated.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request

FOLDER_UID, FOLDER_TITLE = "climate-mlops-alerts", "Climate MLOps alerts"
GROUP = "climate-mlops"
CONTACT = "climate-team"
DASHBOARD = "/d/climate-mlops-prod"
MEMORY_LIMIT = 0.8 * 512 * 1024 * 1024
DRIFT = ('last_over_time({app="climate-api", kind="drift", env="render"} '
         '| json drift_detected_num="drift_detected_num" | unwrap drift_detected_num [7d]) by (model)')

# uid, title, which data source, query, comparison, limit, how long, summary, description
RULES = [
    ("climate-drift", "Model drift", "loki", DRIFT, "gt", 0, "0s",
     "Drift detected for model {{ $labels.model }}",
     "The latest published drift check says at least 30% of this model's watched inputs have "
     "drifted from the training data. Look at section 4 of the dashboard, then decide: retrain "
     "(if newer real data exists), keep flagging answers as what-ifs, or fix the input source."),
    ("climate-api-failing", "API failing", "prometheus",
     '(sum(rate(api_requests_total{status=~"5.."}[5m])) or vector(0)) '
     '/ clamp_min(sum(rate(api_requests_total[5m])), 0.001)', "gt", 0.10, "5m",
     "More than 10% of answers are server errors",
     "The API is answering with 5xx errors. Check the Render logs and the last deploy."),
    ("climate-api-down", "API down or partial", "prometheus",
     "count(model_info) or vector(0)", "lt", 4, "5m",
     "The API is reporting fewer than 4 models",
     "No numbers are arriving from the API, or a model failed to load. Check /health on the live "
     "site and the Render dashboard."),
    ("climate-memory-high", "Memory high", "prometheus",
     "max(process_resident_memory_bytes)", "gt", MEMORY_LIMIT, "5m",
     "API memory is above 80% of Render's limit",
     "Render's free plan stops the service at 512 MB. Memory has been above 410 MB for 5 minutes."),
]


def rule_body(rule, datasource_uids, grafana_url=""):
    uid, title, source, expr, comparison, limit, how_long, summary, description = rule
    query = {"refId": "A", "expr": expr}
    query.update({"queryType": "instant"} if source == "loki" else {"instant": True, "range": False})
    return {
        "uid": uid, "title": title, "ruleGroup": GROUP, "folderUID": FOLDER_UID, "orgID": 1,
        "condition": "C", "for": how_long,
        "noDataState": "OK",              # no numbers is its own rule ("API down"), not four alerts
        "execErrState": "Error",
        "labels": {"project": "climate-mlops"},
        # a link to the dashboard in the e-mail (Grafana's own dashboard annotation would
        # also need a panel number, so a plain link is used)
        "annotations": {"summary": summary, "description": description,
                        "runbook_url": grafana_url.rstrip("/") + DASHBOARD},
        "notification_settings": {"receiver": CONTACT},
        "data": [
            {"refId": "A", "datasourceUid": datasource_uids[source],
             "relativeTimeRange": {"from": 600, "to": 0}, "model": query},
            {"refId": "C", "datasourceUid": "__expr__", "relativeTimeRange": {"from": 0, "to": 0},
             "model": {"refId": "C", "type": "threshold", "expression": "A",
                       "conditions": [{"evaluator": {"type": comparison, "params": [limit]}}]}},
        ],
    }


def contact_body(emails):
    return {"name": CONTACT, "type": "email",
            "settings": {"addresses": ";".join(emails), "singleEmail": False}}


class Grafana:
    def __init__(self, url, token):
        self.url, self.token = url.rstrip("/"), token

    def call(self, method, path, body=None):
        request = urllib.request.Request(
            self.url + path, method=method, data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json",
                     "X-Disable-Provenance": "true"})        # keep the rules editable in the UI too
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                text = r.read().decode()
                return r.status, json.loads(text) if text.strip() else None
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()[:500]


def find_datasources(g):
    status, sources = g.call("GET", "/api/datasources")
    if status != 200:
        raise SystemExit(f"could not list data sources (HTTP {status}): {sources}")
    found = {}
    for kind, ending in (("prometheus", "-prom"), ("loki", "-logs")):
        match = [s for s in sources if s.get("type") == kind and s.get("name", "").endswith(ending)]
        if not match:
            raise SystemExit(f"no {kind} data source ending in '{ending}' found")
        found[kind] = match[0]["uid"]
    return found


def apply(g, emails):
    problems = []

    def check(what, status, answer):
        ok = status in (200, 201, 202)
        print(f"  {'ok  ' if ok else 'FAIL'} {what}" + ("" if ok else f" (HTTP {status}): {answer}"))
        if not ok:
            problems.append(what)

    sources = find_datasources(g)

    status, _ = g.call("GET", f"/api/folders/{FOLDER_UID}")
    if status != 200:
        check("folder", *g.call("POST", "/api/folders", {"uid": FOLDER_UID, "title": FOLDER_TITLE}))
    else:
        print("  ok   folder (already there)")

    status, points = g.call("GET", "/api/v1/provisioning/contact-points")
    existing = [p for p in points if p.get("name") == CONTACT] if status == 200 else []
    if existing:
        check("contact point (updated)",
              *g.call("PUT", f"/api/v1/provisioning/contact-points/{existing[0]['uid']}", contact_body(emails)))
    else:
        check("contact point (created)", *g.call("POST", "/api/v1/provisioning/contact-points", contact_body(emails)))
    if problems:
        print("  The rules send to this contact point, so they are not created until it exists.\n"
              "  If Grafana says an address is not a member of the organisation: invite that person\n"
              "  to the Grafana organisation, wait until they accept, and run this again.")
        return problems

    for rule in RULES:
        body = rule_body(rule, sources, g.url)
        status, _ = g.call("GET", f"/api/v1/provisioning/alert-rules/{body['uid']}")
        if status == 200:
            check(f"rule '{body['title']}' (updated)",
                  *g.call("PUT", f"/api/v1/provisioning/alert-rules/{body['uid']}", body))
        else:
            check(f"rule '{body['title']}' (created)", *g.call("POST", "/api/v1/provisioning/alert-rules", body))
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description="Create or update the Grafana Cloud alert rules")
    p.add_argument("--print", action="store_true", dest="show", help="show what would be sent; send nothing")
    a = p.parse_args(argv)

    emails = [e.strip() for e in os.getenv("ALERT_EMAILS", "").split(",") if e.strip()]
    if a.show:
        placeholder = {"prometheus": "<prometheus uid>", "loki": "<loki uid>"}
        print(json.dumps({"contact_point": contact_body(emails or ["<ALERT_EMAILS>"]),
                          "rules": [rule_body(r, placeholder) for r in RULES]}, indent=2))
        return 0
    url, token = os.getenv("GRAFANA_URL", ""), os.getenv("GRAFANA_TOKEN", "")
    if not (url and token and emails):
        print("set GRAFANA_URL, GRAFANA_TOKEN and ALERT_EMAILS first (see the top of this file)")
        return 2
    problems = apply(Grafana(url, token), emails)
    if problems:
        print(f"\n{len(problems)} step(s) failed. Nothing else was changed by the failed steps.")
        return 1
    print(f"\nAll set: {len(RULES)} rules send to '{CONTACT}' ({len(emails)} addresses). "
          f"See them at {url}/alerting/list")
    return 0


if __name__ == "__main__":
    sys.exit(main())
