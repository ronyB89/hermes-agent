"""Endpoint tests for /api/cron/investigations* on the dashboard server.

Covers the full validate contract the H² dashboard relies on:
auth (session token + shared cron secret), 404/400/409 guards, reject →
immediate archive, approve → correction spawn, approve with a missing job
→ archived as execution_failed instead of stuck in 'approved'.
"""

import threading

import pytest

pytestmark = pytest.mark.xdist_group("dashboard_auth_app_state")

from fastapi.testclient import TestClient

import cron.investigations as inv_mod
import cron.jobs as jobs_mod
import cron.scheduler as scheduler_mod
from hermes_cli import web_server
from hermes_cli import cron_validate_secret as cvs


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    cron_dir = tmp_path / "cron"
    monkeypatch.setattr(inv_mod, "_CRON_DIR", cron_dir)
    monkeypatch.setattr(inv_mod, "INVESTIGATIONS_FILE", cron_dir / "investigations.json")
    yield


@pytest.fixture
def client():
    return TestClient(web_server.app)


def _token_headers():
    return {web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN}


def _pending_investigation(job_id="job1", job_name="Job One"):
    inv = inv_mod.create_investigation(job_id, job_name, "2026-06-05T10:00:00+02:00", "boom")
    inv_mod.set_report(inv["id"], {"root_cause": "rc", "action": "fix it", "criticality": "urgent"})
    return inv


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------


def test_endpoints_require_auth(client):
    assert client.get("/api/cron/investigations").status_code == 401
    assert client.post(
        "/api/cron/investigations/x/validate", json={"decision": "approve"}
    ).status_code == 401


def test_cron_secret_rejected_from_non_loopback_client(client, tmp_path, monkeypatch):
    """TestClient's client host is 'testclient' (not loopback) — the shared
    secret must NOT authenticate it."""
    secret_file = tmp_path / ".validate_secret"
    secret_file.write_text("s3cret", encoding="utf-8")
    monkeypatch.setattr(cvs, "_secret_file", lambda: secret_file)
    resp = client.get(
        "/api/cron/investigations", headers={cvs.CRON_SECRET_HEADER: "s3cret"}
    )
    assert resp.status_code == 401


def test_cron_secret_accepted_from_loopback(client, tmp_path, monkeypatch):
    secret_file = tmp_path / ".validate_secret"
    secret_file.write_text("s3cret", encoding="utf-8")
    monkeypatch.setattr(cvs, "_secret_file", lambda: secret_file)
    monkeypatch.setattr(cvs, "_is_loopback_client", lambda _r: True)
    resp = client.get(
        "/api/cron/investigations", headers={cvs.CRON_SECRET_HEADER: "s3cret"}
    )
    assert resp.status_code == 200
    assert resp.json() == {"investigations": []}


def test_cron_secret_wrong_value_rejected(client, tmp_path, monkeypatch):
    secret_file = tmp_path / ".validate_secret"
    secret_file.write_text("s3cret", encoding="utf-8")
    monkeypatch.setattr(cvs, "_secret_file", lambda: secret_file)
    monkeypatch.setattr(cvs, "_is_loopback_client", lambda _r: True)
    resp = client.get(
        "/api/cron/investigations", headers={cvs.CRON_SECRET_HEADER: "nope"}
    )
    assert resp.status_code == 401


def test_cron_secret_never_authenticates_other_api_paths(client, tmp_path, monkeypatch):
    secret_file = tmp_path / ".validate_secret"
    secret_file.write_text("s3cret", encoding="utf-8")
    monkeypatch.setattr(cvs, "_secret_file", lambda: secret_file)
    monkeypatch.setattr(cvs, "_is_loopback_client", lambda _r: True)
    resp = client.get(
        "/api/cron/jobs", headers={cvs.CRON_SECRET_HEADER: "s3cret"}
    )
    assert resp.status_code == 401


# ---------------------------------------------------------------------------
# GET
# ---------------------------------------------------------------------------


def test_list_returns_active_investigations(client):
    inv = _pending_investigation()
    resp = client.get("/api/cron/investigations", headers=_token_headers())
    assert resp.status_code == 200
    ids = [i["id"] for i in resp.json()["investigations"]]
    assert inv["id"] in ids


def test_get_single_investigation_and_404(client):
    inv = _pending_investigation()
    ok = client.get(f"/api/cron/investigations/{inv['id']}", headers=_token_headers())
    assert ok.status_code == 200
    assert ok.json()["id"] == inv["id"]
    missing = client.get("/api/cron/investigations/nope", headers=_token_headers())
    assert missing.status_code == 404


# ---------------------------------------------------------------------------
# Validate
# ---------------------------------------------------------------------------


def test_validate_bad_decision_400(client):
    inv = _pending_investigation()
    resp = client.post(
        f"/api/cron/investigations/{inv['id']}/validate",
        json={"decision": "maybe"},
        headers=_token_headers(),
    )
    assert resp.status_code == 400


def test_validate_unknown_investigation_404(client):
    resp = client.post(
        "/api/cron/investigations/ghost/validate",
        json={"decision": "approve"},
        headers=_token_headers(),
    )
    assert resp.status_code == 404


def test_validate_wrong_status_409(client):
    inv = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    resp = client.post(
        f"/api/cron/investigations/{inv['id']}/validate",
        json={"decision": "approve"},
        headers=_token_headers(),
    )
    assert resp.status_code == 409
    assert "investigating" in resp.json()["detail"]


def test_reject_archives_immediately(client):
    inv = _pending_investigation()
    resp = client.post(
        f"/api/cron/investigations/{inv['id']}/validate",
        json={"decision": "reject"},
        headers=_token_headers(),
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "archived"
    assert data["archive_reason"] == "rejected"
    assert data["auto_execution"] == "none"
    # Dashboard clean: no longer listed as active
    assert inv_mod.list_active_investigations() == []


def test_approve_spawns_correction_for_existing_job(client, monkeypatch):
    inv = _pending_investigation(job_id="job1")
    monkeypatch.setattr(
        jobs_mod, "load_jobs", lambda: [{"id": "job1", "name": "Job One"}]
    )

    executed = threading.Event()
    calls = {}

    def fake_execute(inv_id, job):
        calls["inv_id"] = inv_id
        calls["job"] = job
        executed.set()

    monkeypatch.setattr(scheduler_mod, "_execute_correction", fake_execute)

    resp = client.post(
        f"/api/cron/investigations/{inv['id']}/validate",
        json={"decision": "approve"},
        headers=_token_headers(),
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "approved"
    assert data["auto_execution"] == "spawned"
    assert executed.wait(timeout=5), "correction thread never ran"
    assert calls["inv_id"] == inv["id"]
    assert calls["job"]["id"] == "job1"


def test_approve_with_missing_job_archives_as_execution_failed(client, monkeypatch):
    inv = _pending_investigation(job_id="ghost-job")
    monkeypatch.setattr(jobs_mod, "load_jobs", lambda: [{"id": "other"}])

    resp = client.post(
        f"/api/cron/investigations/{inv['id']}/validate",
        json={"decision": "approve"},
        headers=_token_headers(),
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["auto_execution"] == "job_missing"
    assert data["status"] == "archived"
    assert data["archive_reason"] == "execution_failed"
    # Dashboard clean: nothing stuck in 'approved'
    assert inv_mod.list_active_investigations() == []


def test_double_validation_blocked_with_409(client, monkeypatch):
    """Re-clicking approve after a decision must 409, not double-spawn."""
    inv = _pending_investigation(job_id="job1")
    monkeypatch.setattr(jobs_mod, "load_jobs", lambda: [{"id": "job1"}])
    monkeypatch.setattr(scheduler_mod, "_execute_correction", lambda *a: None)

    first = client.post(
        f"/api/cron/investigations/{inv['id']}/validate",
        json={"decision": "approve"},
        headers=_token_headers(),
    )
    assert first.status_code == 200
    second = client.post(
        f"/api/cron/investigations/{inv['id']}/validate",
        json={"decision": "approve"},
        headers=_token_headers(),
    )
    assert second.status_code == 409
