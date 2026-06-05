"""Unit tests for cron.investigations — the auto-investigation storage module.

Storage paths are module-level constants resolved at import, so every test
repoints INVESTIGATIONS_FILE/_CRON_DIR at a per-test tempdir.
"""

import json
from datetime import timedelta, timezone

import pytest

import cron.investigations as inv_mod
from hermes_time import now as hermes_now


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    """Point the investigations store at a per-test tempdir."""
    cron_dir = tmp_path / "cron"
    monkeypatch.setattr(inv_mod, "_CRON_DIR", cron_dir)
    monkeypatch.setattr(inv_mod, "INVESTIGATIONS_FILE", cron_dir / "investigations.json")
    yield


def _statuses():
    return {i["id"]: i["status"] for i in inv_mod.load_investigations()}


# ---------------------------------------------------------------------------
# CRUD lifecycle
# ---------------------------------------------------------------------------


def test_create_investigation_initial_record():
    inv = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00", "boom")
    assert inv["id"].startswith("inv_")
    assert inv["status"] == "investigating"
    assert inv["job_id"] == "job1"
    assert inv["last_error"] == "boom"
    stored = inv_mod.get_investigation(inv["id"])
    assert stored == inv


def test_create_supersedes_previous_active_investigation():
    first = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    second = inv_mod.create_investigation("job1", "Job One", "2026-06-05T11:00:00+02:00")
    stored_first = inv_mod.get_investigation(first["id"])
    assert stored_first["status"] == "archived"
    assert stored_first["archive_reason"] == "superseded"
    assert inv_mod.get_investigation(second["id"])["status"] == "investigating"
    active = inv_mod.get_active_investigation_for_job("job1")
    assert active["id"] == second["id"]


def test_set_report_advances_to_pending_validation():
    inv = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    report = {"root_cause": "rc", "action": "fix", "criticality": "urgent"}
    updated = inv_mod.set_report(inv["id"], report)
    assert updated["status"] == "pending_validation"
    assert updated["report"] == report


def test_set_report_ignores_non_investigating_status():
    inv = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    inv_mod.set_report(inv["id"], {"action": "fix"})
    # Second call must not clobber the existing report/status
    again = inv_mod.set_report(inv["id"], {"action": "other"})
    assert again["status"] == "pending_validation"
    assert again["report"] == {"action": "fix"}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_validate_approve_and_reject():
    a = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    b = inv_mod.create_investigation("job2", "Job Two", "2026-06-05T10:00:00+02:00")
    inv_mod.set_report(a["id"], {"action": "fix"})
    inv_mod.set_report(b["id"], {"action": "fix"})

    approved = inv_mod.validate(a["id"], "approve")
    rejected = inv_mod.validate(b["id"], "reject")
    assert approved["status"] == "approved"
    assert approved["decision"] == "approve"
    assert approved["validated_at"] is not None
    assert rejected["status"] == "rejected"


def test_validate_rejects_unknown_decision():
    with pytest.raises(ValueError):
        inv_mod.validate("whatever", "maybe")


def test_validate_requires_pending_validation_status():
    inv = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    # Still 'investigating' — validate must not transition
    same = inv_mod.validate(inv["id"], "approve")
    assert same["status"] == "investigating"
    assert same["decision"] is None


# ---------------------------------------------------------------------------
# Execution result + archive
# ---------------------------------------------------------------------------


def test_set_execution_result_success_archives_as_approved_executed():
    inv = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    done = inv_mod.set_execution_result(inv["id"], True, "all good")
    assert done["status"] == "archived"
    assert done["archive_reason"] == "approved_executed"
    assert done["execution_status"] == "success"
    assert inv_mod.list_active_investigations() == []


def test_set_execution_result_failure_archives_as_execution_failed():
    inv = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    done = inv_mod.set_execution_result(inv["id"], False, "exploded")
    assert done["status"] == "archived"
    assert done["archive_reason"] == "execution_failed"
    assert done["execution_status"] == "failed"


def test_archive_accepts_manual_cleanup_reason():
    inv = inv_mod.create_investigation("ghost-job", "Ghost", "2026-06-05T10:00:00+02:00")
    archived = inv_mod.archive(inv["id"], "manual_cleanup")
    assert archived["status"] == "archived"
    assert archived["archive_reason"] == "manual_cleanup"


def test_archive_rejects_unknown_reason():
    inv = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    with pytest.raises(ValueError):
        inv_mod.archive(inv["id"], "because")


# ---------------------------------------------------------------------------
# Auto-archive of recovered jobs
# ---------------------------------------------------------------------------


def test_auto_archive_recovered_jobs_archives_active_statuses():
    a = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    b = inv_mod.create_investigation("job2", "Job Two", "2026-06-05T10:00:00+02:00")
    c = inv_mod.create_investigation("job3", "Job Three", "2026-06-05T10:00:00+02:00")
    inv_mod.set_report(b["id"], {"action": "fix"})
    inv_mod.set_report(c["id"], {"action": "fix"})
    inv_mod.validate(c["id"], "approve")  # approved

    count = inv_mod.auto_archive_recovered_jobs(["job1", "job2", "job3"])
    assert count == 3
    statuses = _statuses()
    for inv in (a, b, c):
        assert statuses[inv["id"]] == "archived"
        assert inv_mod.get_investigation(inv["id"])["archive_reason"] == "job_recovered"


def test_auto_archive_recovered_jobs_skips_other_jobs_and_empty_list():
    a = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    assert inv_mod.auto_archive_recovered_jobs([]) == 0
    assert inv_mod.auto_archive_recovered_jobs(["unrelated"]) == 0
    assert inv_mod.get_investigation(a["id"])["status"] == "investigating"


# ---------------------------------------------------------------------------
# Cooldown — including the naive/aware datetime mix that crashed the
# original (uncommitted) pipeline on 2026-05-30.
# ---------------------------------------------------------------------------


def test_is_on_cooldown_with_aware_timestamp():
    inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    # created_at is written by hermes_time.now() → timezone-aware
    assert inv_mod.is_on_cooldown("job1", cooldown_minutes=30) is True
    assert inv_mod.is_on_cooldown("other-job", cooldown_minutes=30) is False


def test_is_on_cooldown_with_naive_timestamp_does_not_crash():
    inv = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    items = inv_mod.load_investigations()
    for item in items:
        if item["id"] == inv["id"]:
            # Simulate a record written without timezone info
            item["created_at"] = hermes_now().replace(tzinfo=None).isoformat()
    inv_mod.save_investigations(items)
    assert inv_mod.is_on_cooldown("job1", cooldown_minutes=30) is True


def test_is_on_cooldown_expires():
    inv = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    items = inv_mod.load_investigations()
    for item in items:
        if item["id"] == inv["id"]:
            item["created_at"] = (
                hermes_now().astimezone(timezone.utc) - timedelta(minutes=45)
            ).isoformat()
    inv_mod.save_investigations(items)
    assert inv_mod.is_on_cooldown("job1", cooldown_minutes=30) is False


# ---------------------------------------------------------------------------
# Storage robustness
# ---------------------------------------------------------------------------


def test_load_returns_empty_on_missing_or_corrupt_file():
    assert inv_mod.load_investigations() == []
    inv_mod._ensure_dirs()
    inv_mod.INVESTIGATIONS_FILE.write_text("{not json", encoding="utf-8")
    assert inv_mod.load_investigations() == []


def test_save_writes_atomic_json_with_updated_at():
    inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    raw = json.loads(inv_mod.INVESTIGATIONS_FILE.read_text(encoding="utf-8"))
    assert "investigations" in raw and "updated_at" in raw
    assert len(raw["investigations"]) == 1
