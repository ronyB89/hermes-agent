"""Unit tests for the scheduler side of the auto-investigation pipeline.

Exercises the trigger guard (_maybe_trigger_investigation), the report
parser, and the error-log collector's tolerance for timezone-aware
timestamps (the naive/aware mix crashed the original uncommitted pipeline
on 2026-05-30).
"""

import threading

import pytest

import cron.investigations as inv_mod
import cron.scheduler as scheduler_mod


@pytest.fixture(autouse=True)
def isolated_store(tmp_path, monkeypatch):
    cron_dir = tmp_path / "cron"
    monkeypatch.setattr(inv_mod, "_CRON_DIR", cron_dir)
    monkeypatch.setattr(inv_mod, "INVESTIGATIONS_FILE", cron_dir / "investigations.json")
    yield


@pytest.fixture
def captured_run(monkeypatch):
    """Replace _run_investigation with a recorder so no agent ever spawns."""
    ran = threading.Event()
    calls = []

    def fake_run(inv, job, error, output, adapters=None, loop=None):
        calls.append({"inv": inv, "job": job, "error": error, "output": output})
        ran.set()

    monkeypatch.setattr(scheduler_mod, "_run_investigation", fake_run)
    return ran, calls


# ---------------------------------------------------------------------------
# _maybe_trigger_investigation
# ---------------------------------------------------------------------------


def test_trigger_creates_investigation_and_runs_thread(captured_run):
    ran, calls = captured_run
    job = {"id": "job1", "name": "Job One", "last_run_at": "2026-06-05T10:00:00+02:00"}

    scheduler_mod._maybe_trigger_investigation(job, "boom", "some output")

    assert ran.wait(timeout=5), "investigation thread never ran"
    assert calls[0]["error"] == "boom"
    active = inv_mod.get_active_investigation_for_job("job1")
    assert active is not None
    assert active["status"] == "investigating"
    assert active["last_error"] == "boom"


def test_trigger_respects_auto_investigate_false(captured_run):
    ran, _calls = captured_run
    job = {"id": "job1", "name": "Job One", "auto_investigate": False}

    scheduler_mod._maybe_trigger_investigation(job, "boom", "")

    assert not ran.wait(timeout=0.5)
    assert inv_mod.load_investigations() == []


def test_trigger_respects_cooldown(captured_run):
    ran, calls = captured_run
    job = {"id": "job1", "name": "Job One"}

    scheduler_mod._maybe_trigger_investigation(job, "first failure", "")
    assert ran.wait(timeout=5)
    ran.clear()

    # Second failure within the 30-min cooldown → no new investigation
    scheduler_mod._maybe_trigger_investigation(job, "second failure", "")
    assert not ran.wait(timeout=0.5)
    assert len(calls) == 1
    assert len(inv_mod.load_investigations()) == 1


def test_trigger_never_raises(monkeypatch):
    """A storage explosion must not propagate into the scheduler tick."""
    def boom(*_a, **_k):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(inv_mod, "create_investigation", boom)
    job = {"id": "job1", "name": "Job One"}
    scheduler_mod._maybe_trigger_investigation(job, "err", "")  # must not raise


def test_trigger_skips_jobs_without_id(captured_run):
    ran, _calls = captured_run
    scheduler_mod._maybe_trigger_investigation({"name": "no id"}, "err", "")
    assert not ran.wait(timeout=0.5)
    assert inv_mod.load_investigations() == []


# ---------------------------------------------------------------------------
# _parse_investigation_report
# ---------------------------------------------------------------------------


def test_parse_report_extracts_four_sections():
    response = (
        "### 1. Cause racine\nLe disque est plein.\n\n"
        "### 2. Action corrective\nNettoyer /tmp.\n\n"
        "### 3. Criticité\nurgent | risque de blocage total\n\n"
        "### 4. Infos manquantes\nAucune.\n"
    )
    report = scheduler_mod._parse_investigation_report(response)
    assert report["root_cause"] == "Le disque est plein."
    assert report["action"] == "Nettoyer /tmp."
    assert report["criticality"] == "urgent"
    assert "risque de blocage total" in report["criticality_reason"]
    assert report["missing_info"] == "Aucune."


def test_parse_report_defaults_on_unstructured_response():
    report = scheduler_mod._parse_investigation_report("plain text, no sections")
    assert report["root_cause"].startswith("plain text")
    assert report["criticality"] == "à planifier"
    assert report["action"] == "Voir le rapport complet."


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("mineur — cosmétique", "mineur"),
        ("à planifier", "à planifier"),
        ("URGENT", "urgent"),
    ],
)
def test_parse_report_criticality_levels(raw, expected):
    response = (
        "### 1. Cause racine\nrc\n### 2. Action corrective\nfix\n"
        f"### 3. Criticité\n{raw}\n### 4. Infos manquantes\nrien\n"
    )
    # 'URGENT' is uppercased in the response; the parser lowercases it
    assert scheduler_mod._parse_investigation_report(response)["criticality"] == expected


# ---------------------------------------------------------------------------
# _collect_error_logs — timezone robustness
# ---------------------------------------------------------------------------


def _write_errors_log(monkeypatch, tmp_path, content):
    home = tmp_path / "hermes_home"
    (home / "logs").mkdir(parents=True)
    (home / "logs" / "errors.log").write_text(content, encoding="utf-8")
    monkeypatch.setattr(scheduler_mod, "_get_hermes_home", lambda: home)


def test_collect_error_logs_with_aware_failed_run_at(monkeypatch, tmp_path):
    _write_errors_log(
        monkeypatch, tmp_path,
        "2026-06-05 10:01:00,000 ERROR something broke\n"
        "2026-06-05 23:00:00,000 ERROR unrelated later failure\n",
    )
    # timezone-aware timestamp must not raise (naive/aware crash of 2026-05-30)
    out = scheduler_mod._collect_error_logs("2026-06-05T10:00:00+02:00", window_minutes=5)
    assert "something broke" in out


def test_collect_error_logs_without_failed_run_at_returns_tail(monkeypatch, tmp_path):
    _write_errors_log(monkeypatch, tmp_path, "line ERROR one\nline ERROR two\n")
    out = scheduler_mod._collect_error_logs(None)
    assert "two" in out


def test_collect_error_logs_missing_file(monkeypatch, tmp_path):
    home = tmp_path / "empty_home"
    home.mkdir()
    monkeypatch.setattr(scheduler_mod, "_get_hermes_home", lambda: home)
    assert scheduler_mod._collect_error_logs("2026-06-05T10:00:00+02:00") == ""
