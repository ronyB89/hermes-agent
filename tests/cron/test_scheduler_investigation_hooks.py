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
import cron.discord_forum as df_mod


# ---------------------------------------------------------------------------
# _run_investigation — forum publish on EVERY exit path + session is kept alive
# ---------------------------------------------------------------------------


_SUCCESS_REPORT_MD = (
    "### 1. Cause racine\nLe disque est plein.\n\n"
    "### 2. Action corrective\nNettoyer /tmp.\n\n"
    "### 3. Criticité\nurgent\n\n"
    "### 4. Infos manquantes\nAucune.\n"
)


class _FakeInvestAgent:
    """Stand-in for the investigator AIAgent.

    Records whether it was closed (must NOT happen) vs. had its clients
    released (the kept-alive path). ``behavior`` selects success/failure;
    ``on_run`` lets a test inject a mid-flight event (e.g. the job recovering
    while the agent is still working). ``last_prompt`` captures the
    orchestration prompt for assertions.
    """

    behavior = "success"
    on_run = None
    last_prompt = None
    instances: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.closed = False
        self.released = False
        self.interrupted = False
        _FakeInvestAgent.instances.append(self)

    def run_conversation(self, prompt):
        _FakeInvestAgent.last_prompt = prompt
        if _FakeInvestAgent.on_run:
            _FakeInvestAgent.on_run()
        if _FakeInvestAgent.behavior == "fail":
            raise RuntimeError("agent boom")
        return {"completed": True, "failed": False, "final_response": _SUCCESS_REPORT_MD}

    def close(self):
        self.closed = True

    def release_clients(self):
        self.released = True

    def interrupt(self, message=None):
        self.interrupted = True


@pytest.fixture
def run_investigation_env(monkeypatch):
    """Wire _run_investigation to fakes: no real agent, no real delivery, a
    forum-post recorder that captures the report at publish time, and a fake
    thread opener that records T0 openings."""
    _FakeInvestAgent.instances = []
    _FakeInvestAgent.behavior = "success"
    _FakeInvestAgent.on_run = None
    _FakeInvestAgent.last_prompt = None

    posted = []
    opened = []

    def fake_post(inv_id, **kwargs):
        rec = inv_mod.get_investigation(inv_id)
        posted.append({
            "inv_id": inv_id,
            "report": (rec or {}).get("report"),
            "status": (rec or {}).get("status"),
        })
        return rec

    def fake_open(inv_id, **kwargs):
        opened.append(inv_id)
        inv_mod.set_discord_post(
            inv_id, channel_id="chan_t", thread_id="thread_t0", message_id="m_t0"
        )
        return inv_mod.get_investigation(inv_id)

    monkeypatch.setattr(df_mod, "post_investigation_report", fake_post)
    monkeypatch.setattr(df_mod, "open_investigation_thread", fake_open)
    monkeypatch.setattr(scheduler_mod, "_deliver_result", lambda *a, **k: None)

    import run_agent
    import hermes_cli.runtime_provider as _rp
    import hermes_constants as _hc

    monkeypatch.setattr(run_agent, "AIAgent", _FakeInvestAgent)
    monkeypatch.setattr(
        _rp, "resolve_runtime_provider",
        lambda **k: {"api_key": "x", "base_url": None, "provider": None, "api_mode": None},
    )
    monkeypatch.setattr(_hc, "parse_reasoning_effort", lambda s: None)
    return {"posted": posted, "opened": opened}


def test_run_investigation_success_posts_synthesis_and_keeps_session(run_investigation_env):
    posted = run_investigation_env["posted"]
    _FakeInvestAgent.behavior = "success"

    inv = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    scheduler_mod._run_investigation(inv, {"id": "job1", "name": "Job One"}, "boom", "out")

    # Dedicated forum thread opened at T0 and the HAR session bound to it.
    assert run_investigation_env["opened"] == [inv["id"]]
    assert "--thread-id thread_t0" in _FakeInvestAgent.last_prompt

    # Forum synthesis published with the parsed report.
    assert len(posted) == 1
    assert posted[0]["status"] == "pending_validation"
    assert posted[0]["report"]["root_cause"] == "Le disque est plein."

    # Investigator session kept ALIVE: never close(), only release_clients().
    agent = _FakeInvestAgent.instances[-1]
    assert agent.closed is False
    assert agent.released is True


def test_run_investigation_fallback_posts_synthesis_and_keeps_session(run_investigation_env):
    posted = run_investigation_env["posted"]
    _FakeInvestAgent.behavior = "fail"

    inv = inv_mod.create_investigation("job2", "Job Two", "2026-06-05T10:00:00+02:00")
    scheduler_mod._run_investigation(inv, {"id": "job2", "name": "Job Two"}, "boom", "out")

    # Even on agent failure, a fallback report is stored AND published to the
    # forum so the journal records that an investigation was opened.
    assert len(posted) == 1
    assert posted[0]["status"] == "pending_validation"
    assert posted[0]["report"]["root_cause"].startswith(
        "L'investigation automatique a échoué"
    )

    # Failure path must NOT kill the investigator session either.
    agent = _FakeInvestAgent.instances[-1]
    assert agent.closed is False
    assert agent.released is True


def test_run_investigation_report_survives_mid_flight_recovery(run_investigation_env):
    # The live race of 2026-06-06 (inv_56c26949d825): the job recovers (next
    # 5-min tick) while the investigation agent is still working — the
    # auto-archive used to turn set_report into a silent no-op and the forum
    # post into a silent skip. Now: report attached to the archived record,
    # synthesis still published.
    env = run_investigation_env
    _FakeInvestAgent.behavior = "success"
    _FakeInvestAgent.on_run = (
        lambda: inv_mod.auto_archive_recovered_jobs(["job9"])
    )

    inv = inv_mod.create_investigation("job9", "Job Nine", "2026-06-05T10:00:00+02:00")
    scheduler_mod._run_investigation(inv, {"id": "job9", "name": "Job Nine"}, "boom", "out")

    rec = inv_mod.get_investigation(inv["id"])
    assert rec["status"] == "archived"
    assert rec["archive_reason"] == "job_recovered"
    assert rec["report"]["root_cause"] == "Le disque est plein."
    assert rec["report_after_recovery"] is True

    # The forum synthesis was still published — recovery closes the incident,
    # not the journal.
    assert len(env["posted"]) == 1
    assert env["posted"][0]["report"]["root_cause"] == "Le disque est plein."
    assert env["posted"][0]["status"] == "archived"


@pytest.fixture(autouse=True)
def investigations_enabled(monkeypatch):
    """Opt back into the trigger — the global conftest disables it suite-wide
    (HERMES_CRON_AUTO_INVESTIGATE=0) so failing-job tests never spawn agents.
    Storage isolation comes from the conftest HERMES_HOME redirect."""
    monkeypatch.setenv("HERMES_CRON_AUTO_INVESTIGATE", "1")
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


def test_trigger_respects_global_kill_switch(captured_run, monkeypatch):
    """HERMES_CRON_AUTO_INVESTIGATE=0 (the test-suite default set by
    conftest) must veto investigations regardless of job settings."""
    ran, _calls = captured_run
    monkeypatch.setenv("HERMES_CRON_AUTO_INVESTIGATE", "0")
    job = {"id": "job1", "name": "Job One", "auto_investigate": True}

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
# _build_hermes_orchestration_prompt — HAR session creation command
# ---------------------------------------------------------------------------


_MATERIALS = {
    "error": "/tmp/x-error.txt",
    "output": "/tmp/x-output.txt",
    "job": "/tmp/x-job.json",
    "history": "/tmp/x-history.txt",
    "logs": "/tmp/x-logs.txt",
}


def test_orchestration_prompt_scrubs_session_env_for_har_creation():
    # Without a dedicated forum thread (Discord down/unconfigured), the HAR
    # session is created WITHOUT a thread. The shared terminal snapshot can
    # carry HERMES_SESSION_THREAD_ID/KEY from another session's turn and
    # create-har-session.sh falls back on them to pick the tmux thread
    # bracket — the prompt must scrub both so a cron investigation never
    # inherits another mission's Discord thread.
    prompt = scheduler_mod._build_hermes_orchestration_prompt(
        "Job One", "inv_abc123def456", _MATERIALS, "/tmp/report.md"
    )
    assert (
        "env -u HERMES_SESSION_THREAD_ID -u HERMES_SESSION_KEY "
        "bash ~/.hermes/skills/autonomous-ai-agents/har-session/scripts/"
        "create-har-session.sh inv-abc123de" in prompt
    )
    assert "--thread-id" not in prompt


def test_orchestration_prompt_binds_har_session_to_dedicated_thread():
    # With the investigation's dedicated forum thread opened at T0, the HAR
    # session is bound to it explicitly — --thread-id beats any ambient env.
    prompt = scheduler_mod._build_hermes_orchestration_prompt(
        "Job One", "inv_abc123def456", _MATERIALS, "/tmp/report.md",
        har_thread_id="1512999000111222333",
    )
    assert (
        "create-har-session.sh inv-abc123de --thread-id 1512999000111222333"
        in prompt
    )
    assert "env -u HERMES_SESSION_THREAD_ID" not in prompt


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
