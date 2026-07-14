"""Unit tests for cron.discord_forum — publishing investigation reports to the
Discord cron-investigation forum.

No real network call is ever made: every test injects a fake ``request_fn``.
Storage isolation comes from the global conftest HERMES_HOME redirect, and the
suite-wide DISCORD_BOT_TOKEN scrub keeps the default token path token-free.
"""

import json

import pytest

import cron.investigations as inv_mod
import cron.discord_forum as df
from hermes_constants import get_hermes_home


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeDiscord:
    """Records Discord REST calls and returns canned thread/message ids."""

    def __init__(self, *, fail_create=False, fail_followup_on=None):
        self.calls = []
        self.fail_create = fail_create
        self.fail_followup_on = fail_followup_on or set()
        self._followup_idx = 0

    def __call__(self, method, path, token, params=None, body=None, timeout=15):
        self.calls.append({"method": method, "path": path, "token": token, "body": body})
        if path.endswith("/threads"):
            if self.fail_create:
                raise RuntimeError("Discord API error 403: forbidden")
            return {"id": "thread_111", "message": {"id": "msg_222"}}
        # follow-up message
        idx = self._followup_idx
        self._followup_idx += 1
        if idx in self.fail_followup_on:
            raise RuntimeError("Discord API error 500: server error")
        return {"id": f"msg_follow_{idx}"}

    @property
    def thread_posts(self):
        return [c for c in self.calls if c["path"].endswith("/threads")]

    @property
    def followups(self):
        return [c for c in self.calls if c["path"].endswith("/messages")]


def _make_report(raw=None, **fields):
    report = {
        "root_cause": "rc",
        "action": "fix",
        "criticality": "urgent",
        "criticality_reason": "boom",
        "missing_info": "Aucune.",
    }
    report.update(fields)
    if raw is not None:
        report["raw_response"] = raw
    return report


def _pending_investigation(job_name="ics-bridge-sync", raw=None, **fields):
    inv = inv_mod.create_investigation("job1", job_name, "2026-06-05T10:00:00+02:00")
    inv_mod.set_report(inv["id"], _make_report(raw=raw, **fields))
    return inv["id"]


# ---------------------------------------------------------------------------
# Pure helpers — title
# ---------------------------------------------------------------------------


def test_extract_agent_title_from_h1():
    report = _make_report(raw="# Timeout ICS non géré\n\n### 1. Cause racine\n…")
    assert df.extract_agent_title(report) == "Timeout ICS non géré"


def test_extract_agent_title_skips_numbered_sections():
    report = _make_report(raw="### 1. Cause racine\nLe disque est plein.")
    assert df.extract_agent_title(report) == ""


def test_build_title_uses_job_and_agent_title():
    report = _make_report(raw="## Lecture ICS expirée")
    assert df.build_post_title("ics-bridge-sync", report, "inv_x") == (
        "ics-bridge-sync — Lecture ICS expirée"
    )


def test_build_title_fallback_to_root_cause():
    report = _make_report(root_cause="Le endpoint distant a expiré (timeout 30s)")
    title = df.build_post_title("ics-bridge-sync", report, "inv_x")
    assert title == "ics-bridge-sync — Le endpoint distant a expiré (timeout 30s)"


def test_build_title_fallback_to_inv_id():
    report = _make_report(root_cause="")
    report.pop("raw_response", None)
    assert df.build_post_title("job-x", report, "inv_abc123") == "job-x — inv_abc123"


def test_build_title_capped_at_100_chars():
    report = _make_report(raw="# " + "z" * 200)
    title = df.build_post_title("jobname", report, "inv_x")
    assert len(title) <= df.DISCORD_MAX_THREAD_NAME
    assert title.endswith("…")


# ---------------------------------------------------------------------------
# Pure helpers — chunking & limits
# ---------------------------------------------------------------------------


def test_chunk_short_text_single_chunk():
    assert df.chunk_text("hello") == ["hello"]


def test_chunk_respects_limit_and_preserves_content():
    body = "\n".join(f"line {i}" for i in range(1000))
    chunks = df.chunk_text(body, limit=2000)
    assert len(chunks) > 1
    assert all(len(c) <= 2000 for c in chunks)
    # No word lost — only the boundary whitespace used to split differs, so
    # rejoining the chunks with a newline reconstructs the original tokens.
    assert "\n".join(chunks).split() == body.split()


def test_chunk_hard_splits_oversized_single_line():
    body = "x" * 5000  # no boundary at all
    chunks = df.chunk_text(body, limit=2000)
    assert all(len(c) <= 2000 for c in chunks)
    assert "".join(chunks) == body


def test_build_forum_messages_safety_net_chunks_with_notice():
    # The synthesis normally fits in one message; force the defensive chunker
    # with a tiny limit to prove it never truncates silently.
    title, chunks = df.build_forum_messages(
        "job", _make_report(), "inv_x", limit=200
    )
    assert len(chunks) > 1
    assert "suite dans les messages suivants" in chunks[0]
    assert all(len(c) <= 200 for c in chunks)


def test_build_forum_messages_single_chunk_no_notice():
    title, chunks = df.build_forum_messages("job", _make_report(), "inv_x")
    assert len(chunks) == 1
    assert "suite dans les messages suivants" not in chunks[0]
    assert len(chunks[0]) <= df.DISCORD_MAX_MESSAGE


def test_synthesis_is_short_and_points_to_dashboard():
    report = _make_report(
        root_cause="Cause détaillée.",
        action="Faire X.",
        criticality="urgent",
        criticality_reason="Service indisponible.",
    )
    md = df.render_report_synthesis("ics-bridge-sync", report, "inv_42")
    assert "ics-bridge-sync" in md          # job present
    assert "Statut" in md and "🔴 urgent" in md
    assert "Cause racine probable" in md
    assert "Impact" in md
    assert "Plan proposé" in md and "Action proposée" not in md
    assert "dashboard H² uniquement" in md and "inv_42" in md
    assert len(md) <= df.DISCORD_MAX_MESSAGE


def test_synthesis_does_not_dump_full_raw_report():
    # The raw agent report must NOT be poured verbatim into the forum post.
    marker = "RAWDUMPMARKER " * 200
    md = df.render_report_synthesis("job", _make_report(raw=marker), "inv_x")
    assert "RAWDUMPMARKER" not in md


def test_synthesis_trims_long_fields():
    long_cause = "z" * 5000
    md = df.render_report_synthesis("job", _make_report(root_cause=long_cause), "inv_x")
    assert "[…]" in md
    assert len(md) <= df.DISCORD_MAX_MESSAGE


def test_post_body_carries_no_discord_action_wording():
    inv_id = _pending_investigation()
    fake = FakeDiscord()
    df.post_investigation_report(inv_id, channel_id="c", request_fn=fake, token="tok")
    content = fake.thread_posts[0]["body"]["message"]["content"]
    # Decision wording must point ONLY to the dashboard, never to a Discord
    # reaction/button.
    assert "dashboard H²" in content
    assert "👍" not in content
    assert "réagis" not in content.lower() and "bouton" not in content.lower()


# ---------------------------------------------------------------------------
# Orchestration primitive — happy path
# ---------------------------------------------------------------------------


def test_post_creates_thread_and_persists_metadata():
    inv_id = _pending_investigation(raw="# Mon titre\n\nrapport court")
    fake = FakeDiscord()

    updated = df.post_investigation_report(
        inv_id, channel_id="chan_9", request_fn=fake, token="tok"
    )

    assert len(fake.thread_posts) == 1
    body = fake.thread_posts[0]["body"]
    assert body["name"] == "ics-bridge-sync — Mon titre"
    # Starter message is the synthesis, not the raw report body.
    content = body["message"]["content"]
    assert "Cause racine probable" in content
    assert "dashboard H² uniquement" in content

    assert updated["discord_thread_id"] == "thread_111"
    assert updated["discord_message_id"] == "msg_222"
    assert updated["discord_forum_channel_id"] == "chan_9"
    assert updated["discord_posted_at"] is not None
    assert updated["discord_post_error"] is None
    # Forum is informative only — status untouched.
    assert updated["status"] == "pending_validation"


def test_post_sends_followups_when_synthesis_overflows(monkeypatch):
    # Defensive safety net: if the synthesis ever needs multiple messages, the
    # follow-ups must land in the created thread (never the forum parent).
    inv_id = _pending_investigation()
    monkeypatch.setattr(
        df, "build_forum_messages", lambda *a, **k: ("T", ["c1", "c2", "c3"])
    )
    fake = FakeDiscord()

    df.post_investigation_report(inv_id, channel_id="c", request_fn=fake, token="tok")

    assert len(fake.thread_posts) == 1
    assert len(fake.followups) == 2
    assert all("thread_111/messages" in c["path"] for c in fake.followups)


def test_open_investigation_thread_persists_gateway_session_for_watchdog():
    inv = inv_mod.create_investigation(
        "job1", "ics-bridge-sync", "2026-06-05T10:00:00+02:00", last_error="boom"
    )
    fake = FakeDiscord()

    updated = df.open_investigation_thread(
        inv["id"], channel_id="chan_9", request_fn=fake, token="tok"
    )

    assert updated is not None
    assert updated["discord_thread_id"] == "thread_111"
    sessions_path = get_hermes_home() / "sessions" / "sessions.json"
    data = json.loads(sessions_path.read_text(encoding="utf-8"))
    key = "agent:main:discord:thread:thread_111:thread_111"
    assert key in data
    assert data[key]["origin"]["chat_id"] == "thread_111"
    assert data[key]["origin"]["thread_id"] == "thread_111"
    assert data[key]["origin"]["parent_chat_id"] == "chan_9"
    assert data[key]["origin"]["chat_name"].startswith("investigation - ics-bridge-sync")


# ---------------------------------------------------------------------------
# Idempotence
# ---------------------------------------------------------------------------


def test_post_is_idempotent_on_replay():
    inv_id = _pending_investigation(raw="rapport")
    fake = FakeDiscord()

    df.post_investigation_report(inv_id, channel_id="c", request_fn=fake, token="tok")
    # Replay (e.g. scheduler re-run / set_report retried)
    fake2 = FakeDiscord()
    df.post_investigation_report(inv_id, channel_id="c", request_fn=fake2, token="tok")

    assert len(fake.thread_posts) == 1
    assert fake2.calls == []  # second call never hit Discord


# ---------------------------------------------------------------------------
# Non-blocking failure
# ---------------------------------------------------------------------------


def test_discord_failure_is_non_blocking_and_recorded():
    inv_id = _pending_investigation(raw="rapport")
    fake = FakeDiscord(fail_create=True)

    updated = df.post_investigation_report(
        inv_id, channel_id="c", request_fn=fake, token="tok"
    )

    assert updated["discord_thread_id"] is None
    assert updated["discord_post_error"]
    assert "403" in updated["discord_post_error"]
    # Investigation stays pending_validation — decision still on the dashboard.
    assert updated["status"] == "pending_validation"
    assert inv_mod.list_active_investigations()[0]["id"] == inv_id


def test_failed_post_can_be_retried():
    inv_id = _pending_investigation(raw="rapport")
    df.post_investigation_report(
        inv_id, channel_id="c", request_fn=FakeDiscord(fail_create=True), token="tok"
    )
    # Retry now succeeds and clears the error marker.
    ok = FakeDiscord()
    updated = df.post_investigation_report(
        inv_id, channel_id="c", request_fn=ok, token="tok"
    )
    assert updated["discord_thread_id"] == "thread_111"
    assert updated["discord_post_error"] is None
    assert len(ok.thread_posts) == 1


def test_followup_failure_records_warning_but_keeps_thread(monkeypatch):
    inv_id = _pending_investigation()
    monkeypatch.setattr(
        df, "build_forum_messages", lambda *a, **k: ("T", ["c1", "c2"])
    )
    fake = FakeDiscord(fail_followup_on={0})

    updated = df.post_investigation_report(
        inv_id, channel_id="c", request_fn=fake, token="tok"
    )

    # Thread + starter created and persisted despite a follow-up failing.
    assert updated["discord_thread_id"] == "thread_111"
    assert updated["discord_post_error"]
    assert "500" in updated["discord_post_error"]


def test_no_token_records_error_without_calling_discord():
    inv_id = _pending_investigation(raw="rapport")
    # request_fn omitted; default token path resolves to None (conftest scrub).
    updated = df.post_investigation_report(inv_id, channel_id="c")
    assert updated["discord_thread_id"] is None
    assert "DISCORD_BOT_TOKEN" in updated["discord_post_error"]


def test_missing_report_skips_without_posting_and_records_error():
    inv = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    fake = FakeDiscord()
    updated = df.post_investigation_report(
        inv["id"], channel_id="c", request_fn=fake, token="tok"
    )
    assert fake.calls == []
    assert updated["discord_thread_id"] is None
    # Not silent anymore: the live incident of 2026-06-06 (report dropped,
    # forum skipped, zero trace) must be visible on the record.
    assert "no report at post time" in updated["discord_post_error"]


def test_unknown_investigation_returns_none():
    fake = FakeDiscord()
    assert df.post_investigation_report("inv_nope", request_fn=fake, token="tok") is None
    assert fake.calls == []


# ---------------------------------------------------------------------------
# Dedicated thread opened at investigation start (T0)
# ---------------------------------------------------------------------------


def _fresh_investigation(job_name="h2-dashboard-watchdog", last_error="exit 42"):
    return inv_mod.create_investigation(
        "job1", job_name, "2026-06-05T10:00:00+02:00", last_error=last_error
    )


def test_build_opening_title_format_and_cap():
    assert df.build_opening_title("h2-dashboard-watchdog", "inv_56c26949d825") == (
        "investigation - h2-dashboard-watchdog - 56c26949"
    )
    long_title = df.build_opening_title("j" * 200, "inv_abc")
    assert len(long_title) <= df.DISCORD_MAX_THREAD_NAME


def test_open_thread_creates_post_and_persists_metadata():
    inv = _fresh_investigation()
    fake = FakeDiscord()

    updated = df.open_investigation_thread(
        inv["id"], channel_id="chan_9", request_fn=fake, token="tok"
    )

    assert len(fake.thread_posts) == 1
    body = fake.thread_posts[0]["body"]
    assert body["name"].startswith("investigation - h2-dashboard-watchdog - ")
    content = body["message"]["content"]
    assert "investigation ouverte" in content
    assert "exit 42" in content
    assert "dashboard H² uniquement" in content

    assert updated["discord_thread_id"] == "thread_111"
    assert updated["discord_message_id"] == "msg_222"
    assert updated["discord_forum_channel_id"] == "chan_9"
    # The report is NOT published yet — posted_at/report id stay empty.
    assert updated["discord_report_message_id"] is None
    assert updated["discord_posted_at"] is None
    assert updated["status"] == "investigating"


def test_open_thread_is_idempotent():
    inv = _fresh_investigation()
    df.open_investigation_thread(
        inv["id"], channel_id="c", request_fn=FakeDiscord(), token="tok"
    )
    fake2 = FakeDiscord()
    df.open_investigation_thread(
        inv["id"], channel_id="c", request_fn=fake2, token="tok"
    )
    assert fake2.calls == []


def test_open_thread_failure_is_non_blocking_and_recorded():
    inv = _fresh_investigation()
    updated = df.open_investigation_thread(
        inv["id"], channel_id="c",
        request_fn=FakeDiscord(fail_create=True), token="tok",
    )
    assert updated["discord_thread_id"] is None
    assert "403" in updated["discord_post_error"]
    assert updated["status"] == "investigating"


def test_report_lands_as_followup_in_preopened_thread():
    # T0: dedicated thread opened. T1: report → follow-up in the SAME thread,
    # no second forum post.
    inv = _fresh_investigation()
    df.open_investigation_thread(
        inv["id"], channel_id="c", request_fn=FakeDiscord(), token="tok"
    )
    inv_mod.set_report(inv["id"], _make_report())

    fake = FakeDiscord()
    updated = df.post_investigation_report(
        inv["id"], channel_id="c", request_fn=fake, token="tok"
    )

    assert fake.thread_posts == []          # no new thread
    assert len(fake.followups) == 1
    assert "thread_111/messages" in fake.followups[0]["path"]
    assert "Cause racine probable" in fake.followups[0]["body"]["content"]

    assert updated["discord_thread_id"] == "thread_111"
    assert updated["discord_report_message_id"] == "msg_follow_0"
    assert updated["discord_posted_at"] is not None
    assert updated["discord_post_error"] is None

    # Replay: report already published → no Discord call.
    fake2 = FakeDiscord()
    df.post_investigation_report(
        inv["id"], channel_id="c", request_fn=fake2, token="tok"
    )
    assert fake2.calls == []


def test_report_followup_failure_is_retryable():
    inv = _fresh_investigation()
    df.open_investigation_thread(
        inv["id"], channel_id="c", request_fn=FakeDiscord(), token="tok"
    )
    inv_mod.set_report(inv["id"], _make_report())

    # First report attempt fails — error recorded, no report id, no posted_at.
    failed = df.post_investigation_report(
        inv["id"], channel_id="c",
        request_fn=FakeDiscord(fail_followup_on={0}), token="tok",
    )
    assert failed["discord_report_message_id"] is None
    assert failed["discord_posted_at"] is None
    assert "500" in failed["discord_post_error"]

    # Retry succeeds and clears the marker.
    updated = df.post_investigation_report(
        inv["id"], channel_id="c", request_fn=FakeDiscord(), token="tok"
    )
    assert updated["discord_report_message_id"] == "msg_follow_0"
    assert updated["discord_post_error"] is None


def test_recovered_report_carries_recovery_badge():
    inv = _fresh_investigation()
    inv_mod.auto_archive_recovered_jobs(["job1"])  # archived before the report
    inv_mod.set_report(inv["id"], _make_report())  # late report still attaches

    fake = FakeDiscord()
    df.post_investigation_report(
        inv["id"], channel_id="c", request_fn=fake, token="tok"
    )
    content = fake.thread_posts[0]["body"]["message"]["content"]
    assert "Job auto-rétabli" in content


def test_legacy_posted_record_is_not_reposted():
    # Records published before the dedicated-thread flow carry thread_id +
    # posted_at but no report_message_id — a replay must not re-post.
    inv_id = _pending_investigation(raw="rapport")
    inv_mod.set_discord_post(
        inv_id, channel_id="c", thread_id="t_old", message_id="m_old",
        posted_at="2026-06-01T00:00:00+02:00",
    )
    fake = FakeDiscord()
    df.post_investigation_report(
        inv_id, channel_id="c", request_fn=fake, token="tok"
    )
    assert fake.calls == []


# ---------------------------------------------------------------------------
# Recovery note
# ---------------------------------------------------------------------------


def test_recovery_note_posted_in_thread_and_idempotent():
    inv = _fresh_investigation()
    df.open_investigation_thread(
        inv["id"], channel_id="c", request_fn=FakeDiscord(), token="tok"
    )
    inv_mod.auto_archive_recovered_jobs(["job1"])

    fake = FakeDiscord()
    updated = df.post_recovery_note(inv["id"], request_fn=fake, token="tok")

    assert len(fake.followups) == 1
    assert "thread_111/messages" in fake.followups[0]["path"]
    assert "Job rétabli" in fake.followups[0]["body"]["content"]
    assert updated["discord_recovery_note_message_id"] == "msg_follow_0"

    fake2 = FakeDiscord()
    df.post_recovery_note(inv["id"], request_fn=fake2, token="tok")
    assert fake2.calls == []


def test_recovery_note_without_thread_is_noop():
    inv = _fresh_investigation()
    inv_mod.auto_archive_recovered_jobs(["job1"])
    fake = FakeDiscord()
    updated = df.post_recovery_note(inv["id"], request_fn=fake, token="tok")
    assert fake.calls == []
    assert updated["discord_recovery_note_message_id"] is None


def test_recovery_note_preserves_prior_post_error():
    inv = _fresh_investigation()
    df.open_investigation_thread(
        inv["id"], channel_id="c", request_fn=FakeDiscord(), token="tok"
    )
    inv_mod.set_discord_post(inv["id"], error="report attempt failed earlier")

    df.post_recovery_note(inv["id"], request_fn=FakeDiscord(), token="tok")

    rec = inv_mod.get_investigation(inv["id"])
    assert rec["discord_recovery_note_message_id"] is not None
    # The informative note must not clear the report's failed-attempt marker.
    assert rec["discord_post_error"] == "report attempt failed earlier"


# ---------------------------------------------------------------------------
# Security — token never leaked into stored error
# ---------------------------------------------------------------------------


def test_stored_error_is_token_scrubbed():
    inv_id = _pending_investigation(raw="rapport")

    def leaky(method, path, token, params=None, body=None, timeout=15):
        raise RuntimeError("Authorization: Bot SUPERSECRETTOKEN failed")

    updated = df.post_investigation_report(
        inv_id, channel_id="c", request_fn=leaky, token="tok"
    )
    assert "SUPERSECRETTOKEN" not in updated["discord_post_error"]
    assert "***" in updated["discord_post_error"]


# ---------------------------------------------------------------------------
# investigations.set_discord_post directly
# ---------------------------------------------------------------------------


def test_set_discord_post_only_writes_provided_fields():
    inv = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    inv_mod.set_discord_post(inv["id"], channel_id="c", error="boom")
    rec = inv_mod.get_investigation(inv["id"])
    assert rec["discord_forum_channel_id"] == "c"
    assert rec["discord_post_error"] == "boom"
    assert rec["discord_thread_id"] is None

    # Success clears the prior error.
    inv_mod.set_discord_post(inv["id"], thread_id="t1", message_id="m1")
    rec = inv_mod.get_investigation(inv["id"])
    assert rec["discord_thread_id"] == "t1"
    assert rec["discord_post_error"] is None


def test_create_investigation_has_discord_defaults():
    inv = inv_mod.create_investigation("job1", "Job One", "2026-06-05T10:00:00+02:00")
    for key in (
        "discord_forum_channel_id",
        "discord_thread_id",
        "discord_message_id",
        "discord_report_message_id",
        "discord_recovery_note_message_id",
        "discord_posted_at",
        "discord_post_error",
    ):
        assert inv[key] is None
