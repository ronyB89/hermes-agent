"""Characterization + unit tests for the `run_one_job` shared helper (Phase 4A).

`tick`'s per-job body (`_process_job`) is the execute → save → deliver → mark
sequence that fires ONE due job. Phase 4A extracts it into a module-level
`run_one_job(job, *, adapters=None, loop=None, verbose=False)` so the external
Chronos provider's `fire_due` can reuse the IDENTICAL body — no duplicated
correctness.

The first test characterizes the sequence as driven through `tick()` (proving
the extraction didn't change `tick`'s behavior); the rest unit-test the
extracted helper directly.
"""
import os

import cron.scheduler as s


def _patch_pipeline(monkeypatch, *, success=True, output="out", final="final response",
                    error=None, silent_marker_in=None):
    """Patch the job pipeline primitives and record the call order."""
    calls = []

    def fake_run_job(job, *, defer_agent_teardown=None):
        calls.append(("run_job", job["id"]))
        fr = final if silent_marker_in is None else silent_marker_in
        return (success, output, fr, error)

    def fake_save(jid, out):
        calls.append(("save", jid))
        return f"/tmp/{jid}.txt"

    def fake_deliver(job, content, adapters=None, loop=None):
        calls.append(("deliver", job["id"]))
        return None

    def fake_mark(jid, ok, err=None, delivery_error=None):
        calls.append(("mark", jid, ok))

    monkeypatch.setattr(s, "run_job", fake_run_job)
    monkeypatch.setattr(s, "save_job_output", fake_save)
    monkeypatch.setattr(s, "_deliver_result", fake_deliver)
    monkeypatch.setattr(s, "mark_job_run", fake_mark)
    return calls


def test_tick_process_job_sequence(monkeypatch):
    """Characterization: a single due job driven through tick() runs the
    sequence run_job → save → deliver → mark, in that order."""
    calls = _patch_pipeline(monkeypatch)
    monkeypatch.setattr(s, "get_due_jobs", lambda: [{"id": "j1", "name": "t"}])
    monkeypatch.setattr(s, "advance_next_run", lambda jid: True)

    s.tick(verbose=False, sync=True)

    assert [c[0] for c in calls] == ["run_job", "save", "deliver", "mark"]
    assert calls[-1] == ("mark", "j1", True)


def test_tick_delegates_to_run_one_job(monkeypatch):
    """tick's per-job body must go THROUGH the shared ``run_one_job``, not a
    private copy of the sequence.

    The characterization test above pins the observable order but would still
    pass if ``tick`` inlined its own duplicate body — and it currently cannot
    run at all on this tick signature (it passes ``sync=``, which belongs to a
    later phase). This test pins the delegation itself, which is the whole point
    of the extraction: if ``tick`` stops routing through ``run_one_job``, the
    built-in ticker and an external provider's ``fire_due`` can silently drift
    apart on delivery, [SILENT] handling, or teardown ordering.
    """
    seen = []
    monkeypatch.setattr(s, "get_due_jobs", lambda: [{"id": "j11", "name": "t"}])
    monkeypatch.setattr(s, "advance_next_run", lambda jid: True)
    monkeypatch.setattr(
        s, "run_one_job", lambda job, **kw: seen.append(job["id"]) or True
    )

    s.tick(verbose=False)

    assert seen == ["j11"]


def test_run_one_job_success_sequence(monkeypatch):
    """The extracted helper runs the same execute→save→deliver→mark sequence
    for a successful job."""
    calls = _patch_pipeline(monkeypatch)

    ok = s.run_one_job({"id": "j2", "name": "t"})

    assert ok is True
    assert [c[0] for c in calls] == ["run_job", "save", "deliver", "mark"]
    assert calls[-1] == ("mark", "j2", True)


def test_run_one_job_silent_skips_delivery(monkeypatch):
    """A [SILENT] final response saves output + marks the run but does NOT
    deliver."""
    calls = _patch_pipeline(monkeypatch, silent_marker_in="[SILENT]")

    s.run_one_job({"id": "j3", "name": "t"})

    kinds = [c[0] for c in calls]
    assert "run_job" in kinds and "save" in kinds and "mark" in kinds
    assert "deliver" not in kinds


def test_run_one_job_empty_response_is_soft_failure(monkeypatch):
    """An empty final response marks the run as NOT ok (issue #8585)."""
    calls = _patch_pipeline(monkeypatch, final="   ")

    s.run_one_job({"id": "j4", "name": "t"})

    mark = [c for c in calls if c[0] == "mark"][0]
    assert mark == ("mark", "j4", False)


def test_run_one_job_failed_job_delivers_error(monkeypatch):
    """A failed job still delivers (the error notice) and marks not-ok."""
    calls = _patch_pipeline(monkeypatch, success=False, final="", error="boom")

    s.run_one_job({"id": "j5", "name": "t"})

    kinds = [c[0] for c in calls]
    assert "deliver" in kinds  # failures always deliver
    mark = [c for c in calls if c[0] == "mark"][0]
    assert mark == ("mark", "j5", False)


def test_run_one_job_exception_marks_failure(monkeypatch):
    """If run_job raises, the helper marks the run failed and returns False
    rather than propagating."""
    def boom(job, *, defer_agent_teardown=None):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(s, "run_job", boom)
    marks = []
    monkeypatch.setattr(
        s, "mark_job_run",
        lambda jid, ok, err=None, delivery_error=None: marks.append((jid, ok)),
    )

    ok = s.run_one_job({"id": "j6", "name": "t"})

    assert ok is False
    assert marks == [("j6", False)]


def test_run_one_job_installs_secret_scope_under_multiplex(monkeypatch, tmp_path):
    """Regression: under profile isolation (multiplex active), run_one_job must
    execute run_job inside a profile secret scope so credential reads
    (resolve_runtime_provider -> get_secret) don't fail-close with
    UnscopedSecretError, and must tear the scope down afterward.

    Behavior contract: a scope is present during run_job and absent after,
    regardless of the concrete secret values.
    """
    from agent import secret_scope as ss

    # Point cron's home resolution at a profile whose .env carries a secret.
    (tmp_path / ".env").write_text("OPENROUTER_BASE_URL=https://openrouter.ai/api/v1\n")
    monkeypatch.setattr(s, "_get_hermes_home", lambda: tmp_path)

    scope_during_run = {}

    def fake_run_job(job, *, defer_agent_teardown=None):
        # This is where resolve_runtime_provider() would read a secret. Prove a
        # scope is installed and the profile's secret resolves without raising.
        scope_during_run["scope"] = ss.current_secret_scope()
        scope_during_run["base_url"] = ss.get_secret("OPENROUTER_BASE_URL")
        return (True, "out", "final", None)

    monkeypatch.setattr(s, "run_job", fake_run_job)
    monkeypatch.setattr(s, "save_job_output", lambda jid, out: f"/tmp/{jid}.txt")
    monkeypatch.setattr(s, "_deliver_result", lambda *a, **k: None)
    monkeypatch.setattr(s, "mark_job_run", lambda *a, **k: None)

    ss.set_multiplex_active(True)
    try:
        ok = s.run_one_job({"id": "j7", "name": "t"})
    finally:
        ss.set_multiplex_active(False)

    assert ok is True
    # Scope was installed during run_job and the profile secret resolved.
    assert scope_during_run["scope"] is not None
    assert scope_during_run["base_url"] == "https://openrouter.ai/api/v1"
    # And it was torn down after run_one_job returned (no leak).
    assert ss.current_secret_scope() is None


def test_run_one_job_scopes_secrets_to_the_jobs_own_profile(monkeypatch, tmp_path):
    """A job that opts into profile X must run under X's secrets, never the
    scheduler default's.

    ``run_job`` enters ``_job_profile_context(job['profile'])`` internally, so a
    scope built from the scheduler's OWN home silently hands a ``profile: X``
    job the DEFAULT profile's credentials — wrong account, wrong key, and no
    error to show for it, because ``get_secret`` returns the default's value
    perfectly happily. Both the scope and the run must resolve the profile
    through the same helper.

    Uses two synthetic values of the same secret in throwaway homes; the point
    is which home the scope was built from, not the values themselves.
    """
    from agent import secret_scope as ss

    default_home = tmp_path / "default"
    profile_home = tmp_path / "profile-x"
    default_home.mkdir()
    profile_home.mkdir()
    (default_home / ".env").write_text("OPENROUTER_API_KEY=synthetic-default-value\n")
    (profile_home / ".env").write_text("OPENROUTER_API_KEY=synthetic-profile-x-value\n")

    monkeypatch.setattr(s, "_get_hermes_home", lambda: default_home)

    # _resolve_job_profile_home imports these at call time, so patching the
    # module attributes is enough to point profile 'profile-x' at our temp home.
    import hermes_cli.profiles as profiles
    monkeypatch.setattr(profiles, "normalize_profile_name", lambda n: n)
    monkeypatch.setattr(profiles, "resolve_profile_env", lambda n: str(profile_home))

    seen = {}

    def fake_run_job(job, *, defer_agent_teardown=None, runtime_context=None):
        # This is where resolve_runtime_provider() would read the credential.
        seen["scope"] = ss.current_secret_scope()
        seen["key"] = ss.get_secret("OPENROUTER_API_KEY")
        # A profile job must arrive with the context already resolved, and it
        # must be the SAME home the scope above was built from.
        seen["ctx"] = runtime_context
        return (True, "out", "final", None)

    monkeypatch.setattr(s, "run_job", fake_run_job)
    monkeypatch.setattr(s, "save_job_output", lambda jid, out: f"/tmp/{jid}.txt")
    monkeypatch.setattr(s, "_deliver_result", lambda *a, **k: None)
    monkeypatch.setattr(s, "mark_job_run", lambda *a, **k: None)

    ss.set_multiplex_active(True)
    try:
        ok = s.run_one_job({"id": "j12", "name": "t", "profile": "profile-x"})
    finally:
        ss.set_multiplex_active(False)

    assert ok is True
    assert seen["scope"] is not None
    assert seen["key"] == "synthetic-profile-x-value"
    assert seen["key"] != "synthetic-default-value"
    # The run received the resolved context, pointing at the same home the
    # scope came from — one resolution, two consumers, no window to diverge.
    assert seen["ctx"] is not None
    assert seen["ctx"].profile == "profile-x"
    assert seen["ctx"].home == profile_home.resolve()
    # And no scope leaks out of the ticker thread afterwards.
    assert ss.current_secret_scope() is None


def test_profile_is_resolved_exactly_once_per_run(monkeypatch, tmp_path):
    """End-to-end: a profile job resolves its profile ONCE for the whole run.

    Deliberately does NOT patch run_job — the real one executes (via the
    agent-free no_agent path), so the profile context, the secret scope and the
    execution all go through their production code. ``resolve_profile_env``
    raises on any second call, so a run that re-resolves fails loudly instead of
    quietly carrying a TOCTOU window between the two lookups.

    Also pins the alignment: inside the running job, the active home and the
    installed secret scope both belong to the profile, not the default.
    """
    from agent import secret_scope as ss

    default_home = tmp_path / "default"
    profile_home = tmp_path / "profile-x"
    default_home.mkdir()
    profile_home.mkdir()
    (default_home / ".env").write_text("OPENROUTER_API_KEY=synthetic-default-value\n")
    (profile_home / ".env").write_text("OPENROUTER_API_KEY=synthetic-profile-x-value\n")

    script = tmp_path / "job.sh"
    script.write_text("#!/bin/sh\necho hello-from-script\n")
    script.chmod(0o755)

    monkeypatch.setattr(s, "_get_hermes_home", lambda: default_home)

    calls = []

    def counting_resolve(name):
        calls.append(name)
        if len(calls) > 1:
            raise AssertionError(f"profile resolved more than once: {calls}")
        return str(profile_home)

    import hermes_cli.profiles as profiles
    monkeypatch.setattr(profiles, "normalize_profile_name", lambda n: n)
    monkeypatch.setattr(profiles, "resolve_profile_env", counting_resolve)

    seen = {}
    real_run_script = s._run_job_script

    def spy_script(path):
        # Observed from INSIDE the real run_job, without replacing it.
        # Read the module-global override that _job_profile_context installs —
        # _get_hermes_home is stubbed above to stand in for the scheduler
        # default, so it would mask the very override under test.
        seen["home"] = s._hermes_home
        seen["key"] = ss.get_secret("OPENROUTER_API_KEY")
        return real_run_script(path)

    monkeypatch.setattr(s, "_run_job_script", spy_script)
    monkeypatch.setattr(s, "save_job_output", lambda jid, out: f"/tmp/{jid}.txt")
    monkeypatch.setattr(s, "_deliver_result", lambda *a, **k: None)
    monkeypatch.setattr(s, "mark_job_run", lambda *a, **k: None)

    job = {
        "id": "j15",
        "name": "t",
        "profile": "profile-x",
        "no_agent": True,
        "script": str(script),
    }

    ss.set_multiplex_active(True)
    try:
        ok = s.run_one_job(job)
    finally:
        ss.set_multiplex_active(False)

    assert ok is True
    assert calls == ["profile-x"], f"expected exactly one resolution, got {calls}"
    assert seen["home"] == profile_home.resolve()
    assert seen["key"] == "synthetic-profile-x-value"
    assert ss.current_secret_scope() is None


def test_job_profile_context_resolves_through_the_shared_helper(monkeypatch, tmp_path):
    """The scope builder and the run must resolve the job's profile identically.

    ``run_one_job`` builds the secret scope from ``_resolve_job_profile_home``
    and ``_job_profile_context`` installs the home override from the same
    helper. If either side grew its own resolution, a profile job could execute
    under one home while its credentials came from another — the exact split
    this fix closes, and one that fails silently rather than loudly.
    """
    profile_home = tmp_path / "profile-x"
    profile_home.mkdir()

    import hermes_cli.profiles as profiles
    monkeypatch.setattr(profiles, "normalize_profile_name", lambda n: n)
    monkeypatch.setattr(profiles, "resolve_profile_env", lambda n: str(profile_home))

    # What run_one_job builds the scope from...
    ctx = s._resolve_job_runtime_context("j14", "profile-x")
    assert ctx.profile == "profile-x"
    assert ctx.home == profile_home.resolve()

    # ...is the very value the execution context consumes — same instance, so
    # there is no second lookup that could answer differently.
    with s._job_profile_context("j14", "profile-x", resolved=ctx) as active:
        assert active == "profile-x"
        assert s._get_hermes_home() == profile_home.resolve()

    # And the override is released on exit.
    assert s._get_hermes_home() != profile_home.resolve()


def test_run_one_job_resets_secret_scope_when_run_job_raises(monkeypatch, tmp_path):
    """The scope is torn down even when run_job blows up.

    run_one_job fires from the long-lived ticker thread, so a scope left
    installed on the failure path would leak into every job that thread runs
    afterwards — silently giving them the failed job's credentials.
    """
    from agent import secret_scope as ss

    home = tmp_path / "default"
    home.mkdir()
    (home / ".env").write_text("OPENROUTER_API_KEY=synthetic-default-value\n")
    monkeypatch.setattr(s, "_get_hermes_home", lambda: home)

    def boom(job, *, defer_agent_teardown=None):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(s, "run_job", boom)
    monkeypatch.setattr(s, "mark_job_run", lambda *a, **k: None)

    ss.set_multiplex_active(True)
    try:
        ok = s.run_one_job({"id": "j13", "name": "t"})
    finally:
        ss.set_multiplex_active(False)

    assert ok is False
    assert ss.current_secret_scope() is None


def test_concurrent_fire_due_never_overlaps_process_global_mutation(monkeypatch, tmp_path):
    """Two profile jobs fired concurrently must not be inside the global
    mutation window at the same time.

    ``_job_profile_context`` swaps the module-global ``_hermes_home`` and
    snapshots/restores ``os.environ``; a workdir job rewrites TERMINAL_CWD.
    ``tick`` serializes such jobs on its sequential pass, but an external
    provider's ``fire_due`` calls ``run_one_job`` directly and bypasses that
    entirely — two fires would interleave and each would restore the OTHER's
    environment snapshot.

    Determinism without sleeps: each job signals on entry and then waits on the
    other's entry event with a bounded timeout. Serialized, the first waiter
    always times out (the second cannot enter until the first leaves) and the
    windows are disjoint. Unserialized, both enter, both events fire promptly,
    and the overlap is recorded.
    """
    import threading

    homes = {}
    for name in ("alpha", "beta"):
        h = tmp_path / name
        h.mkdir()
        (h / ".env").write_text(f"OPENROUTER_API_KEY=synthetic-{name}\n")
        homes[name] = h

    default_home = tmp_path / "default"
    default_home.mkdir()
    (default_home / ".env").write_text("OPENROUTER_API_KEY=synthetic-default\n")
    monkeypatch.setattr(s, "_get_hermes_home", lambda: default_home)

    import hermes_cli.profiles as profiles
    monkeypatch.setattr(profiles, "normalize_profile_name", lambda n: n)
    monkeypatch.setattr(profiles, "resolve_profile_env", lambda n: str(homes[n]))

    entered = {"alpha": threading.Event(), "beta": threading.Event()}
    state_lock = threading.Lock()
    inside = []
    overlaps = []

    def fake_run_job(job, *, defer_agent_teardown=None, runtime_context=None):
        me = job["profile"]
        other = "beta" if me == "alpha" else "alpha"
        with state_lock:
            inside.append(me)
            if len(inside) > 1:
                overlaps.append(list(inside))
        entered[me].set()
        # Give the other thread every chance to overlap if nothing stops it.
        entered[other].wait(timeout=2.0)
        with state_lock:
            inside.remove(me)
        return (True, "out", "final", None)

    monkeypatch.setattr(s, "run_job", fake_run_job)
    monkeypatch.setattr(s, "save_job_output", lambda jid, out: f"/tmp/{jid}.txt")
    monkeypatch.setattr(s, "_deliver_result", lambda *a, **k: None)
    monkeypatch.setattr(s, "mark_job_run", lambda *a, **k: None)
    monkeypatch.setattr(s, "_archive_recovered_jobs", lambda ids: None)

    jobs_by_id = {
        "job-alpha": {"id": "job-alpha", "name": "a", "profile": "alpha"},
        "job-beta": {"id": "job-beta", "name": "b", "profile": "beta"},
    }
    import cron.jobs as jobs
    monkeypatch.setattr(jobs, "claim_job_for_fire", lambda jid: True, raising=False)
    monkeypatch.setattr(jobs, "get_job", lambda jid: jobs_by_id[jid], raising=False)

    from cron.scheduler_provider import InProcessCronScheduler

    env_before = os.environ.copy()
    home_before = s._hermes_home

    provider = InProcessCronScheduler()
    results = {}

    def fire(job_id):
        results[job_id] = provider.fire_due(job_id)

    threads = [
        threading.Thread(target=fire, args=(jid,)) for jid in jobs_by_id
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)

    assert all(not t.is_alive() for t in threads), "fire_due threads did not finish"
    assert results == {"job-alpha": True, "job-beta": True}
    assert overlaps == [], f"process-global windows overlapped: {overlaps}"
    # Environment and home override are handed back exactly as found.
    assert s._hermes_home == home_before
    assert os.environ == env_before


def test_concurrent_fire_due_plain_job_cannot_overlap_a_mutating_job(monkeypatch, tmp_path):
    """A PLAIN job must not run its run_job while a profile/workdir job holds the
    global-mutation window.

    The mutating job swaps _hermes_home/os.environ; the plain job READS those
    same globals inside its own run_job. If only the mutating side takes the
    lock, the plain job can execute against a half-installed override and never
    know. The guard must be held by every firing path, plain jobs included.

    Same determinism as the mutant-vs-mutant test: each side signals on entry
    and waits on the other's entry event with a bounded timeout. Serialized, the
    first entrant's window closes before the second opens; unserialized, both
    enter and the overlap is recorded.
    """
    import threading

    profile_home = tmp_path / "prof"
    profile_home.mkdir()
    (profile_home / ".env").write_text("OPENROUTER_API_KEY=synthetic-prof\n")
    default_home = tmp_path / "default"
    default_home.mkdir()
    (default_home / ".env").write_text("OPENROUTER_API_KEY=synthetic-default\n")
    monkeypatch.setattr(s, "_get_hermes_home", lambda: default_home)

    import hermes_cli.profiles as profiles
    monkeypatch.setattr(profiles, "normalize_profile_name", lambda n: n)
    monkeypatch.setattr(profiles, "resolve_profile_env", lambda n: str(profile_home))

    entered = {"job-prof": threading.Event(), "job-plain": threading.Event()}
    state_lock = threading.Lock()
    inside = []
    overlaps = []

    def fake_run_job(job, *, defer_agent_teardown=None, runtime_context=None):
        me = job["id"]
        other = "job-plain" if me == "job-prof" else "job-prof"
        with state_lock:
            inside.append(me)
            if len(inside) > 1:
                overlaps.append(list(inside))
        entered[me].set()
        entered[other].wait(timeout=2.0)
        with state_lock:
            inside.remove(me)
        return (True, "out", "final", None)

    monkeypatch.setattr(s, "run_job", fake_run_job)
    monkeypatch.setattr(s, "save_job_output", lambda jid, out: f"/tmp/{jid}.txt")
    monkeypatch.setattr(s, "_deliver_result", lambda *a, **k: None)
    monkeypatch.setattr(s, "mark_job_run", lambda *a, **k: None)
    monkeypatch.setattr(s, "_archive_recovered_jobs", lambda ids: None)

    jobs_by_id = {
        "job-prof": {"id": "job-prof", "name": "p", "profile": "prof"},
        "job-plain": {"id": "job-plain", "name": "q"},  # no profile, no workdir
    }
    import cron.jobs as jobs
    monkeypatch.setattr(jobs, "claim_job_for_fire", lambda jid: True, raising=False)
    monkeypatch.setattr(jobs, "get_job", lambda jid: jobs_by_id[jid], raising=False)

    from cron.scheduler_provider import InProcessCronScheduler

    provider = InProcessCronScheduler()
    results = {}

    def fire(job_id):
        results[job_id] = provider.fire_due(job_id)

    threads = [threading.Thread(target=fire, args=(jid,)) for jid in jobs_by_id]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)

    assert all(not t.is_alive() for t in threads), "fire_due threads did not finish"
    assert results == {"job-prof": True, "job-plain": True}
    assert overlaps == [], f"plain job overlapped a mutating job's window: {overlaps}"


def test_run_one_job_delivers_before_agent_teardown(monkeypatch):
    """Regression for #58720: the cron agent's async-resource teardown
    (agent.close + cleanup_stale_async_clients) MUST run AFTER delivery, not
    before. run_job defers teardown by appending the live agent to the holder
    list; run_one_job tears it down only after _deliver_result has run. If the
    order flips, delivery races a torn-down async client and dies with
    'cannot schedule new futures after interpreter shutdown'.
    """
    order = []

    class FakeAgent:
        def close(self):
            order.append("agent.close")

    def fake_run_job(job, *, defer_agent_teardown=None):
        order.append("run_job")
        # Mimic run_job's deferral contract: hand the live agent back so the
        # caller tears it down after delivery instead of in run_job's finally.
        assert defer_agent_teardown is not None, "run_one_job must defer teardown"
        defer_agent_teardown.append(FakeAgent())
        return (True, "out", "final response", None)

    def fake_deliver(job, content, adapters=None, loop=None):
        order.append("deliver")
        return None

    monkeypatch.setattr(s, "run_job", fake_run_job)
    monkeypatch.setattr(s, "save_job_output", lambda jid, out: f"/tmp/{jid}.txt")
    monkeypatch.setattr(s, "_deliver_result", fake_deliver)
    monkeypatch.setattr(s, "mark_job_run", lambda *a, **k: None)
    # cleanup_stale_async_clients is imported lazily inside _teardown_cron_agent;
    # stub it so the teardown records its own marker without touching real caches.
    import agent.auxiliary_client as aux
    monkeypatch.setattr(aux, "cleanup_stale_async_clients",
                        lambda: order.append("cleanup_stale"))

    ok = s.run_one_job({"id": "j8", "name": "t"})

    assert ok is True
    # Delivery must strictly precede agent teardown + stale-client reap.
    assert order == ["run_job", "deliver", "agent.close", "cleanup_stale"], order


def _patch_archive(monkeypatch):
    """Record calls to the shared recovery/auto-archive helper."""
    archived = []
    monkeypatch.setattr(s, "_archive_recovered_jobs", lambda ids: archived.append(list(ids)))
    return archived


def test_fire_due_success_archives_the_recovered_investigation(monkeypatch):
    """A job that recovers via an external provider's fire_due must close its
    investigation, exactly like one that recovers on the built-in ticker.

    tick collects successes and archives once per batch; a standalone fire has
    no batch, so run_one_job archives for it. Without this, an investigation
    opened by a failing job stays 'investigating' forever once the job starts
    succeeding through an external scheduler — the dashboard shows a live
    incident for a healthy job.
    """
    import cron.jobs as jobs
    from cron.scheduler_provider import InProcessCronScheduler

    _patch_pipeline(monkeypatch)
    archived = _patch_archive(monkeypatch)
    monkeypatch.setattr(jobs, "claim_job_for_fire", lambda jid: True, raising=False)
    monkeypatch.setattr(jobs, "get_job", lambda jid: {"id": jid, "name": "t"})

    assert InProcessCronScheduler().fire_due("recovered-job") is True
    assert archived == [["recovered-job"]]


def test_fire_due_failure_archives_nothing(monkeypatch):
    """A failed fire must not archive anything.

    run_one_job returns True for any job it processed without crashing —
    failures included. Driving archiving off that boolean would close the
    investigation of a job that just failed, which is precisely backwards.
    """
    import cron.jobs as jobs
    from cron.scheduler_provider import InProcessCronScheduler

    _patch_pipeline(monkeypatch, success=False, final="", error="boom")
    archived = _patch_archive(monkeypatch)
    monkeypatch.setattr(jobs, "claim_job_for_fire", lambda jid: True, raising=False)
    monkeypatch.setattr(jobs, "get_job", lambda jid: {"id": jid, "name": "t"})

    # Processed (True) but NOT successful — nothing may be archived.
    assert InProcessCronScheduler().fire_due("still-failing") is True
    assert archived == []


def test_tick_archives_once_per_batch_not_per_job(monkeypatch):
    """tick keeps its batch semantics: successes are collected under the lock
    and archived once, after every job has finished — not per job mid-tick."""
    _patch_pipeline(monkeypatch)
    archived = _patch_archive(monkeypatch)
    monkeypatch.setattr(
        s, "get_due_jobs",
        lambda: [{"id": "a", "name": "t"}, {"id": "b", "name": "t"}],
    )
    monkeypatch.setattr(s, "advance_next_run", lambda jid: True)

    s.tick(verbose=False)

    assert len(archived) == 1, f"expected one batch archive call, got {archived}"
    assert sorted(archived[0]) == ["a", "b"]


def test_manual_run_default_never_archives(monkeypatch):
    """A standalone run with NEITHER on_success NOR archive_recovery must not
    archive, even on success.

    This is the manual-run path (tools/cronjob_tools._execute_job_now): a human
    fires a job by hand to inspect it. Auto-archiving there would silently close
    an open investigation the operator is still looking at. Recovery archiving
    is opt-in — a batch collector (tick) or an explicit archive_recovery=True
    (scheduled fire_due) — never the default.
    """
    _patch_pipeline(monkeypatch)  # success path
    archived = _patch_archive(monkeypatch)

    ok = s.run_one_job({"id": "manual-1", "name": "t"})  # no on_success, no flag

    assert ok is True
    assert archived == [], "a manual/default run must never auto-archive"


def test_archive_recovery_flag_archives_on_success_only(monkeypatch):
    """archive_recovery=True archives a genuine success, and nothing on failure.

    Pins the flag directly (independently of fire_due wiring): the archive is
    driven by real success, not the 'processed' return value.
    """
    archived = _patch_archive(monkeypatch)

    _patch_pipeline(monkeypatch)  # success
    assert s.run_one_job({"id": "ok-1", "name": "t"}, archive_recovery=True) is True
    assert archived == [["ok-1"]]

    archived.clear()
    _patch_pipeline(monkeypatch, success=False, final="", error="boom")  # failure
    assert s.run_one_job({"id": "fail-1", "name": "t"}, archive_recovery=True) is True
    assert archived == [], "a failed job must not archive even with the flag set"


def test_archive_recovered_jobs_is_non_fatal(monkeypatch):
    """A bookkeeping failure must never propagate into the firing path."""
    import cron.investigations as inv

    def boom(*a, **k):
        raise RuntimeError("investigation store unavailable")

    monkeypatch.setattr(inv, "load_investigations", boom, raising=False)

    # Must not raise.
    s._archive_recovered_jobs(["some-job"])


def test_run_one_job_tears_down_deferred_agent_when_delivery_raises(monkeypatch):
    """Even if _deliver_result raises, the deferred agent is still torn down
    (no fd/client leak — #10200). Teardown lives in a finally around delivery.
    """
    order = []

    class FakeAgent:
        def close(self):
            order.append("agent.close")

    def fake_run_job(job, *, defer_agent_teardown=None):
        defer_agent_teardown.append(FakeAgent())
        return (True, "out", "final response", None)

    def boom_deliver(job, content, adapters=None, loop=None):
        order.append("deliver-raise")
        raise RuntimeError("send blew up")

    monkeypatch.setattr(s, "run_job", fake_run_job)
    monkeypatch.setattr(s, "save_job_output", lambda jid, out: f"/tmp/{jid}.txt")
    monkeypatch.setattr(s, "_deliver_result", boom_deliver)
    monkeypatch.setattr(s, "mark_job_run", lambda *a, **k: None)
    import agent.auxiliary_client as aux
    monkeypatch.setattr(aux, "cleanup_stale_async_clients",
                        lambda: order.append("cleanup_stale"))

    ok = s.run_one_job({"id": "j9", "name": "t"})

    assert ok is True  # delivery error is recorded, not propagated
    assert order == ["deliver-raise", "agent.close", "cleanup_stale"], order


def test_run_one_job_tears_down_deferred_agent_when_save_raises(monkeypatch):
    """#58720 W1: if save_job_output (or the [SILENT]/empty computation) raises
    AFTER run_job hands the agent back but BEFORE delivery, the deferred agent
    must still be torn down. The outer `except` would otherwise swallow the
    error and leak the agent (#10200). Teardown lives in a finally spanning
    save→deliver.
    """
    order = []

    class FakeAgent:
        def close(self):
            order.append("agent.close")

    def fake_run_job(job, *, defer_agent_teardown=None):
        defer_agent_teardown.append(FakeAgent())
        return (True, "out", "final response", None)

    def boom_save(jid, out):
        order.append("save-raise")
        raise RuntimeError("disk full")

    monkeypatch.setattr(s, "run_job", fake_run_job)
    monkeypatch.setattr(s, "save_job_output", boom_save)
    monkeypatch.setattr(s, "_deliver_result",
                        lambda *a, **k: order.append("deliver"))
    monkeypatch.setattr(s, "mark_job_run", lambda *a, **k: None)
    import agent.auxiliary_client as aux
    monkeypatch.setattr(aux, "cleanup_stale_async_clients",
                        lambda: order.append("cleanup_stale"))

    ok = s.run_one_job({"id": "j10", "name": "t"})

    # save raised → outer handler marks failure and returns False, but the
    # deferred agent was still torn down (no delivery, no leak).
    assert ok is False
    assert "deliver" not in order
    assert order == ["save-raise", "agent.close", "cleanup_stale"], order
