"""Live-bash proof that session-identity vars don't leak through the snapshot.

The terminal environment registry keys every top-level agent on
task_id="default", so all gateway sessions share ONE LocalEnvironment and ONE
on-disk snapshot. The snapshot is sourced before each command; before the
filter in ``BaseEnvironment._snapshot_export_cmd`` a ``HERMES_SESSION_*``
value captured during one session's turn overrode the per-session Popen env
of every other session (live incident 2026-06-06: a cron investigation's HAR
session was created on another mission's Discord thread via this path).

These tests run real bash through LocalEnvironment to prove the filter works
end-to-end, and that ordinary user exports still persist as designed.
"""

import pytest

from tools.environments.local import LocalEnvironment

_SESSION_VARS = (
    "HERMES_SESSION_THREAD_ID",
    "HERMES_SESSION_KEY",
    "HERMES_CRON_AUTO_DELIVER_THREAD_ID",
)


@pytest.fixture
def env(tmp_path, monkeypatch):
    # The test process env must not carry the vars itself: _make_run_env
    # merges os.environ into the Popen env, which would mask the snapshot
    # round-trip we are testing.
    for var in _SESSION_VARS:
        monkeypatch.delenv(var, raising=False)

    e = LocalEnvironment(cwd=str(tmp_path), timeout=30)
    e.init_session()
    if not e._snapshot_ready:
        pytest.skip("bash snapshot unavailable on this host")
    yield e
    e.cleanup()


def test_session_vars_do_not_persist_across_commands(env):
    # A command in the shared shell exports session-identity vars (as another
    # session's turn or a stray script would)...
    r1 = env.execute(
        "export HERMES_SESSION_THREAD_ID=999888777 "
        "HERMES_SESSION_KEY=agent:main:discord:thread:999888777:999888777 "
        "HERMES_CRON_AUTO_DELIVER_THREAD_ID=999888777"
    )
    assert r1["returncode"] == 0

    # ...but the snapshot re-dump filters them: the next command must not see
    # them (before the fix, the sourced snapshot re-imposed them and they
    # overrode the per-session Popen env).
    r2 = env.execute(
        'echo "[${HERMES_SESSION_THREAD_ID:-unset}]'
        '[${HERMES_SESSION_KEY:-unset}]'
        '[${HERMES_CRON_AUTO_DELIVER_THREAD_ID:-unset}]"'
    )
    assert "[unset][unset][unset]" in r2["output"]


def test_snapshot_file_never_contains_session_vars(env):
    env.execute("export HERMES_SESSION_THREAD_ID=999888777")

    with open(env._snapshot_path, encoding="utf-8") as f:
        content = f.read()
    assert "HERMES_SESSION_THREAD_ID" not in content


def test_ordinary_exports_still_persist(env):
    # The filter must not break the snapshot's purpose: regular exports keep
    # persisting across commands.
    env.execute("export MY_PERSISTED_MARKER=alive")
    r = env.execute('echo "<${MY_PERSISTED_MARKER:-lost}>"')
    assert "<alive>" in r["output"]
