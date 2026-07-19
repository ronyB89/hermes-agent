"""Non-regression: a test run must never write the real ~/.hermes install.

Incident 2026-07-19. A 40-file pytest run (all files in ONE process, which
bypassed the per-file subprocess isolation of scripts/run_tests_parallel.py)
rewrote the operator's real ~/.hermes/config.yaml:

    model.default   gpt-5.6-sol                -> anthropic/claude-sonnet-4.6
    model.provider  openai-codex               -> anthropic
    model.base_url  https://chatgpt.com/...    -> https://api.anthropic.com

and persisted 8 fake messages into the real ~/.hermes/state.db under the
synthetic session id "session-key".

Mechanism, in three links:

1. Several modules snapshot ``get_hermes_home()`` into a module-level
   constant at IMPORT time -- cli._hermes_home (cli.py:180),
   hermes_state.DEFAULT_DB_PATH (hermes_state.py:123),
   tui_gateway.server._hermes_home (tui_gateway/server.py:41).
   Collection imports those modules before any fixture runs, so the
   per-test HERMES_HOME fixture in conftest.py cannot move them.

2. hermes_cli.model_switch.resolve_persist_behavior() returns True by
   default, so a /model switch with neither --global nor --session still
   persists to config.yaml.

3. tui_gateway.server._persist_model_switch() then calls the real
   cli.save_config_value(), which resolves its path from the frozen
   cli._hermes_home -- i.e. the real install.

These tests assert the invariant that closes link 1. They are written to be
*safe under regression*: every check that could cause a write asserts its
precondition first, so a broken isolation fails the test instead of
reproducing the damage.
"""

import hashlib
import os
import types
from pathlib import Path

import pytest
import yaml

REAL_HERMES_HOME = Path(os.path.expanduser("~/.hermes")).resolve()


def _fingerprint(path: Path):
    """(mtime_ns, size, sha256) for a file, or None if absent."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return (st.st_mtime_ns, st.st_size, hashlib.sha256(path.read_bytes()).hexdigest())


def test_hermes_home_env_is_not_the_real_install():
    """The guard in conftest.pytest_configure must have pinned HERMES_HOME."""
    from hermes_constants import get_hermes_home

    assert os.environ.get("HERMES_HOME"), "HERMES_HOME must be set during tests"
    env_home = Path(os.environ["HERMES_HOME"]).resolve()
    resolved_home = Path(get_hermes_home()).resolve()
    assert env_home != REAL_HERMES_HOME
    assert REAL_HERMES_HOME not in env_home.parents
    assert resolved_home != REAL_HERMES_HOME
    assert REAL_HERMES_HOME not in resolved_home.parents
    assert (resolved_home / "config.yaml").is_file(), (
        "The hermetic home must seed config.yaml so save_config_value() cannot "
        "fall back to the repository's cli-config.yaml."
    )


@pytest.mark.parametrize(
    "module_name, attr, is_dir",
    [
        ("cli", "_hermes_home", True),
        ("hermes_state", "DEFAULT_DB_PATH", False),
        ("tui_gateway.server", "_hermes_home", True),
    ],
)
def test_import_time_home_snapshots_do_not_point_at_real_install(
    module_name, attr, is_dir
):
    """The import-time snapshots -- link 1 of the incident -- must be hermetic.

    This is the check that would have caught the 2026-07-19 incident before
    it touched anything.
    """
    module = pytest.importorskip(module_name)
    snapshot = Path(getattr(module, attr)).resolve()
    owner = snapshot if is_dir else snapshot.parent

    assert owner != REAL_HERMES_HOME and REAL_HERMES_HOME not in owner.parents, (
        f"{module_name}.{attr} resolves to {snapshot}, inside the REAL "
        f"install {REAL_HERMES_HOME}. HERMES_HOME was not pinned before this "
        f"module was imported -- writes will hit the operator's live data."
    )


def test_bare_session_db_does_not_open_the_real_state_db():
    """A bare SessionDB() -- the pattern that wrote the 8 fake messages."""
    import hermes_state

    default = Path(hermes_state.DEFAULT_DB_PATH).resolve()
    assert default != (REAL_HERMES_HOME / "state.db")
    assert default.parent != REAL_HERMES_HOME


def test_persist_model_switch_cannot_reach_the_real_config():
    """Replay the exact write that corrupted the operator's config.yaml.

    Uses the incident's literal payload. Asserts the real config.yaml AND the
    repo's fallback cli-config.yaml are both byte-identical afterwards.
    """
    import cli
    from tui_gateway import server

    # ---- preconditions: bail out BEFORE writing if isolation is broken ----
    frozen_home = Path(cli._hermes_home).resolve()
    assert frozen_home != REAL_HERMES_HOME and REAL_HERMES_HOME not in frozen_home.parents, (
        f"cli._hermes_home is inside the real install ({frozen_home}); refusing to "
        f"run the write and corrupt it."
    )

    real_config = REAL_HERMES_HOME / "config.yaml"
    # save_config_value() falls back to the repo's cli-config.yaml when the
    # user config does not exist (cli.py:3631-3633) -- so that file is a
    # second possible casualty and gets fingerprinted too.
    repo_config = Path(cli.__file__).parent / "cli-config.yaml"

    before_real = _fingerprint(real_config)
    before_repo = _fingerprint(repo_config)

    # The write must land in an existing user config inside the temp home,
    # otherwise the repo fallback above is selected.
    target_config = frozen_home / "config.yaml"
    target_config.parent.mkdir(parents=True, exist_ok=True)
    target_config.write_text(
        "model:\n"
        "  default: sentinel-model\n"
        "  provider: sentinel-provider\n"
        "  model_slots:\n"
        "    fast: sentinel-fast\n",
        encoding="utf-8",
    )

    # ---- the incident payload, verbatim ----
    result = types.SimpleNamespace(
        new_model="anthropic/claude-sonnet-4.6",
        target_provider="anthropic",
        base_url="https://api.anthropic.com",
    )
    server._persist_model_switch(result)

    # It landed in the throwaway home...
    saved = yaml.safe_load(target_config.read_text())
    assert saved["model"]["default"] == "anthropic/claude-sonnet-4.6"
    assert saved["model"]["provider"] == "anthropic"
    assert saved["model"]["base_url"] == "https://api.anthropic.com"
    # ...without destroying sibling keys (#48305 regression stays covered).
    assert saved["model"]["model_slots"] == {"fast": "sentinel-fast"}

    # ...and the real install is untouched, byte for byte.
    assert _fingerprint(real_config) == before_real, (
        "REGRESSION: _persist_model_switch wrote the REAL "
        f"{real_config}. This is the 2026-07-19 incident reproducing."
    )
    assert _fingerprint(repo_config) == before_repo, (
        f"REGRESSION: _persist_model_switch wrote the repo fallback {repo_config}."
    )
