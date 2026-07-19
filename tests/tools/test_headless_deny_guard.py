"""Targeted tests for the headless "no human present" deny posture of
``check_all_command_guards`` (Patch A / P0, re-introduced after revert
4d9c7ea96).

Scope is the LOCAL-safe slice only:
  * the ``headless_deny`` keyword-only argument and the HERMES_HEADLESS_DENY
    env var BLOCK dangerous commands in a non-interactive context;
  * operator override HERMES_HEADLESS_DENY=0;
  * regressions guarded: hardline floor, sudo-stdin floor, container exemption,
    safe commands, and the pre-existing cron-deny message (byte-for-byte).

These tests do NOT touch mini_swe_runner (upstream, out of scope).
"""

import os

import pytest

from tools import approval
from tools.approval import check_all_command_guards

_DANGEROUS = "rm -rf /tmp/somedir"   # matches "recursive delete", not hardline
_SAFE = "echo hello world"
_HARDLINE = "rm -rf /"               # unconditional floor
_SUDO_STDIN = "echo pw | sudo -S whoami"   # sudo password-guess floor

# Every env var that can steer the guard's branch selection.
_MANAGED = (
    "HERMES_HEADLESS_DENY", "HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION",
    "HERMES_EXEC_ASK", "HERMES_YOLO_MODE", "HERMES_CRON_SESSION",
    "HERMES_SESSION_PLATFORM", "SUDO_PASSWORD",
)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    saved = {k: os.environ.get(k) for k in _MANAGED}
    for k in _MANAGED:
        os.environ.pop(k, None)
    # Deterministic baseline independent of any local config.yaml:
    monkeypatch.setattr(approval, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval, "_get_approval_mode", lambda: "manual")
    yield
    for k in _MANAGED:
        if saved[k] is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = saved[k]


# --- Default (no posture) behavior is preserved --------------------------

def test_headless_default_auto_approves_dangerous():
    # No posture, no interactive context -> existing behavior (auto-approve).
    res = check_all_command_guards(_DANGEROUS, "local")
    assert res["approved"] is True


# --- headless_deny kwarg ------------------------------------------------

def test_headless_deny_kwarg_blocks_dangerous():
    res = check_all_command_guards(_DANGEROUS, "local", headless_deny=True)
    assert res["approved"] is False
    assert "headless run" in res["message"]
    assert "BLOCKED" in res["message"]


def test_headless_deny_kwarg_allows_safe():
    # Only *dangerous* commands are refused; safe shell still runs.
    res = check_all_command_guards(_SAFE, "local", headless_deny=True)
    assert res["approved"] is True


# --- HERMES_HEADLESS_DENY env var ---------------------------------------

def test_headless_deny_env_blocks_dangerous():
    os.environ["HERMES_HEADLESS_DENY"] = "1"
    res = check_all_command_guards(_DANGEROUS, "local")
    assert res["approved"] is False
    assert "headless run" in res["message"]


def test_operator_override_zero_reenables_auto_approve():
    # Operator explicitly accepts the risk -> env=0 disables the env posture.
    os.environ["HERMES_HEADLESS_DENY"] = "0"
    res = check_all_command_guards(_DANGEROUS, "local")
    assert res["approved"] is True


def test_explicit_kwarg_wins_over_env_zero():
    # runner_deny = headless_deny OR env. An explicit headless_deny=True caller
    # still blocks even if the env opts out (the caller's intent governs).
    os.environ["HERMES_HEADLESS_DENY"] = "0"
    res = check_all_command_guards(_DANGEROUS, "local", headless_deny=True)
    assert res["approved"] is False


# --- Floors are unconditional (NOT regressed) ---------------------------

def test_hardline_still_blocks_without_posture():
    res = check_all_command_guards(_HARDLINE, "local")
    assert res["approved"] is False
    assert res.get("hardline") is True


def test_hardline_still_blocks_with_posture():
    res = check_all_command_guards(_HARDLINE, "local", headless_deny=True)
    assert res["approved"] is False
    assert res.get("hardline") is True


def test_sudo_stdin_floor_still_blocks():
    # No SUDO_PASSWORD set (popped by fixture) -> sudo -S is a guess attempt.
    res = check_all_command_guards(_SUDO_STDIN, "local")
    assert res["approved"] is False
    assert "sudo" in res["message"].lower()


# --- Container exemption is intact --------------------------------------

@pytest.mark.parametrize("backend", ["docker", "singularity", "modal", "daytona"])
def test_container_backends_exempt_even_with_posture(backend):
    res = check_all_command_guards(_DANGEROUS, backend, headless_deny=True)
    assert res["approved"] is True


# --- Cron message preserved (byte-for-byte) -----------------------------

def test_cron_deny_message_preserved(monkeypatch):
    os.environ["HERMES_CRON_SESSION"] = "1"
    monkeypatch.setattr(approval, "_get_cron_approval_mode", lambda: "deny")
    res = check_all_command_guards(_DANGEROUS, "local")
    assert res["approved"] is False
    # The historical cron wording must remain (no headless override here).
    assert "cron jobs run without a user present to approve it" in res["message"]
    assert "approvals.cron_mode: approve" in res["message"]


def test_cron_plus_headless_uses_headless_reason(monkeypatch):
    # When BOTH postures apply, the headless reason wins (runner_deny True).
    os.environ["HERMES_CRON_SESSION"] = "1"
    os.environ["HERMES_HEADLESS_DENY"] = "1"
    monkeypatch.setattr(approval, "_get_cron_approval_mode", lambda: "deny")
    res = check_all_command_guards(_DANGEROUS, "local")
    assert res["approved"] is False
    assert "headless run" in res["message"]
