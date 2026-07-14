"""Tests for the shell-decision security black box (correction 3).

The conftest points HERMES_HOME at a per-test tempdir, so the recorder writes
into an isolated logs dir we can read back here.
"""

import hashlib
import json
from pathlib import Path

import pytest

import tools.security_blackbox as bb


def _read_lines() -> list[dict]:
    path = bb._log_path()
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


class TestRecordDecision:
    def test_writes_jsonl_line_with_core_fields(self):
        eid = bb.record_decision(
            command="ls -la /tmp", env_type="local",
            decision="EXECUTED", cwd="/home/ubuntu", exit_code=0, status="ok",
        )
        assert eid and len(eid) == 12
        lines = _read_lines()
        assert len(lines) == 1
        rec = lines[0]
        assert rec["event"] == "shell_decision"
        assert rec["decision"] == "EXECUTED"
        assert rec["env_backend"] == "local"
        assert rec["cwd"] == "/home/ubuntu"
        assert rec["exit_code"] == 0
        assert rec["status"] == "ok"
        assert rec["schema"] == bb.SCHEMA_VERSION
        assert rec["command_redacted"] == "ls -la /tmp"
        assert rec["command_len"] == len("ls -la /tmp")
        # ISO-8601 UTC timestamp
        assert rec["ts"].endswith("Z")

    def test_correlation_id_is_reused_when_passed(self):
        bb.record_decision(command="git status", env_type="local",
                            decision="ALLOW", gate="allow", event_id="abc123def456")
        bb.record_decision(command="git status", env_type="local",
                            decision="EXECUTED", exit_code=0, event_id="abc123def456")
        lines = _read_lines()
        assert {ln["id"] for ln in lines} == {"abc123def456"}
        assert [ln["decision"] for ln in lines] == ["ALLOW", "EXECUTED"]

    def test_invalid_decision_coerced_to_block(self):
        bb.record_decision(command="x", env_type="local", decision="NONSENSE")
        assert _read_lines()[0]["decision"] == "BLOCK"

    def test_sha256_is_of_original_command(self):
        cmd = "echo hello-world"
        bb.record_decision(command=cmd, env_type="local", decision="EXECUTED")
        rec = _read_lines()[0]
        assert rec["command_sha256"] == hashlib.sha256(cmd.encode("utf-8")).hexdigest()


class TestRedaction:
    def test_vendor_prefix_token_redacted(self):
        secret = "sk-abcdef0123456789secretBODY"
        bb.record_decision(command=f"export OPENAI_API_KEY={secret} && run",
                            env_type="local", decision="EXECUTED")
        raw = bb._log_path().read_text(encoding="utf-8")
        assert "0123456789secretBODY" not in raw
        assert secret not in raw

    def test_cli_password_flag_redacted(self):
        bb.record_decision(command="mysql -u root --password=SuperSecretPw123 db",
                            env_type="local", decision="EXECUTED")
        rec = _read_lines()[0]
        assert "SuperSecretPw123" not in rec["command_redacted"]
        assert "***" in rec["command_redacted"]

    def test_cli_token_space_form_redacted(self):
        bb.record_decision(command="gh auth login --token ghOAuthSecretValue999",
                            env_type="local", decision="EXECUTED")
        rec = _read_lines()[0]
        assert "ghOAuthSecretValue999" not in rec["command_redacted"]

    def test_authorization_bearer_redacted(self):
        bb.record_decision(
            command="curl -H 'Authorization: Bearer tok_abcdef0123456789xyz' https://x",
            env_type="local", decision="EXECUTED")
        raw = bb._log_path().read_text(encoding="utf-8")
        assert "tok_abcdef0123456789xyz" not in raw

    def test_redact_command_helper_direct(self):
        assert bb.redact_command("--secret hunter2value").endswith("***")
        assert bb.redact_command("") == ""


class TestDecisionFromApproval:
    def test_plain_allow(self):
        assert bb.decision_from_approval({"approved": True}) == ("ALLOW", "allow")

    def test_user_approved(self):
        assert bb.decision_from_approval(
            {"approved": True, "user_approved": True}) == ("ALLOW", "approved_by_user")

    def test_smart_approved(self):
        assert bb.decision_from_approval(
            {"approved": True, "smart_approved": True}) == ("ALLOW", "smart_approved")

    def test_pending_is_ask(self):
        assert bb.decision_from_approval(
            {"approved": False, "status": "pending_approval"}) == ("ASK", "pending_approval")

    def test_user_denied(self):
        assert bb.decision_from_approval(
            {"approved": False, "outcome": "denied"}) == ("DENIED", "user_denied")

    def test_timeout_is_denied(self):
        assert bb.decision_from_approval(
            {"approved": False, "outcome": "timeout"}) == ("DENIED", "timeout_no_consent")

    def test_smart_denied_is_block(self):
        assert bb.decision_from_approval(
            {"approved": False, "smart_denied": True}) == ("BLOCK", "smart_denied")

    def test_hardline_policy_block(self):
        assert bb.decision_from_approval(
            {"approved": False, "message": "BLOCKED: ..."}) == ("BLOCK", "policy")

    def test_non_dict_defaults_block(self):
        assert bb.decision_from_approval(None) == ("BLOCK", "unknown")


class TestToggleAndFailOpen:
    def test_disabled_writes_nothing(self, monkeypatch):
        monkeypatch.setenv("HERMES_SHELL_BLACKBOX", "false")
        assert bb.record_decision(command="x", env_type="local", decision="ALLOW") is None
        assert _read_lines() == []

    def test_record_never_raises(self, monkeypatch):
        # Force the path resolver to explode; record must swallow it.
        monkeypatch.setattr(bb, "_log_path", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        assert bb.record_decision(command="x", env_type="local", decision="ALLOW") is None


class TestDetectSource:
    def test_cron(self, monkeypatch):
        monkeypatch.setenv("HERMES_CRON_SESSION", "1")
        assert bb.detect_source() == "cron"

    def test_cli(self, monkeypatch):
        monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
        monkeypatch.setenv("HERMES_INTERACTIVE", "1")
        assert bb.detect_source() == "cli"

    def test_default_agent_terminal(self, monkeypatch):
        monkeypatch.delenv("HERMES_CRON_SESSION", raising=False)
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        assert bb.detect_source() == "agent-terminal"


class TestRotation:
    def test_rotates_when_oversized(self, monkeypatch):
        monkeypatch.setattr(bb, "_MAX_BYTES", 200)
        for _ in range(40):
            bb.record_decision(command="echo padding-line-to-grow-the-file",
                               env_type="local", decision="EXECUTED")
        rotated = bb._log_path().with_name(bb.LOG_FILENAME + ".1")
        assert rotated.exists()
