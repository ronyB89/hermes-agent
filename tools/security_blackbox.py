"""Security black box for sensitive shell/terminal command decisions.

Correction 3 of the Hermès security hardening track: an append-only JSONL
audit trail ("flight recorder") of every shell-command decision the agent's
terminal loop makes — ALLOW / ASK / BLOCK / DENIED — plus the eventual
EXECUTED outcome with its exit code. Written under the profile-aware Hermès
home so it follows ``HERMES_HOME`` / profile overrides.

Design constraints (all load-bearing):
  * **Fail-open, never raise into the caller.** Instrumentation must never
    block or crash a command. Every public entry point swallows its own
    exceptions and returns ``None`` on failure.
  * **Never write a raw secret.** The command is redacted via
    ``agent.redact.redact_sensitive_text(force=True)`` — ``force`` so it works
    even when the operator disabled global redaction — plus a command-line
    secret-flag pass for ``--password``/``--token``/… forms the generic
    redactor does not cover. We additionally store a SHA-256 of the original
    command for cross-line correlation without disclosing the command itself.
  * **Minimal + reversible.** One module, a handful of fire-and-forget call
    sites in ``terminal_tool``. Disable entirely with
    ``HERMES_SHELL_BLACKBOX=false``.

The log lives at ``<hermes_home>/logs/security-shell-decisions.jsonl``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
LOG_FILENAME = "security-shell-decisions.jsonl"

# Lightweight size-based rotation so the recorder can never grow unbounded.
# When the file crosses this size it is rotated to ``<name>.1`` (single
# generation — the black box is a recent-history recorder, not an archive).
_MAX_BYTES = 10 * 1024 * 1024  # 10 MiB

# The five decision states the agent's shell loop can produce. ALLOW/ASK/BLOCK
# are gate verdicts; DENIED is an explicit (or silent-timeout) user refusal;
# EXECUTED is the post-run outcome carrying the exit code.
VALID_DECISIONS = frozenset({"ALLOW", "ASK", "BLOCK", "DENIED", "EXECUTED"})

_write_lock = threading.Lock()

# Command-line secret-bearing flags the generic log redactor does not catch
# (it targets UPPER_CASE env assignments, Authorization headers, vendor
# prefixes, URLs, JWTs — not lowercase CLI flags like ``--password hunter2``).
# Matches ``--flag=value``, ``--flag value`` and quoted values.
_CLI_SECRET_FLAG_RE = re.compile(
    r"(--?(?:password|passwd|pass|token|secret|api[-_]?key|access[-_]?token|"
    r"refresh[-_]?token|client[-_]?secret|auth[-_]?token|bearer|credentials?)"
    r"[=\s]+)"
    r"(\"[^\"]*\"|'[^']*'|\S+)",
    re.IGNORECASE,
)


def is_enabled() -> bool:
    """Black box is on by default; opt out with HERMES_SHELL_BLACKBOX=false."""
    return os.getenv("HERMES_SHELL_BLACKBOX", "true").strip().lower() not in {
        "0", "false", "no", "off",
    }


def _log_path() -> Path:
    """Resolve the profile-aware JSONL path under the Hermès home logs dir."""
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "logs" / LOG_FILENAME


def redact_command(command: str) -> str:
    """Return a secret-scrubbed version of a shell command, safe to persist.

    Layers the canonical Hermès redactor (forced on regardless of the
    operator's global redaction preference — this is a safety boundary) with a
    command-line secret-flag pass. Never returns a raw token.
    """
    if not command:
        return ""
    try:
        from agent.redact import redact_sensitive_text
        redacted = redact_sensitive_text(command, force=True)
    except Exception:  # pragma: no cover - redactor must never break logging
        redacted = command
    if redacted is None:
        redacted = command
    # CLI flag pass for lowercase secret flags the generic redactor misses.
    redacted = _CLI_SECRET_FLAG_RE.sub(lambda m: m.group(1) + "***", redacted)
    return redacted


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def detect_source() -> str:
    """Best-effort classification of where the command originated.

    cron > gateway > cli > agent-terminal, mirroring the precedence the
    approval guard uses for the same env signals.
    """
    def _truthy(name: str) -> bool:
        return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}

    if _truthy("HERMES_CRON_SESSION"):
        return "cron"
    try:
        from tools.approval import _get_session_platform
        if _get_session_platform():
            return "gateway"
    except Exception:
        pass
    if _truthy("HERMES_INTERACTIVE"):
        return "cli"
    return "agent-terminal"


def _collect_context() -> dict:
    """Gather session / platform context available near the exec point."""
    ctx: dict = {}
    try:
        from tools.approval import get_current_session_key
        session = get_current_session_key(default="")
        if session:
            ctx["session"] = session
    except Exception:
        pass
    try:
        from tools.approval import _get_session_platform
        platform = _get_session_platform()
        if platform:
            ctx["platform"] = platform
    except Exception:
        pass
    return ctx


def decision_from_approval(approval: dict) -> tuple[str, str]:
    """Map a ``check_all_command_guards`` result dict to (decision, gate).

    ``gate`` is the short reason that motivated the decision, surfaced as a
    log field so an auditor can tell *why* a command was allowed or stopped
    without re-deriving it from the (free-text) rule description.
    """
    if not isinstance(approval, dict):
        return "BLOCK", "unknown"
    if approval.get("approved"):
        if approval.get("user_approved"):
            return "ALLOW", "approved_by_user"
        if approval.get("smart_approved"):
            return "ALLOW", "smart_approved"
        return "ALLOW", "allow"
    # Not approved.
    if approval.get("status") == "pending_approval" or approval.get("approval_pending"):
        return "ASK", "pending_approval"
    outcome = approval.get("outcome")
    if outcome == "denied":
        return "DENIED", "user_denied"
    if outcome == "timeout":
        return "DENIED", "timeout_no_consent"
    if approval.get("smart_denied"):
        return "BLOCK", "smart_denied"
    return "BLOCK", "policy"


def record_decision(
    *,
    command: str,
    env_type: str,
    decision: str,
    cwd: Optional[str] = None,
    rule: Optional[str] = None,
    gate: Optional[str] = None,
    exit_code: Optional[int] = None,
    status: Optional[str] = None,
    task_id: Optional[str] = None,
    source: Optional[str] = None,
    tool: str = "terminal",
    extra: Optional[dict] = None,
    event_id: Optional[str] = None,
) -> Optional[str]:
    """Append one redacted decision record to the black box. Fail-open.

    Returns the correlation ``event_id`` (so a later EXECUTED line can be tied
    to its ALLOW line), or ``None`` if logging was disabled or failed.
    """
    if not is_enabled():
        return None
    try:
        eid = event_id or uuid.uuid4().hex[:12]
        decision = decision if decision in VALID_DECISIONS else "BLOCK"

        record: dict = {
            "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "id": eid,
            "event": "shell_decision",
            "decision": decision,
            "source": source or detect_source(),
            "tool": tool,
            "env_backend": env_type,
            "schema": SCHEMA_VERSION,
        }
        record.update(_collect_context())
        if task_id:
            record["task_id"] = task_id
        if cwd:
            record["cwd"] = cwd
        if command is not None:
            record["command_redacted"] = redact_command(command)
            record["command_sha256"] = _sha256(command)
            record["command_len"] = len(command)
        if rule:
            record["rule"] = rule
        if gate:
            record["gate"] = gate
        if exit_code is not None:
            record["exit_code"] = exit_code
        if status:
            record["status"] = status
        if extra:
            # Redact any free-text values the caller passes through.
            for k, v in extra.items():
                record[k] = redact_command(v) if isinstance(v, str) else v

        _write_line(record)
        return eid
    except Exception as exc:  # pragma: no cover - never break the caller
        logger.debug("security_blackbox.record_decision failed: %s", exc)
        return None


def _write_line(record: dict) -> None:
    """Serialize one record as a JSONL line, with size-based rotation."""
    path = _log_path()
    line = json.dumps(record, ensure_ascii=False)
    with _write_lock:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                if path.exists() and path.stat().st_size >= _MAX_BYTES:
                    os.replace(path, path.with_name(path.name + ".1"))
            except OSError:
                pass
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError as exc:  # pragma: no cover - disk full, perms, etc.
            logger.debug("security_blackbox write failed: %s", exc)
