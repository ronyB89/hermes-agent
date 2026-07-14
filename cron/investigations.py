"""
Cron investigation storage and management.

Investigations are stored in ~/.hermes/cron/investigations.json, separate
from jobs.json so the scheduler's critical state is never touched by the
investigation pipeline.

Lifecycle: investigating → pending_validation → approved | rejected → archived
"""

import json
import logging
import os
import tempfile
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from hermes_constants import get_hermes_home
from hermes_time import now as _hermes_now
from utils import atomic_replace

logger = logging.getLogger(__name__)

# =============================================================================
# Paths — resolved at call time, NOT import time.
#
# Import-time constants froze whatever HERMES_HOME was when the module was
# first imported; under pytest that was the REAL ~/.hermes (modules import at
# collection, before the per-test HERMES_HOME redirect), so scheduler tests
# with failing jobs wrote investigations into the live runtime store.
# Call-time resolution also keeps profile-scoped homes correct.
# =============================================================================


def _cron_dir() -> Path:
    return get_hermes_home().resolve() / "cron"


def investigations_file() -> Path:
    """Path of the investigations store for the active Hermes home."""
    return _cron_dir() / "investigations.json"

# Valid status transitions
VALID_STATUSES = frozenset({"investigating", "pending_validation", "approved", "rejected", "archived"})

# Valid archive reasons
VALID_ARCHIVE_REASONS = frozenset({
    "approved_executed",
    "execution_failed",
    "rejected",
    "job_recovered",
    "superseded",
    "manual_cleanup",
})

# Valid validation decisions
VALID_DECISIONS = frozenset({"approve", "reject"})

_lock = threading.Lock()


class InvalidTransitionError(ValueError):
    """Raised when a status transition is requested from the wrong state.

    Makes ``validate()`` compare-and-set: under concurrent validations only
    the caller that actually performed the transition returns normally, so
    an approval can never spawn the correction twice.
    """

    def __init__(self, inv_id: str, current_status: str, expected: str):
        self.inv_id = inv_id
        self.current_status = current_status
        self.expected = expected
        super().__init__(
            f"Investigation {inv_id} is in status {current_status!r}, "
            f"expected {expected!r}"
        )


class NotResumableError(ValueError):
    """Raised when a reprise is requested on a record that is not an eligible
    failed/timed-out archived correction (see :func:`is_resumable`)."""

    def __init__(self, inv_id: str, reason: str):
        self.inv_id = inv_id
        self.reason = reason
        super().__init__(f"Investigation {inv_id} cannot be resumed: {reason}")


# =============================================================================
# Storage primitives
# =============================================================================

def _ensure_dirs() -> None:
    cron_dir = _cron_dir()
    cron_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(cron_dir, 0o700)
    except (OSError, NotImplementedError):
        pass


def _secure_file(path: Path) -> None:
    try:
        if path.exists():
            os.chmod(path, 0o600)
    except (OSError, NotImplementedError):
        pass


def load_investigations() -> List[Dict[str, Any]]:
    """Load all investigations from storage. Returns empty list if file absent."""
    _ensure_dirs()
    path = investigations_file()
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("investigations", [])
    except json.JSONDecodeError as e:
        logger.error("investigations.json is corrupted: %s", e)
        return []
    except IOError as e:
        logger.error("Failed to read investigations.json: %s", e)
        return []


def save_investigations(investigations: List[Dict[str, Any]]) -> None:
    """Atomically write all investigations to storage."""
    _ensure_dirs()
    path = investigations_file()
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp", prefix=".inv_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(
                {"investigations": investigations, "updated_at": _hermes_now().isoformat()},
                f,
                indent=2,
            )
            f.flush()
            os.fsync(f.fileno())
        atomic_replace(tmp, path)
        _secure_file(path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# =============================================================================
# CRUD
# =============================================================================

def create_investigation(
    job_id: str,
    job_name: str,
    failed_run_at: str,
    last_error: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a new investigation record in 'investigating' status.

    Supersedes any existing non-archived investigation for the same job
    (marks it 'archived' with reason 'superseded') before creating the new one.
    """
    inv_id = "inv_" + uuid.uuid4().hex[:12]
    now = _hermes_now().isoformat()

    inv: Dict[str, Any] = {
        "id": inv_id,
        "job_id": job_id,
        "job_name": job_name,
        "status": "investigating",
        "created_at": now,
        "failed_run_at": failed_run_at,
        "last_error": last_error,
        "report": None,
        "validated_at": None,
        "decision": None,
        "archived_at": None,
        "archive_reason": None,
        "job_recovered_at": None,
        # Discord forum journal metadata — populated by cron.discord_forum.
        # The dedicated forum thread is opened when the investigation starts
        # (thread/message ids); the report synthesis lands later as a follow-up
        # (report_message_id) and a recovery note may close the journal
        # (recovery_note_message_id). Each id is persisted so a replay never
        # double-posts its step.
        "discord_forum_channel_id": None,
        "discord_thread_id": None,
        "discord_message_id": None,
        "discord_report_message_id": None,
        "discord_recovery_note_message_id": None,
        "discord_posted_at": None,
        "discord_post_error": None,
    }

    with _lock:
        items = load_investigations()
        # Supersede any in-progress investigation for this job
        for item in items:
            if item["job_id"] == job_id and item["status"] not in ("archived",):
                item["status"] = "archived"
                item["archived_at"] = now
                item["archive_reason"] = "superseded"
                logger.info(
                    "Investigation %s superseded by new investigation for job %s",
                    item["id"], job_id,
                )
        items.append(inv)
        save_investigations(items)

    logger.info("Investigation %s created for job %s (%s)", inv_id, job_id, job_name)
    return inv


def get_investigation(inv_id: str) -> Optional[Dict[str, Any]]:
    """Return a single investigation by ID, or None."""
    for item in load_investigations():
        if item["id"] == inv_id:
            return item
    return None


def get_active_investigation_for_job(job_id: str) -> Optional[Dict[str, Any]]:
    """Return the most recent non-archived investigation for a job, or None."""
    candidates = [
        item for item in load_investigations()
        if item["job_id"] == job_id and item["status"] != "archived"
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda x: x.get("created_at", ""))


def list_active_investigations() -> List[Dict[str, Any]]:
    """Return all non-archived investigations, newest first."""
    items = [i for i in load_investigations() if i["status"] != "archived"]
    return sorted(items, key=lambda x: x.get("created_at", ""), reverse=True)


def set_report(inv_id: str, report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Attach the agent's report and advance status to 'pending_validation'.

    report keys: root_cause, action, criticality, criticality_reason, missing_info

    A job recovery can auto-archive an in-flight investigation before its
    agent finishes (the agent takes minutes; a 5-min interval job recovers on
    the very next tick). The recovery closes the *incident*, not the journal:
    a report arriving on an investigation archived with reason
    'job_recovered' is still attached (flagged ``report_after_recovery``) so
    the Discord forum journal and the dashboard get the analysis — but the
    record STAYS archived: no pending_validation revival, no decision to take.
    Other archived reasons (superseded, manual_cleanup, …) keep ignoring the
    late report — a superseding investigation already owns the incident.
    """
    with _lock:
        items = load_investigations()
        for item in items:
            if item["id"] == inv_id:
                if item["status"] == "investigating":
                    item["report"] = report
                    item["status"] = "pending_validation"
                    save_investigations(items)
                    logger.info(
                        "Investigation %s report set, status=pending_validation", inv_id
                    )
                    return item
                if (
                    item["status"] == "archived"
                    and item.get("archive_reason") == "job_recovered"
                    and not item.get("report")
                ):
                    item["report"] = report
                    item["report_after_recovery"] = True
                    save_investigations(items)
                    logger.info(
                        "Investigation %s report attached after job recovery "
                        "(stays archived)", inv_id,
                    )
                    return item
                logger.warning(
                    "set_report called on investigation %s with status=%s, ignoring",
                    inv_id, item["status"],
                )
                return item
    logger.warning("set_report: investigation %s not found", inv_id)
    return None


def set_discord_post(
    inv_id: str,
    *,
    channel_id: Optional[str] = None,
    thread_id: Optional[str] = None,
    message_id: Optional[str] = None,
    report_message_id: Optional[str] = None,
    recovery_note_message_id: Optional[str] = None,
    posted_at: Optional[str] = None,
    error: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Persist Discord forum-journal metadata onto an investigation.

    Used by :mod:`cron.discord_forum` after attempting to publish the report.
    Only the provided fields are written, so a successful post does not clobber
    an earlier ``discord_post_error`` unless ``error`` is passed explicitly
    (pass ``error=None`` to clear it on success).

    Each persisted id makes its publishing step idempotent: ``thread_id`` for
    the thread opening, ``report_message_id`` for the report synthesis,
    ``recovery_note_message_id`` for the recovery note — a later call sees the
    id and skips. Never changes the investigation status — the Discord forum
    is informative only; the H² dashboard stays canonical.
    """
    with _lock:
        items = load_investigations()
        for item in items:
            if item["id"] == inv_id:
                if channel_id is not None:
                    item["discord_forum_channel_id"] = channel_id
                if thread_id is not None:
                    item["discord_thread_id"] = thread_id
                if message_id is not None:
                    item["discord_message_id"] = message_id
                if report_message_id is not None:
                    item["discord_report_message_id"] = report_message_id
                if recovery_note_message_id is not None:
                    item["discord_recovery_note_message_id"] = recovery_note_message_id
                if posted_at is not None:
                    item["discord_posted_at"] = posted_at
                # error is always written (including None) so success clears a
                # prior failure marker.
                item["discord_post_error"] = error
                save_investigations(items)
                if error:
                    logger.warning(
                        "Investigation %s Discord post error recorded: %s",
                        inv_id, error,
                    )
                else:
                    logger.info(
                        "Investigation %s Discord forum metadata stored (thread=%s)",
                        inv_id, thread_id,
                    )
                return item
    logger.warning("set_discord_post: investigation %s not found", inv_id)
    return None


def validate(inv_id: str, decision: str) -> Optional[Dict[str, Any]]:
    """Record Dominus's approval or rejection.

    decision must be 'approve' or 'reject'.
    Advances status to 'approved' or 'rejected'.

    Compare-and-set: raises :class:`InvalidTransitionError` when the record
    is not in 'pending_validation' (e.g. a concurrent validation already
    won), so callers only act — spawn a correction, archive — when THIS
    call performed the transition.
    """
    if decision not in VALID_DECISIONS:
        raise ValueError(f"decision must be one of {VALID_DECISIONS}, got {decision!r}")

    with _lock:
        items = load_investigations()
        for item in items:
            if item["id"] == inv_id:
                if item["status"] != "pending_validation":
                    logger.warning(
                        "validate called on investigation %s with status=%s",
                        inv_id, item["status"],
                    )
                    raise InvalidTransitionError(
                        inv_id, item["status"], "pending_validation"
                    )
                item["decision"] = decision
                item["status"] = "approved" if decision == "approve" else "rejected"
                item["validated_at"] = _hermes_now().isoformat()
                save_investigations(items)
                logger.info("Investigation %s decision=%s", inv_id, decision)
                return item
    logger.warning("validate: investigation %s not found", inv_id)
    return None


def set_execution_result(
    inv_id: str, success: bool, output: str = "", failure_kind: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Store the result of an auto-execution and archive the investigation.

    On success (success=True) → archive as 'approved_executed'.
    On failure (success=False) → archive as 'execution_failed' with execution_output.

    ``failure_kind`` is an ADDITIVE, first-class qualifier of *why* a non-success
    archived (it does not change ``execution_status``, which stays 'failed', nor
    ``archive_reason``, which stays 'execution_failed' — existing readers are
    untouched):

      'timeout' — the 5-min wall fired. A timeout is NOT a clean failure: the
                  scheduler abandons the wait but the correction thread cannot be
                  killed and may still be running, so the real state is
                  INDETERMINATE. The H² dashboard keys its "à reprendre / non
                  vérifié" signal on this.
      'crash'   — an exception aborted the run.
      'failed'  — default: the agent returned a FAILED verdict.

    Only stamped on failure; success records carry no failure_kind.
    """
    with _lock:
        items = load_investigations()
        for item in items:
            if item["id"] == inv_id:
                item["execution_status"] = "success" if success else "failed"
                item["execution_output"] = output[:5000]
                item["executed_at"] = _hermes_now().isoformat()

                if success:
                    item["status"] = "archived"
                    item["archived_at"] = _hermes_now().isoformat()
                    item["archive_reason"] = "approved_executed"
                    logger.info(
                        "Investigation %s: auto-execution SUCCESS, archived", inv_id
                    )
                else:
                    item["status"] = "archived"
                    item["archived_at"] = _hermes_now().isoformat()
                    item["archive_reason"] = "execution_failed"
                    item["failure_kind"] = failure_kind or "failed"
                    logger.warning(
                        "Investigation %s: auto-execution result=failed "
                        "(failure_kind=%s), archived (reason=execution_failed). "
                        "Output head: %s",
                        inv_id, item["failure_kind"], output[:200],
                    )

                save_investigations(items)
                return item

    logger.warning("set_execution_result: investigation %s not found", inv_id)
    return None


def set_har_execution(
    inv_id: str,
    *,
    har_session: str,
    claude_model: str = "opus",
    claude_prompt: Optional[str] = None,
    claude_prompt_path: Optional[str] = None,
    thread_id: Optional[str] = None,
    no_thread: bool = False,
    slug: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Record that a VISIBLE Claude Code HaR/tmux correction session was spawned.

    This is the post-approval engine Dominus asked for (2026-06-13): the fix is
    delegated to a live Claude Code (Opus) session that can be watched and
    steered, instead of a headless Hermes AIAgent (``set_execution_result`` /
    ``_execute_correction``).

    Unlike :func:`set_execution_result`, this NEVER archives and NEVER marks
    success — the correction is not verified yet. The record stays in
    'approved' and gets observable ``execution_status='har_running'`` fields the
    H² dashboard renders as a transitory "correction running in a visible
    session" state — explicitly NOT a green success badge.

    Only acts on an 'approved' record (the state ``validate()`` leaves on
    approval); a record moved elsewhere by a race (archived/superseded) is left
    untouched and returned as-is so the spawn metadata never resurrects a closed
    investigation.

    ``claude_prompt`` is stored inline only when small; a large prompt is kept on
    disk and referenced by ``claude_prompt_path`` so investigations.json stays
    lean.
    """
    with _lock:
        items = load_investigations()
        for item in items:
            if item["id"] == inv_id:
                if item.get("status") != "approved":
                    logger.warning(
                        "set_har_execution: investigation %s status=%s "
                        "(expected 'approved'), not stamping HaR fields",
                        inv_id, item.get("status"),
                    )
                    return item
                item["auto_execution"] = "har_spawned"
                item["execution_status"] = "har_running"
                item["execution_engine"] = "claude_code_har"
                item["claude_model"] = claude_model
                item["har_session"] = har_session
                item["tmux_session"] = har_session
                item["spawned_at"] = _hermes_now().isoformat()
                item["har_no_thread"] = bool(no_thread)
                if slug is not None:
                    item["har_slug"] = slug
                if thread_id:
                    item["har_thread_id"] = thread_id
                if claude_prompt_path is not None:
                    item["claude_prompt_path"] = claude_prompt_path
                # Inline the prompt only when small (≤4000 chars); otherwise the
                # path above is the source of truth and we drop any stale inline
                # copy so the store does not bloat with a big report.
                if claude_prompt is not None and len(claude_prompt) <= 4000:
                    item["claude_prompt"] = claude_prompt
                elif claude_prompt is not None:
                    item.pop("claude_prompt", None)
                save_investigations(items)
                logger.info(
                    "Investigation %s: HaR correction session spawned "
                    "(tmux=%s, model=%s)", inv_id, har_session, claude_model,
                )
                return item
    logger.warning("set_har_execution: investigation %s not found", inv_id)
    return None


def update_har_inject(
    inv_id: str,
    *,
    injected: bool,
    ready: Optional[bool] = None,
    error: str = "",
) -> Optional[Dict[str, Any]]:
    """Record the outcome of injecting the correction prompt into the HaR session.

    Never changes status — the session stays 'har_running'. On failure the error
    is stored (``har_inject_error``) so the dashboard can flag that the prompt
    may not have landed and Dominus can paste it manually into the
    still-visible session. ``ready`` records whether the Claude TUI was detected
    ready before the paste (diagnostics for the queued-input race).
    """
    with _lock:
        items = load_investigations()
        for item in items:
            if item["id"] == inv_id:
                if injected:
                    item["prompt_injected_at"] = _hermes_now().isoformat()
                    item["har_inject_error"] = None
                else:
                    item["har_inject_error"] = (error or "injection échouée")[:500]
                if ready is not None:
                    item["har_ready_detected"] = bool(ready)
                save_investigations(items)
                if not injected:
                    logger.warning(
                        "Investigation %s: HaR prompt injection error recorded: %s",
                        inv_id, error,
                    )
                return item
    logger.warning("update_har_inject: investigation %s not found", inv_id)
    return None


def set_orchestrator_execution(
    inv_id: str,
    *,
    orchestrator_pid: Optional[int] = None,
    orchestrator_log: Optional[str] = None,
    orchestrator_prompt_path: Optional[str] = None,
    orchestrator_session: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Record that a Hermes ORCHESTRATOR mission was launched for the approved fix.

    The post-approval engine Dominus asked for (2026-06-13, revised): on 👍 the
    scheduler does NOT spawn/steer Claude Code itself. It launches an autonomous,
    observable Hermes orchestrator mission, and THAT mission is responsible for
    creating and piloting the visible Claude Code HaR session (readiness, prompt
    delivery, post-injection check, monitoring, PermissionRequest policy,
    recadrage, verdict, H² state update).

    Like :func:`set_har_execution` and unlike :func:`set_execution_result`, this
    NEVER archives and NEVER marks success — nothing is verified at launch. The
    record stays 'approved' with observable ``execution_status='orchestrator_running'``
    fields the H² dashboard renders as a transitory "orchestrator piloting a fix"
    state — explicitly NOT a green success badge.

    Only acts on an 'approved' record; a record moved elsewhere by a race
    (archived/superseded) is left untouched and returned as-is.
    """
    with _lock:
        items = load_investigations()
        for item in items:
            if item["id"] == inv_id:
                if item.get("status") != "approved":
                    logger.warning(
                        "set_orchestrator_execution: investigation %s status=%s "
                        "(expected 'approved'), not stamping orchestrator fields",
                        inv_id, item.get("status"),
                    )
                    return item
                item["auto_execution"] = "orchestrator_spawned"
                item["execution_status"] = "orchestrator_running"
                item["execution_engine"] = "hermes_orchestrated_claude_code_har"
                item["spawned_at"] = _hermes_now().isoformat()
                if orchestrator_pid is not None:
                    item["orchestrator_pid"] = int(orchestrator_pid)
                if orchestrator_log is not None:
                    item["orchestrator_log"] = orchestrator_log
                if orchestrator_prompt_path is not None:
                    item["orchestrator_prompt_path"] = orchestrator_prompt_path
                if orchestrator_session is not None:
                    item["orchestrator_session"] = orchestrator_session
                save_investigations(items)
                logger.info(
                    "Investigation %s: Hermes orchestrator launched "
                    "(pid=%s, log=%s)", inv_id, orchestrator_pid, orchestrator_log,
                )
                return item
    logger.warning("set_orchestrator_execution: investigation %s not found", inv_id)
    return None


def archive(inv_id: str, reason: str) -> Optional[Dict[str, Any]]:
    """Mark an investigation as archived.

    reason: 'approved_executed' | 'execution_failed' | 'rejected'
          | 'job_recovered' | 'superseded' | 'manual_cleanup'
    """
    if reason not in VALID_ARCHIVE_REASONS:
        raise ValueError(f"reason must be one of {VALID_ARCHIVE_REASONS}, got {reason!r}")

    with _lock:
        items = load_investigations()
        for item in items:
            if item["id"] == inv_id:
                item["status"] = "archived"
                item["archived_at"] = _hermes_now().isoformat()
                item["archive_reason"] = reason
                save_investigations(items)
                logger.info("Investigation %s archived (reason=%s)", inv_id, reason)
                return item
    logger.warning("archive: investigation %s not found", inv_id)
    return None


def is_resumable(item: Dict[str, Any]) -> bool:
    """Whether an investigation is an eligible failed/timed-out correction that
    Dominus can re-launch ("Lancer reprise").

    Eligible iff archived AND one of: archive_reason == 'execution_failed',
    execution_status in {'failed', 'timeout'}, or failure_kind in
    {'timeout', 'orchestrator_timeout', 'orchestrator_failed'}.
    Mirrors the H² dashboard's ``needs_attention`` outcome axis (remediation
    failed / timeout / orchestrator failure) so the button and the backend agree
    on eligibility. An orchestrator that failed to launch or timed out is NEVER
    a resolved record — it stays red and re-launchable.
    """
    if item.get("status") != "archived":
        return False
    if item.get("archive_reason") == "execution_failed":
        return True
    if item.get("execution_status") in ("failed", "timeout"):
        return True
    if item.get("failure_kind") in (
        "timeout", "orchestrator_timeout", "orchestrator_failed"
    ):
        return True
    return False


def resume_investigation(inv_id: str) -> Optional[Dict[str, Any]]:
    """Reopen a failed/timed-out archived correction as an ACTIVE 'approved'
    record so its visible HaR correction can be re-spawned by the caller.

    Raises :class:`NotResumableError` when the record is not eligible (see
    :func:`is_resumable`) — a resolved/rejected/recovered record must never be
    reopened.

    This NEVER fabricates a success: the prior failed-execution context is
    preserved under ``previous_*`` keys (so history survives), the archived
    markers and stale HaR-session fields are cleared, and the record returns to
    the transitory 'approved' state. The caller (the resume endpoint) then
    re-spawns ``spawn_cron_fix_har``, which stamps the fresh observable
    'har_running' fields. Result: ``list_active_investigations()`` sees it
    active again and the dashboard stops bucketing it under needs_attention —
    without any false-green.
    """
    with _lock:
        items = load_investigations()
        for item in items:
            if item["id"] == inv_id:
                if not is_resumable(item):
                    raise NotResumableError(
                        inv_id,
                        f"status={item.get('status')!r}, "
                        f"archive_reason={item.get('archive_reason')!r}, "
                        f"execution_status={item.get('execution_status')!r}",
                    )
                now = _hermes_now().isoformat()
                # Preserve the failed attempt's context for traceability.
                item["previous_archive_reason"] = item.get("archive_reason")
                item["previous_archived_at"] = item.get("archived_at")
                item["previous_execution_status"] = item.get("execution_status")
                item["previous_execution_output"] = item.get("execution_output")
                item["previous_failure_kind"] = item.get("failure_kind")
                # Reopen as a transitory 'approved' record (NOT a success).
                item["status"] = "approved"
                item["validated_at"] = now
                item["resume_requested_at"] = now
                item["resume_count"] = int(item.get("resume_count") or 0) + 1
                # Clear archived + stale execution markers so the record is
                # active again and never re-buckets as needs_attention.
                item["archived_at"] = None
                item["archive_reason"] = None
                item["failure_kind"] = None
                item["execution_status"] = None
                item["execution_output"] = None
                item["executed_at"] = None
                # Drop the dead HaR session of the previous attempt so the
                # dashboard does not show a stale tmux session before respawn.
                for key in (
                    "auto_execution", "execution_engine", "har_session",
                    "tmux_session", "spawned_at", "har_inject_error",
                    "prompt_injected_at", "har_ready_detected", "har_no_thread",
                    "orchestrator_pid", "orchestrator_log",
                    "orchestrator_prompt_path", "orchestrator_session",
                ):
                    item.pop(key, None)
                save_investigations(items)
                logger.info(
                    "Investigation %s resumed (resume_count=%d) — reopened as "
                    "'approved' for re-correction", inv_id, item["resume_count"],
                )
                return item
    logger.warning("resume_investigation: investigation %s not found", inv_id)
    return None


def auto_archive_recovered_jobs(job_ids_now_ok: List[str]) -> int:
    """Archive still-investigating investigations for jobs that are now healthy.

    Called after a successful tick so stale in-flight investigations don't
    linger in the dashboard. Returns the count of archived records.

    Only 'investigating' records are auto-archived: a recovery closes the
    operational incident, not the correction plan. Once a report exists
    ('pending_validation') or was approved ('approved'), the record awaits an
    explicit human decision (👍/👎) and must stay visible — the recovery may
    be transient (e.g. an external dependency briefly back under a timeout)
    while the structural cause remains. Those surviving records get stamped
    with ``job_recovered_at`` (first recovery observed) so the dashboard can
    show a "job back to green since X" badge next to the pending plan.
    """
    if not job_ids_now_ok:
        return 0

    job_ids_set = set(job_ids_now_ok)
    count = 0
    stamped = 0

    with _lock:
        items = load_investigations()
        now = _hermes_now().isoformat()
        for item in items:
            if item["job_id"] not in job_ids_set:
                continue
            if item["status"] == "investigating":
                item["status"] = "archived"
                item["archived_at"] = now
                item["archive_reason"] = "job_recovered"
                count += 1
            elif (
                item["status"] in ("pending_validation", "approved")
                and not item.get("job_recovered_at")
            ):
                item["job_recovered_at"] = now
                stamped += 1
        if count or stamped:
            save_investigations(items)
        if count:
            logger.info("Auto-archived %d investigation(s) for recovered jobs", count)
        if stamped:
            logger.info(
                "Stamped job_recovered_at on %d investigation(s) awaiting human decision",
                stamped,
            )

    return count


# =============================================================================
# Cooldown helper
# =============================================================================

def is_on_cooldown(job_id: str, cooldown_minutes: int = 30) -> bool:
    """Return True if a recent investigation for this job was started within
    the cooldown window, meaning we should NOT start a new one yet.

    'Recent' means: any non-archived investigation whose created_at is within
    the last cooldown_minutes, regardless of its current status.
    """
    cutoff = _hermes_now() - timedelta(minutes=cooldown_minutes)
    for item in load_investigations():
        if item["job_id"] != job_id:
            continue
        if item["status"] == "archived" and item.get("archive_reason") == "superseded":
            continue
        try:
            created = datetime.fromisoformat(item["created_at"])
            # Make naive timestamps comparable
            if created.tzinfo is None:
                from datetime import timezone
                created = created.replace(tzinfo=timezone.utc)
            if cutoff.tzinfo is None:
                cutoff_aware = cutoff.replace(tzinfo=timezone.utc)
            else:
                cutoff_aware = cutoff
            if created >= cutoff_aware:
                return True
        except (ValueError, TypeError):
            continue
    return False
