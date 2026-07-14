"""Publish cron-investigation reports to a Discord forum channel.

The Discord forum is an **informative journal** of investigation reports. It
is NOT a decision surface: the H² dashboard remains the only canonical channel
where Dominus approves/rejects a correction plan (👍). This module therefore
never adds buttons, never asks a question, and never relays a "veux-tu que je…"
prompt into Discord.

Design goals (see cron/investigations.py for the lifecycle):

* **Testable without the network.** All Discord REST calls go through an
  injectable ``request_fn`` (defaults to the bot-token REST helper used by
  ``tools.discord_tool``). Unit tests pass a fake that records calls.
* **Idempotent via persisted metadata.** Once an investigation carries a
  ``discord_thread_id``, a replay of ``set_report`` / the scheduler never
  creates a second post.
* **Non-blocking on failure.** A Discord error never propagates: it is logged
  (token-scrubbed) and stored as ``discord_post_error`` on the investigation,
  which stays ``pending_validation`` regardless.
* **Short, actionable synthesis — not the raw report.** The starter message is
  a digest for Dominus (status, job, probable root cause, impact, proposed
  action) that points to the H² dashboard for the full report and the decision.
  It normally fits in a single message; the chunker is kept only as a defensive
  safety net so an unexpectedly long synthesis is never silently truncated.
"""

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from hermes_time import now as _hermes_now

from cron import investigations as _inv

logger = logging.getLogger(__name__)

# Discord hard limits.
DISCORD_MAX_MESSAGE = 2000          # characters per message
DISCORD_MAX_THREAD_NAME = 100       # characters per forum-post / thread title

# Forum channel for cron investigations (guild 1494815999113826445).
# Overridable through HERMES_CRON_INVESTIGATION_DISCORD_CHANNEL_ID so the
# target can move without a code change; the constant is the documented default.
DEFAULT_FORUM_CHANNEL_ID = "1512751776133025914"
DEFAULT_GUILD_ID = "1494815999113826445"

CONTINUATION_NOTICE = "\n\n*(suite dans les messages suivants ⤵️)*"

# Per-field caps keeping the synthesis short and actionable (well under the
# 2000-char limit). The full report lives in the H² dashboard.
_ROOT_CAUSE_CAP = 600
_ACTION_CAP = 500
_IMPACT_CAP = 250

_CRIT_EMOJI = {"urgent": "🔴", "à planifier": "🟡", "mineur": "🟢"}

# The four canonical report section headings — skipped when hunting for the
# investigator agent's own title.
_SECTION_TITLES = frozenset({
    "cause racine",
    "action corrective",
    "criticité",
    "criticite",
    "infos manquantes",
})


# =============================================================================
# Pure helpers (no I/O — fully unit-testable)
# =============================================================================

def resolve_forum_channel_id() -> str:
    """Return the configured forum channel id (env override, else default)."""
    import os
    return (
        os.getenv("HERMES_CRON_INVESTIGATION_DISCORD_CHANNEL_ID", "").strip()
        or DEFAULT_FORUM_CHANNEL_ID
    )


def extract_agent_title(report: Optional[Dict[str, Any]]) -> str:
    """Return the investigator agent's own report title, or "" if none.

    The agent writes the full report as Markdown; if it opens with a top-level
    heading that is not one of the four canonical sections, that heading is the
    human-authored title we want in the forum post.
    """
    raw = ((report or {}).get("raw_response") or "")
    for line in raw.splitlines():
        m = re.match(r"^\s{0,3}#{1,3}\s+(.+?)\s*#*\s*$", line)
        if not m:
            continue
        text = m.group(1).strip()
        if not text:
            continue
        # Skip the numbered/canonical sections (### 1. Cause racine, …).
        without_num = re.sub(r"^\d+\.\s*", "", text).strip()
        if without_num.lower() in _SECTION_TITLES:
            continue
        return text
    return ""


def build_opening_title(
    job_name: Optional[str],
    inv_id: str,
    limit: int = DISCORD_MAX_THREAD_NAME,
) -> str:
    """Title of the dedicated investigation thread, opened at T0.

    ``investigation - <job> - <short id>`` — stable and grep-able; the agent's
    own report title is not known yet at opening time.
    """
    job = (job_name or "job inconnu").strip() or "job inconnu"
    short_id = inv_id[4:][:8] if inv_id.startswith("inv_") else inv_id[:8]
    title = f"investigation - {job} - {short_id}"
    if len(title) > limit:
        title = title[: limit - 1].rstrip() + "…"
    return title


def render_opening_note(
    job_name: Optional[str],
    last_error: Optional[str],
    inv_id: str,
) -> str:
    """Starter message of the dedicated thread: investigation opened.

    Purely informative — names the job, quotes the triggering error, and
    points to the H² dashboard for everything decisional. The report
    synthesis follows in the same thread once the agent is done.
    """
    job = (job_name or "job inconnu").strip() or "job inconnu"
    err = _short(last_error, _ROOT_CAUSE_CAP) or "(erreur non capturée)"
    return "\n\n".join([
        f"🔍 **{job}** — investigation ouverte",
        f"**Erreur déclencheuse**\n```\n{err}\n```",
        "Rapport d'investigation à suivre dans ce fil.",
        "---\n"
        f"*Journal informatif. Rapport complet, validation et décision : "
        f"dashboard H² uniquement (réf. {inv_id}).*",
    ])


def pre_register_gateway_session(
    thread_id: str,
    *,
    thread_name: Optional[str] = None,
    parent_channel_id: Optional[str] = None,
    guild_id: Optional[str] = None,
) -> Optional[str]:
    """Create the gateway ``sessions.json`` entry for an API-created thread.

    Discord forum threads opened by this module do not produce an inbound
    gateway message, so ``GatewayRunner`` never calls
    ``SessionStore.get_or_create_session()`` for them. The Claude watchdog
    resolves ``[thread_id]`` through that store; without this pre-registration
    it aborts with "aucune session Hermès résolue" and no 🎺 reaches the
    investigation thread.

    The source shape intentionally mirrors the Discord gateway's threaded
    conversation lane for forum threads: ``chat_id == thread_id`` and
    ``thread_id == thread_id``. This preserves the existing session key
    expected by the watchdog and by later human replies in the thread.
    """
    tid = (thread_id or "").strip()
    if not tid:
        return None
    try:
        from hermes_constants import get_hermes_home
        from gateway.config import GatewayConfig, Platform
        from gateway.session import SessionSource, SessionStore

        source = SessionSource(
            platform=Platform.DISCORD,
            chat_id=tid,
            chat_name=thread_name or tid,
            chat_type="thread",
            thread_id=tid,
            guild_id=guild_id or DEFAULT_GUILD_ID,
            parent_chat_id=parent_channel_id,
        )
        store = SessionStore(get_hermes_home() / "sessions", GatewayConfig())
        entry = store.get_or_create_session(source)
        logger.info(
            "discord_forum: pre-registered gateway session %s for thread %s",
            entry.session_id, tid,
        )
        return entry.session_id
    except Exception as exc:  # pragma: no cover - defensive/non-fatal
        logger.warning(
            "discord_forum: failed to pre-register gateway session for thread %s: %s",
            tid, _scrub(exc),
        )
        return None


def build_post_title(
    job_name: Optional[str],
    report: Optional[Dict[str, Any]],
    inv_id: str,
    limit: int = DISCORD_MAX_THREAD_NAME,
) -> str:
    """Build the forum post title: ``<job> — <agent title | fallback>``.

    Fallback order when the report carries no agent title: a short single-line
    root cause, else the investigation id. Capped at Discord's 100-char limit.
    """
    job = (job_name or "job inconnu").strip() or "job inconnu"
    suffix = extract_agent_title(report)
    if not suffix:
        root_cause = ((report or {}).get("root_cause") or "").strip()
        if root_cause:
            suffix = root_cause.splitlines()[0].strip()
        suffix = suffix or inv_id
    title = f"{job} — {suffix}"
    if len(title) > limit:
        title = title[: limit - 1].rstrip() + "…"
    return title


def _short(text: Optional[str], limit: int) -> str:
    """Trim *text* to ~*limit* chars on a word boundary, with an ellipsis."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    sp = cut.rfind(" ")
    if sp > limit * 0.6:
        cut = cut[:sp]
    return cut.rstrip() + " […]"


def render_report_synthesis(
    job_name: Optional[str],
    report: Optional[Dict[str, Any]],
    inv_id: str,
    recovered: bool = False,
) -> str:
    """Build a SHORT, actionable synthesis for Dominus — not the full report.

    Purely informative: status, job, probable root cause, impact and the
    proposed action, trimmed to stay concise. The complete report lives in the
    H² dashboard, which is also the only place the correction is decided. No
    Discord reaction/button is implied — the action wording points only to the
    dashboard.
    """
    report = report or {}
    job = (job_name or "job inconnu").strip() or "job inconnu"
    crit = report.get("criticality") or "à planifier"
    emoji = _CRIT_EMOJI.get(crit, "⚪")

    root_cause = _short(report.get("root_cause"), _ROOT_CAUSE_CAP) or "—"
    action = _short(report.get("action"), _ACTION_CAP) or "—"
    impact = _short(report.get("criticality_reason"), _IMPACT_CAP)

    lines = [
        f"🔍 **{job}** — synthèse d'investigation cron",
        f"**Statut** : {emoji} {crit}",
    ]
    if recovered:
        # The job came back green before (or after) the report landed — the
        # incident is closed; the synthesis is purely a journal entry.
        lines.append("✅ **Job auto-rétabli** — incident clos, rapport informatif.")
    lines.append(f"**Cause racine probable**\n{root_cause}")
    if impact:
        lines.append(f"**Impact**\n{impact}")
    # "Plan proposé" — a synthesis of the correction plan, NOT an action to take
    # in Discord. The decision/validation happens only in the H² dashboard.
    lines.append(f"**Plan proposé**\n{action}")
    lines.append(
        "---\n"
        f"*Synthèse informative. Rapport complet, validation et décision : "
        f"dashboard H² uniquement (réf. {inv_id}).*"
    )
    return "\n\n".join(lines)


def chunk_text(
    text: str,
    limit: int = DISCORD_MAX_MESSAGE,
    first_limit: Optional[int] = None,
) -> List[str]:
    """Split *text* into chunks no longer than *limit* characters.

    Splits prefer line boundaries, then word boundaries, and only hard-cut a
    single oversized line as a last resort. No content is dropped — the only
    characters lost across a boundary are the whitespace/newline used to split.
    ``first_limit`` lets the caller reserve room on the first chunk (e.g. for a
    continuation notice).
    """
    text = text or ""
    if not text:
        return [""]
    chunks: List[str] = []
    remaining = text
    cur_limit = first_limit if first_limit is not None else limit
    while len(remaining) > cur_limit:
        window = remaining[:cur_limit]
        split = window.rfind("\n")
        if split <= 0:
            split = window.rfind(" ")
        if split <= 0:
            split = cur_limit  # no boundary — hard cut mid-token
        chunks.append(remaining[:split].rstrip("\n"))
        remaining = remaining[split:].lstrip("\n")
        cur_limit = limit
    chunks.append(remaining)
    return chunks


def build_forum_messages(
    job_name: Optional[str],
    report: Optional[Dict[str, Any]],
    inv_id: str,
    limit: int = DISCORD_MAX_MESSAGE,
    recovered: bool = False,
) -> Tuple[str, List[str]]:
    """Return ``(title, chunks)`` ready to post to a Discord forum.

    The body is a short synthesis that normally fits in a single message
    (``chunks == [synthesis]``). The chunker only ever produces follow-ups as a
    defensive safety net for an unexpectedly long synthesis; in that case the
    starter carries an explicit continuation notice so nothing is lost silently.
    """
    title = build_post_title(job_name, report, inv_id)
    body = render_report_synthesis(job_name, report, inv_id, recovered=recovered)

    chunks = chunk_text(body, limit)
    if len(chunks) > 1:
        # Re-chunk reserving space for the notice on the first message so the
        # starter never overflows the 2000-char limit.
        notice = CONTINUATION_NOTICE
        chunks = chunk_text(body, limit, first_limit=limit - len(notice))
        chunks[0] = chunks[0] + notice
    return title, chunks


# =============================================================================
# Discord REST glue (token-scrubbed; injectable for tests)
# =============================================================================

def _scrub(text: Any) -> str:
    """Strip anything resembling a bot token from a string before logging."""
    s = str(text)
    s = re.sub(r"(Bot\s+)\S+", r"\1***", s, flags=re.IGNORECASE)
    s = re.sub(r"(Authorization\W+)\S+", r"\1***", s, flags=re.IGNORECASE)
    return s


def _default_request_fn() -> Optional[Callable[..., Any]]:
    """Return the bot-token REST helper, or None if it can't be imported."""
    try:
        from tools.discord_tool import _discord_request
        return _discord_request
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("discord_forum: REST helper unavailable: %s", exc)
        return None


def _default_token() -> Optional[str]:
    try:
        from tools.discord_tool import _get_bot_token
        return _get_bot_token()
    except Exception:  # pragma: no cover - defensive
        return None


def _create_forum_thread(
    request_fn: Callable[..., Any],
    token: Optional[str],
    channel_id: str,
    title: str,
    starter_content: str,
) -> Tuple[str, str]:
    """Create a forum post; return ``(thread_id, message_id)``."""
    resp = request_fn(
        "POST",
        f"/channels/{channel_id}/threads",
        token,
        body={"name": title[:DISCORD_MAX_THREAD_NAME], "message": {"content": starter_content}},
    )
    resp = resp or {}
    thread_id = str(resp.get("id", ""))
    message_id = str((resp.get("message") or {}).get("id", "") or thread_id)
    return thread_id, message_id


def _post_followup(
    request_fn: Callable[..., Any],
    token: Optional[str],
    thread_id: str,
    content: str,
) -> str:
    resp = request_fn(
        "POST",
        f"/channels/{thread_id}/messages",
        token,
        body={"content": content},
    )
    return str((resp or {}).get("id", ""))


# =============================================================================
# Orchestration primitives
# =============================================================================

def _resolve_transport(
    request_fn: Optional[Callable[..., Any]],
    token: Optional[str],
) -> Tuple[Optional[Callable[..., Any]], Optional[str], Optional[str]]:
    """Resolve the REST helper + token; return ``(request_fn, token, error)``."""
    if request_fn is None:
        request_fn = _default_request_fn()
        if token is None:
            token = _default_token()
    if request_fn is None or not token:
        msg = (
            "DISCORD_BOT_TOKEN not configured"
            if not token else "Discord REST helper unavailable"
        )
        return None, None, msg
    return request_fn, token, None


def open_investigation_thread(
    inv_id: str,
    *,
    channel_id: Optional[str] = None,
    request_fn: Optional[Callable[..., Any]] = None,
    token: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Open the dedicated forum thread for an investigation (T0). Idempotent.

    Called by the scheduler BEFORE the investigation agent runs, so the HAR
    session can be bound to this thread (``--thread-id``) and every watchdog
    notification lands in the investigation's own journal — never in another
    mission's thread. The starter message is an informative opening note; the
    report synthesis follows in the same thread (:func:`post_investigation_report`).

    Idempotency: a record already carrying ``discord_thread_id`` is returned
    unchanged. Never raises on a Discord failure — the error is logged
    (token-scrubbed) and stored as ``discord_post_error``; the investigation
    pipeline continues without a thread.
    """
    channel_id = channel_id or resolve_forum_channel_id()

    inv = _inv.get_investigation(inv_id)
    if inv is None:
        logger.warning("discord_forum: investigation %s not found", inv_id)
        return None

    if inv.get("discord_thread_id"):
        return inv  # already opened

    job_name = inv.get("job_name") or inv.get("job_id") or "job inconnu"
    title = build_opening_title(job_name, inv_id)
    note = render_opening_note(job_name, inv.get("last_error"), inv_id)

    request_fn, token, err = _resolve_transport(request_fn, token)
    if err:
        logger.warning(
            "discord_forum: cannot open thread for investigation %s — %s",
            inv_id, err,
        )
        return _inv.set_discord_post(inv_id, channel_id=channel_id, error=err)

    try:
        thread_id, message_id = _create_forum_thread(
            request_fn, token, channel_id, title, note
        )
        if not thread_id:
            raise RuntimeError("Discord returned no thread id for the forum post")
        logger.info(
            "discord_forum: investigation %s thread opened on forum %s (thread %s)",
            inv_id, channel_id, thread_id,
        )
        pre_register_gateway_session(
            thread_id,
            thread_name=title,
            parent_channel_id=channel_id,
            guild_id=DEFAULT_GUILD_ID,
        )
        return _inv.set_discord_post(
            inv_id,
            channel_id=channel_id,
            thread_id=thread_id,
            message_id=message_id,
            error=None,
        )
    except Exception as exc:
        scrubbed = _scrub(exc)
        logger.error(
            "discord_forum: failed to open thread for investigation %s: %s",
            inv_id, scrubbed,
        )
        return _inv.set_discord_post(inv_id, channel_id=channel_id, error=scrubbed)


def post_investigation_report(
    inv_id: str,
    *,
    channel_id: Optional[str] = None,
    request_fn: Optional[Callable[..., Any]] = None,
    token: Optional[str] = None,
    now_fn: Optional[Callable[[], Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Post an investigation's report synthesis to the Discord forum. Idempotent.

    Reloads the investigation from storage and publishes the synthesis:

    * If a dedicated thread was opened at T0 (``discord_thread_id`` present),
      the synthesis lands there as a follow-up message.
    * Otherwise (opening failed or pre-dates the dedicated-thread flow), a
      forum thread is created with the synthesis as starter — the historical
      behaviour, kept as fallback.

    Idempotency: keyed on ``discord_report_message_id`` — the report is
    published once, regardless of whether the thread already existed. A prior
    *failed* attempt (only ``discord_post_error`` set) is retried.

    Never raises on a Discord failure — the error is logged (token-scrubbed)
    and stored as ``discord_post_error``; the investigation status is never
    touched (the H² dashboard stays the only decision channel).

    Returns the (possibly updated) investigation record, or None if not found.
    """
    now_fn = now_fn or (lambda: _hermes_now())
    channel_id = channel_id or resolve_forum_channel_id()

    inv = _inv.get_investigation(inv_id)
    if inv is None:
        logger.warning("discord_forum: investigation %s not found", inv_id)
        return None

    # Idempotency guard — report already published.
    if inv.get("discord_report_message_id"):
        logger.debug(
            "discord_forum: investigation %s report already posted (message %s), skipping",
            inv_id, inv.get("discord_report_message_id"),
        )
        return inv
    # Legacy guard: records posted before the dedicated-thread flow carry
    # thread_id + posted_at but no report_message_id (the report WAS the
    # thread starter back then). Without this, a replay would re-post their
    # synthesis as a follow-up. In the new flow the opening sets thread_id
    # only — posted_at is stamped exclusively by the report publication.
    if inv.get("discord_thread_id") and inv.get("discord_posted_at"):
        logger.debug(
            "discord_forum: investigation %s already posted (legacy record), skipping",
            inv_id,
        )
        return inv

    report = inv.get("report")
    if not report:
        # Should not happen in the current flow (set_report runs first, and
        # accepts late reports on job_recovered archives) — record it instead
        # of skipping silently so a regression is visible on the record.
        msg = f"no report at post time (status={inv.get('status')})"
        logger.warning(
            "discord_forum: investigation %s has no report yet — %s", inv_id, msg
        )
        return _inv.set_discord_post(inv_id, channel_id=channel_id, error=msg)

    job_name = inv.get("job_name") or inv.get("job_id") or "job inconnu"
    recovered = bool(
        inv.get("report_after_recovery")
        or inv.get("job_recovered_at")
        or inv.get("archive_reason") == "job_recovered"
    )
    title, chunks = build_forum_messages(
        job_name, report, inv_id, recovered=recovered
    )

    request_fn, token, err = _resolve_transport(request_fn, token)
    if err:
        logger.warning(
            "discord_forum: cannot post investigation %s — %s", inv_id, err
        )
        # No posted_at on failure: it is stamped exclusively on successful
        # publication (the legacy-record guard above keys on it).
        return _inv.set_discord_post(inv_id, channel_id=channel_id, error=err)

    try:
        existing_thread = inv.get("discord_thread_id")
        if existing_thread:
            # Dedicated thread opened at T0 — synthesis goes in as follow-up.
            thread_id = existing_thread
            report_message_id = _post_followup(
                request_fn, token, thread_id, chunks[0]
            )
            if not report_message_id:
                raise RuntimeError("Discord returned no message id for the report")
        else:
            # Fallback: no thread yet — create it with the synthesis as starter.
            thread_id, message_id = _create_forum_thread(
                request_fn, token, channel_id, title, chunks[0]
            )
            if not thread_id:
                raise RuntimeError("Discord returned no thread id for the forum post")
            report_message_id = message_id or thread_id

        warnings: List[str] = []
        for chunk in chunks[1:]:
            try:
                _post_followup(request_fn, token, thread_id, chunk)
            except Exception as exc:  # one chunk failing must not lose the rest
                warnings.append(_scrub(exc))
                logger.warning(
                    "discord_forum: follow-up chunk failed for investigation %s: %s",
                    inv_id, _scrub(exc),
                )

        logger.info(
            "discord_forum: investigation %s posted to forum %s (thread %s)",
            inv_id, channel_id, thread_id,
        )
        return _inv.set_discord_post(
            inv_id,
            channel_id=channel_id,
            thread_id=thread_id,
            message_id=inv.get("discord_message_id") or report_message_id,
            report_message_id=report_message_id,
            posted_at=now_fn().isoformat(),
            error="; ".join(warnings) if warnings else None,
        )
    except Exception as exc:
        scrubbed = _scrub(exc)
        logger.error(
            "discord_forum: failed to post investigation %s to forum: %s",
            inv_id, scrubbed,
        )
        # No posted_at on failure — see the legacy-record guard above.
        return _inv.set_discord_post(inv_id, channel_id=channel_id, error=scrubbed)


def post_recovery_note(
    inv_id: str,
    *,
    request_fn: Optional[Callable[..., Any]] = None,
    token: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Post a short recovery note in the investigation's thread. Idempotent.

    Called by the scheduler when a job recovers and its in-flight
    investigation is auto-archived, so the dedicated thread never stays as a
    dangling "investigation ouverte" placeholder. No thread → no-op (the
    recovery is already visible on the dashboard; a thread is never created
    just for the note). Failures are logged but NOT stored in
    ``discord_post_error`` — the note is purely informative and must never
    clobber the report's error/retry state.
    """
    inv = _inv.get_investigation(inv_id)
    if inv is None:
        logger.warning("discord_forum: investigation %s not found", inv_id)
        return None

    thread_id = inv.get("discord_thread_id")
    if not thread_id or inv.get("discord_recovery_note_message_id"):
        return inv

    request_fn, token, err = _resolve_transport(request_fn, token)
    if err:
        logger.warning(
            "discord_forum: cannot post recovery note for investigation %s — %s",
            inv_id, err,
        )
        return inv

    content = (
        "✅ **Job rétabli** — incident clos, investigation auto-archivée.\n"
        "Le rapport d'investigation sera posté dans ce fil s'il aboutit."
        if not inv.get("report") else
        "✅ **Job rétabli** — incident clos, investigation auto-archivée "
        "(rapport ci-dessus)."
    )
    try:
        note_id = _post_followup(request_fn, token, thread_id, content)
        return _inv.set_discord_post(
            inv_id,
            recovery_note_message_id=note_id or thread_id,
            # Preserve any prior error marker — the note must not clear the
            # report's failed-attempt state (set_discord_post always writes
            # the error field).
            error=inv.get("discord_post_error"),
        )
    except Exception as exc:
        logger.warning(
            "discord_forum: recovery note failed for investigation %s: %s",
            inv_id, _scrub(exc),
        )
        return inv
