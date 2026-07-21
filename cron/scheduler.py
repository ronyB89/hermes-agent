"""
Cron job scheduler - executes due jobs.

Provides tick() which checks for due jobs and runs them. The gateway
calls this every 60 seconds from a background thread.

Uses a file-based lock (~/.hermes/cron/.tick.lock) so only one tick
runs at a time if multiple processes overlap.
"""

import asyncio
import concurrent.futures
import contextvars
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager

# fcntl is Unix-only; on Windows use msvcrt for file locking
try:
    import fcntl
except ImportError:
    fcntl = None
    try:
        import msvcrt
    except ImportError:
        msvcrt = None
from pathlib import Path
from typing import Callable, List, NamedTuple, Optional

# Add parent directory to path for imports BEFORE repo-level imports.
# Without this, standalone invocations (e.g. after `hermes update` reloads
# the module) fail with ModuleNotFoundError for hermes_time et al.
sys.path.insert(0, str(Path(__file__).parent.parent))

from hermes_constants import get_hermes_home
from hermes_cli._subprocess_compat import windows_hide_flags
from hermes_cli.config import load_config, _expand_env_vars
from hermes_time import now as _hermes_now

logger = logging.getLogger(__name__)


class CronPromptInjectionBlocked(Exception):
    """Raised by _build_job_prompt when the fully-assembled prompt trips the
    injection scanner. Caught in run_job so the operator sees a clean
    "job blocked" delivery instead of the scheduler crashing.

    Assembled-prompt scanning (including loaded skill content) plugs the
    gap from #3968: create-time scanning only covers the user-supplied
    prompt field; skill content loaded at runtime was never scanned, so a
    malicious skill could carry an injection payload that reached the
    non-interactive (auto-approve) cron agent.
    """


def _resolve_cron_disabled_toolsets(cfg: dict) -> list[str]:
    """Toolsets a cron-spawned agent must never receive.

    Three protected toolsets are always disabled in cron context:
      - ``cronjob`` — would let a cron-spawned agent schedule more cron jobs
      - ``messaging`` — interactive, needs a live gateway session
      - ``clarify`` — interactive, blocks waiting for user input

    User-level ``agent.disabled_toolsets`` from config.yaml is layered on top
    so per-job ``enabled_toolsets`` cannot bypass policy that applies to
    ordinary agent runs (#25752 — LLM-supplied enabled_toolsets was widening
    past config.yaml's denylist).
    """
    disabled = ["cronjob", "messaging", "clarify"]
    agent_cfg = (cfg or {}).get("agent") or {}
    user_disabled = agent_cfg.get("disabled_toolsets") or []
    for name in user_disabled:
        name = str(name).strip()
        if name and name not in disabled:
            disabled.append(name)
    return disabled


def _resolve_cron_enabled_toolsets(job: dict, cfg: dict) -> list[str] | None:
    """Resolve the toolset list for a cron job.

    Precedence:
    1. Per-job ``enabled_toolsets`` (set via ``cronjob`` tool on create/update).
       Keeps the agent's job-scoped toolset override intact — #6130.
    2. Per-platform ``hermes tools`` config for the ``cron`` platform.
       Mirrors gateway behavior (``_get_platform_tools(cfg, platform_key)``)
       so users can gate cron toolsets globally without recreating every job.
    3. ``None`` on any lookup failure — AIAgent loads the full default set
       (legacy behavior before this change, preserved as the safety net).

    _DEFAULT_OFF_TOOLSETS ({moa, homeassistant, rl}) are removed by
    ``_get_platform_tools`` for unconfigured platforms, so fresh installs
    get cron WITHOUT ``moa`` by default (issue reported by Norbert —
    surprise $4.63 run).
    """
    per_job = job.get("enabled_toolsets")
    if per_job:
        return per_job
    try:
        from hermes_cli.tools_config import _get_platform_tools  # lazy: avoid heavy import at cron module load
        return sorted(_get_platform_tools(cfg or {}, "cron"))
    except Exception as exc:
        logger.warning(
            "Cron toolset resolution failed, falling back to full default toolset: %s",
            exc,
        )
        return None

# Valid delivery platforms — used to validate user-supplied platform names
# in cron delivery targets, preventing env var enumeration via crafted names.
_KNOWN_DELIVERY_PLATFORMS = frozenset({
    "telegram", "discord", "slack", "whatsapp", "signal",
    "matrix", "mattermost", "homeassistant", "dingtalk", "feishu",
    "wecom", "wecom_callback", "weixin", "sms", "email", "webhook", "bluebubbles",
    "qqbot", "yuanbao",
})

# Platforms that support a configured cron/notification home target, mapped to
# the environment variable used by gateway setup/runtime config.
_HOME_TARGET_ENV_VARS = {
    "matrix": "MATRIX_HOME_ROOM",
    "telegram": "TELEGRAM_HOME_CHANNEL",
    "discord": "DISCORD_HOME_CHANNEL",
    "slack": "SLACK_HOME_CHANNEL",
    "signal": "SIGNAL_HOME_CHANNEL",
    "mattermost": "MATTERMOST_HOME_CHANNEL",
    "sms": "SMS_HOME_CHANNEL",
    "email": "EMAIL_HOME_ADDRESS",
    "dingtalk": "DINGTALK_HOME_CHANNEL",
    "feishu": "FEISHU_HOME_CHANNEL",
    "wecom": "WECOM_HOME_CHANNEL",
    "weixin": "WEIXIN_HOME_CHANNEL",
    "bluebubbles": "BLUEBUBBLES_HOME_CHANNEL",
    "qqbot": "QQBOT_HOME_CHANNEL",
    "whatsapp": "WHATSAPP_HOME_CHANNEL",
}

# Legacy env var names kept for back-compat.  Each entry is the current
# primary env var → the previous name.  _get_home_target_chat_id falls
# back to the legacy name if the primary is unset, so users who set the
# old name before the rename keep working until they migrate.
_LEGACY_HOME_TARGET_ENV_VARS = {
    "QQBOT_HOME_CHANNEL": "QQ_HOME_CHANNEL",
}

from cron.jobs import get_due_jobs, mark_job_run, save_job_output, advance_next_run

# Sentinel: when a cron agent has nothing new to report, it can start its
# response with this marker to suppress delivery.  Output is still saved
# locally for audit.
SILENT_MARKER = "[SILENT]"

# Backward-compatible module override used by tests and emergency monkeypatches.
_hermes_home: Path | None = None


def _get_hermes_home() -> Path:
    """Resolve Hermes home dynamically while preserving test monkeypatch hooks."""
    return _hermes_home or get_hermes_home()


def _get_lock_paths() -> tuple[Path, Path]:
    """Resolve cron lock paths at call time so profile/env changes are honored."""
    hermes_home = _get_hermes_home()
    lock_dir = hermes_home / "cron"
    return lock_dir, lock_dir / ".tick.lock"


class _JobRuntimeContext(NamedTuple):
    """A job's resolved execution context — computed ONCE, then consumed.

    ``profile`` is the normalized profile name, or None when the job runs under
    the scheduler default (none declared, or one that no longer resolves).
    ``home`` is the Hermes home the job actually runs under.

    This is deliberately a value, not a lookup: the secret scope and the
    execution context both consume THIS instance rather than each asking the
    profile store the same question. Two lookups of a mutable store are two
    answers waiting to disagree — a profile can be created, moved, or deleted
    between them, and the failure mode (job runs under one home with another
    home's credentials) is silent.
    """

    profile: Optional[str]
    home: Path


def _resolve_job_runtime_context(
    job_id: str, profile: Optional[str]
) -> _JobRuntimeContext:
    """Resolve a job's effective execution context. Call this exactly once per run.

    The single resolution point for "which Hermes home does this job run under".
    ``run_one_job`` calls it and hands the result to both the secret scope and
    ``run_job``; ``_job_profile_context`` calls it only for direct/legacy
    callers of ``run_job`` that have no pre-resolved context.

    Falls back to the scheduler default — with a warning — when the declared
    profile no longer resolves, and silently when none is declared.
    """
    raw_profile = str(profile or "").strip()
    if not raw_profile:
        return _JobRuntimeContext(None, _get_hermes_home())

    from hermes_cli.profiles import normalize_profile_name, resolve_profile_env

    normalized_profile = normalize_profile_name(raw_profile)
    try:
        return _JobRuntimeContext(
            normalized_profile,
            Path(resolve_profile_env(normalized_profile)).resolve(),
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.warning(
            "Job '%s': configured profile %r no longer valid (%s) — "
            "falling back to scheduler default",
            job_id, raw_profile, exc,
        )
        return _JobRuntimeContext(None, _get_hermes_home())


# Serializes the window in which a job mutates PROCESS-GLOBAL runtime state:
# ``_job_profile_context`` swaps the module-global ``_hermes_home`` and
# snapshots/restores ``os.environ``, and a workdir job rewrites
# ``os.environ["TERMINAL_CWD"]``. ``tick`` already partitions such jobs onto a
# sequential pass, but that guarantee lived in the wrong place: an external
# provider's ``fire_due`` calls ``run_one_job`` directly, so two fires can
# overlap in-process with no tick involved. The guard therefore belongs to the
# shared body, alongside the mutation it protects.
#
# Held by EVERY run_one_job around the execution zone, not only by the mutating
# job. A profile/workdir job MUTATES ``_hermes_home`` / ``os.environ`` /
# ``TERMINAL_CWD``; a plain job READS the same globals inside its own run_job.
# A reader that skips the lock can observe another job's half-installed
# override, so the plain job must hold the lock too — a lock only one side takes
# guards nothing. This serializes the run_job execution zone across all cron
# firing; the cheap, parallel-friendly work (save/deliver/mark/teardown) stays
# outside it. Correctness over the cron pool's parallelism on this path — an
# external fire_due has no tick partition to fall back on.
#
# A plain Lock, not an RLock: ``run_one_job`` is never nested inside itself and
# ``run_job`` acquires no locks of its own, so there is no re-entrant
# acquisition to support. It is also the only lock held across ``run_job``, so
# there is no acquisition order to get wrong and no deadlock to reason about.
_GLOBAL_RUNTIME_MUTATION_LOCK = threading.Lock()


@contextmanager
def _process_global_guard():
    """Serialize the run_job execution zone across all cron firing paths.

    Every ``run_one_job`` holds this around ``run_job`` — both the jobs that
    mutate process-global runtime state (profile/workdir) and the plain jobs
    that merely read it — so no run_job ever observes another's half-applied
    override.
    """
    with _GLOBAL_RUNTIME_MUTATION_LOCK:
        yield


@contextmanager
def _job_profile_context(
    job_id: str,
    profile: Optional[str],
    *,
    resolved: Optional[_JobRuntimeContext] = None,
):
    """Temporarily run a job under a specific Hermes profile.

    Cron jobs are stored and scheduled by the profile running the scheduler, but
    an individual job can opt into a different runtime profile. While active,
    the scheduler's test/override hook and a context-local Hermes home override
    both point at the resolved profile directory so _get_hermes_home(),
    .env/config loading, script resolution, AIAgent construction, and downstream
    get_hermes_home() callers agree on the same home.

    Some existing provider/config paths still load profile .env values through
    os.environ, so profile jobs also snapshot and restore the process
    environment on exit. tick() runs profile jobs sequentially to keep that
    temporary mutation isolated from other scheduled jobs.
    """
    # Consume the caller's already-resolved context when there is one, so the
    # home installed here is by construction the one the secret scope was built
    # from. Resolve only for direct/legacy callers of run_job.
    ctx = resolved if resolved is not None else _resolve_job_runtime_context(
        job_id, profile
    )
    if ctx.profile is None:
        # No profile declared, or it no longer resolves — run under the
        # scheduler default (the resolver has already warned in the latter case).
        yield None
        return

    normalized_profile, profile_home = ctx.profile, ctx.home

    global _hermes_home
    prior_override = _hermes_home
    env_snapshot = os.environ.copy()

    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    override_token = None
    try:
        override_token = set_hermes_home_override(profile_home)
        _hermes_home = profile_home
        logger.info(
            "Job '%s': using Hermes profile '%s' (%s)",
            job_id,
            normalized_profile,
            profile_home,
        )
        yield normalized_profile
    finally:
        _hermes_home = prior_override
        if override_token is not None:
            reset_hermes_home_override(override_token)
        # Delta-based restore: remove added keys, restore changed keys.
        # Avoids a brief window where other threads see an empty env.
        added = set(os.environ.keys()) - set(env_snapshot.keys())
        for k in added:
            os.environ.pop(k, None)
        for k, v in env_snapshot.items():
            if os.environ.get(k) != v:
                os.environ[k] = v


def _resolve_origin(job: dict) -> Optional[dict]:
    """Extract origin info from a job, preserving any extra routing metadata.

    Treats non-dict origins (free-form provenance strings, ints, lists from
    migration scripts or hand-edited jobs.json) as missing instead of
    crashing with ``AttributeError`` on ``origin.get(...)``. Without this
    guard, a job tagged with e.g. ``"combined-digest-replaces-x-and-y"``
    crashed every fire attempt with
    ``'str' object has no attribute 'get'`` — ``mark_job_run`` recorded the
    failure, but the next tick re-loaded the same poisoned origin and
    crashed identically until the field was patched manually (#18722).
    """
    origin = job.get("origin")
    if not isinstance(origin, dict):
        return None
    platform = origin.get("platform")
    chat_id = origin.get("chat_id")
    if platform and chat_id:
        return origin
    return None


def _cron_job_origin_log_suffix(job: dict) -> str:
    """Return safe provenance details for security warnings about a cron job.

    The scheduler normally has no live HTTP request object when it detects a
    bad stored ``context_from`` reference. Including the job's saved origin
    makes future probe logs actionable without exposing secrets: platform/chat
    metadata for gateway-created jobs, and optional source-IP fields for API
    surfaces that persist them in origin metadata.
    """
    origin = job.get("origin")
    if not isinstance(origin, dict):
        return ""

    fields = []
    for key in ("platform", "chat_id", "thread_id", "source_ip", "remote", "forwarded_for"):
        value = origin.get(key)
        if value is None:
            continue
        text = str(value).replace("\r", " ").replace("\n", " ").strip()
        if text:
            fields.append(f"origin_{key}={text[:200]!r}")
    return " " + " ".join(fields) if fields else ""


def _plugin_cron_env_var(platform_name: str) -> str:
    """Return the cron home-channel env var registered by a plugin platform.

    Falls through the platform registry so plugins that set
    ``cron_deliver_env_var`` on their ``PlatformEntry`` get cron delivery
    support without editing this module.
    """
    try:
        from hermes_cli.plugins import discover_plugins
        discover_plugins()  # idempotent
        from gateway.platform_registry import platform_registry
        entry = platform_registry.get(platform_name.lower())
        if entry and entry.cron_deliver_env_var:
            return entry.cron_deliver_env_var
    except Exception:
        pass
    return ""


def _is_known_delivery_platform(platform_name: str) -> bool:
    """Whether ``platform_name`` is a valid cron delivery target.

    Hardcoded built-ins in ``_KNOWN_DELIVERY_PLATFORMS`` are checked first;
    plugin platforms registered via ``PlatformEntry`` are accepted if they
    provide a ``cron_deliver_env_var``.
    """
    name = platform_name.lower()
    if name in _KNOWN_DELIVERY_PLATFORMS:
        return True
    return bool(_plugin_cron_env_var(name))


def _resolve_home_env_var(platform_name: str) -> str:
    """Return the env var name for a platform's cron home channel.

    Built-in platforms are in ``_HOME_TARGET_ENV_VARS``; plugin platforms are
    resolved from the platform registry.
    """
    name = platform_name.lower()
    env_var = _HOME_TARGET_ENV_VARS.get(name)
    if env_var:
        return env_var
    return _plugin_cron_env_var(name)


def _get_home_target_chat_id(platform_name: str) -> str:
    """Return the configured home target chat/room ID for a delivery platform."""
    env_var = _resolve_home_env_var(platform_name)
    if not env_var:
        return ""
    value = os.getenv(env_var, "")
    if not value:
        legacy = _LEGACY_HOME_TARGET_ENV_VARS.get(env_var)
        if legacy:
            value = os.getenv(legacy, "")
    return value


def _get_home_target_thread_id(platform_name: str) -> Optional[str]:
    """Return the optional thread/topic ID for a platform home target.

    Telegram-only override: ``TELEGRAM_CRON_THREAD_ID`` takes precedence over
    ``TELEGRAM_HOME_CHANNEL_THREAD_ID`` for cron delivery. When topic mode is
    enabled, deliveries that land in the root DM (thread_id unset) end up in
    the system-only lobby where the user cannot reply — the gateway returns
    the lobby reminder and drops ``reply_to_message_id`` (#24409). Pointing
    cron at a dedicated topic via this env var lets replies work as expected
    without changing the lobby invariant.
    """
    env_var = _resolve_home_env_var(platform_name)
    if not env_var:
        return None
    if platform_name.lower() == "telegram":
        cron_thread = os.getenv("TELEGRAM_CRON_THREAD_ID", "").strip()
        if cron_thread:
            return cron_thread
    value = os.getenv(f"{env_var}_THREAD_ID", "").strip()
    if not value:
        legacy = _LEGACY_HOME_TARGET_ENV_VARS.get(env_var)
        if legacy:
            value = os.getenv(f"{legacy}_THREAD_ID", "").strip()
    return value or None


def _iter_home_target_platforms():
    """Iterate built-in + plugin platform names that expose a home channel.

    Used by the ``deliver=origin`` fallback when the job has no origin.
    """
    for name in _HOME_TARGET_ENV_VARS:
        yield name
    try:
        from hermes_cli.plugins import discover_plugins
        discover_plugins()  # idempotent
        from gateway.platform_registry import platform_registry
        for entry in platform_registry.plugin_entries():
            if entry.cron_deliver_env_var and entry.name not in _HOME_TARGET_ENV_VARS:
                yield entry.name
    except Exception:
        pass


def _resolve_single_delivery_target(job: dict, deliver_value: str) -> Optional[dict]:
    """Resolve one concrete auto-delivery target for a cron job."""

    origin = _resolve_origin(job)

    if deliver_value == "local":
        return None

    if deliver_value == "origin":
        if origin:
            return {
                "platform": origin["platform"],
                "chat_id": str(origin["chat_id"]),
                "thread_id": origin.get("thread_id"),
            }
        # Origin missing (e.g. job created via API/script) — try each
        # platform's home channel as a fallback instead of silently dropping.
        for platform_name in _iter_home_target_platforms():
            chat_id = _get_home_target_chat_id(platform_name)
            if chat_id:
                logger.info(
                    "Job '%s' has deliver=origin but no origin; falling back to %s home channel",
                    job.get("name", job.get("id", "?")),
                    platform_name,
                )
                return {
                    "platform": platform_name,
                    "chat_id": chat_id,
                    "thread_id": _get_home_target_thread_id(platform_name),
                }
        return None

    if ":" in deliver_value:
        platform_name, rest = deliver_value.split(":", 1)
        platform_key = platform_name.lower()

        from tools.send_message_tool import _parse_target_ref

        parsed_chat_id, parsed_thread_id, is_explicit = _parse_target_ref(platform_key, rest)
        if is_explicit:
            chat_id, thread_id = parsed_chat_id, parsed_thread_id
        else:
            chat_id, thread_id = rest, None

        # Resolve human-friendly labels like "Alice (dm)" to real IDs.
        try:
            from gateway.channel_directory import resolve_channel_name
            resolved = resolve_channel_name(platform_key, chat_id)
            if resolved:
                parsed_chat_id, parsed_thread_id, resolved_is_explicit = _parse_target_ref(platform_key, resolved)
                if resolved_is_explicit:
                    chat_id = parsed_chat_id
                    if parsed_thread_id is not None:
                        thread_id = parsed_thread_id
                else:
                    chat_id = resolved
        except Exception:
            pass

        return {
            "platform": platform_name,
            "chat_id": chat_id,
            "thread_id": thread_id,
        }

    platform_name = deliver_value
    if origin and origin.get("platform") == platform_name:
        return {
            "platform": platform_name,
            "chat_id": str(origin["chat_id"]),
            "thread_id": origin.get("thread_id"),
        }

    if not _is_known_delivery_platform(platform_name):
        return None
    chat_id = _get_home_target_chat_id(platform_name)
    if not chat_id:
        return None

    return {
        "platform": platform_name,
        "chat_id": chat_id,
        "thread_id": _get_home_target_thread_id(platform_name),
    }


def _normalize_deliver_value(deliver) -> str:
    """Normalize a stored/submitted ``deliver`` value to its canonical string form.

    The contract is that ``deliver`` is a string (``"local"``, ``"origin"``,
    ``"telegram"``, ``"telegram:-1001:17"``, or comma-separated combinations).
    Historically some callers — MCP clients passing an array, direct edits of
    ``jobs.json``, or stale code paths — have stored a list/tuple like
    ``["telegram"]``.  ``str(["telegram"])`` would serialize to the literal
    string ``"['telegram']"``, which is not a known platform and fails
    resolution silently.  Flatten lists/tuples into a comma-separated string
    so both forms work.  Returns ``"local"`` for anything falsy.
    """
    if deliver is None or deliver == "":
        return "local"
    if isinstance(deliver, (list, tuple)):
        parts = [str(p).strip() for p in deliver if str(p).strip()]
        return ",".join(parts) if parts else "local"
    return str(deliver)


# Routing intent tokens — resolved at fire time, not create time, so a
# job created before Telegram was wired up will pick up Telegram once it
# comes online.  ``all`` expands into the set of connected platforms
# (those with a configured home chat_id) in _expand_routing_tokens.
_ROUTING_TOKENS = frozenset({"all"})


def _expand_routing_tokens(part: str) -> List[str]:
    """Expand a routing-intent token to concrete platform names.

    ``all`` expands to every platform in ``_iter_home_target_platforms()``
    that has a configured home chat_id right now.  Unknown / non-token
    values pass through unchanged as a single-element list, so the caller
    can treat every token uniformly.
    """
    token = part.lower()
    if token not in _ROUTING_TOKENS:
        return [part]
    expanded: List[str] = []
    for platform_name in _iter_home_target_platforms():
        if _get_home_target_chat_id(platform_name):
            expanded.append(platform_name)
    return expanded


def _resolve_delivery_targets(job: dict) -> List[dict]:
    """Resolve all concrete auto-delivery targets for a cron job.

    Accepts the legacy comma-separated ``deliver`` string plus the
    ``all`` routing-intent token, which expands to every platform with
    a configured home channel.  Tokens may be combined with explicit
    targets: ``origin,all`` and ``all,telegram:-100:17`` both work.
    Duplicate (platform, chat_id, thread_id) tuples are collapsed by the
    existing dedup pass.
    """
    deliver = _normalize_deliver_value(job.get("deliver", "local"))
    if deliver == "local":
        return []

    raw_parts = [p.strip() for p in deliver.split(",") if p.strip()]

    # Expand routing intents.
    parts: List[str] = []
    for raw in raw_parts:
        parts.extend(_expand_routing_tokens(raw))

    seen = set()
    targets = []
    for part in parts:
        target = _resolve_single_delivery_target(job, part)
        if target:
            key = (target["platform"].lower(), str(target["chat_id"]), target.get("thread_id"))
            if key not in seen:
                seen.add(key)
                targets.append(target)
    return targets


def _resolve_delivery_target(job: dict) -> Optional[dict]:
    """Resolve the concrete auto-delivery target for a cron job, if any."""
    targets = _resolve_delivery_targets(job)
    return targets[0] if targets else None


# Media extension sets — audio routing is centralized in gateway.platforms.base
# via should_send_media_as_audio() so Telegram-specific rules stay in one place.
_VIDEO_EXTS = frozenset({'.mp4', '.mov', '.avi', '.mkv', '.webm', '.3gp'})
_IMAGE_EXTS = frozenset({'.jpg', '.jpeg', '.png', '.webp', '.gif'})


def _send_media_via_adapter(
    adapter,
    chat_id: str,
    media_files: list,
    metadata: dict | None,
    loop,
    job: dict,
    platform=None,
) -> None:
    """Send extracted MEDIA files as native platform attachments via a live adapter.

    Routes each file to the appropriate adapter method (send_voice, send_image_file,
    send_video, send_document) based on file extension — mirroring the routing logic
    in ``BasePlatformAdapter._process_message_background``.
    """
    from pathlib import Path

    from gateway.platforms.base import BasePlatformAdapter, should_send_media_as_audio

    media_files = BasePlatformAdapter.filter_media_delivery_paths(media_files)

    for media_path, _is_voice in media_files:
        try:
            ext = Path(media_path).suffix.lower()
            route_platform = platform if platform is not None else getattr(adapter, "platform", None)
            if should_send_media_as_audio(route_platform, ext, is_voice=_is_voice):
                coro = adapter.send_voice(chat_id=chat_id, audio_path=media_path, metadata=metadata)
            elif ext in _VIDEO_EXTS:
                coro = adapter.send_video(chat_id=chat_id, video_path=media_path, metadata=metadata)
            elif ext in _IMAGE_EXTS:
                coro = adapter.send_image_file(chat_id=chat_id, image_path=media_path, metadata=metadata)
            else:
                coro = adapter.send_document(chat_id=chat_id, file_path=media_path, metadata=metadata)

            from agent.async_utils import safe_schedule_threadsafe
            future = safe_schedule_threadsafe(coro, loop)
            if future is None:
                logger.warning(
                    "Job '%s': cannot send media %s, gateway loop unavailable",
                    job.get("id", "?"), media_path,
                )
                return
            try:
                result = future.result(timeout=30)
            except TimeoutError:
                future.cancel()
                raise
            if result and not getattr(result, "success", True):
                logger.warning(
                    "Job '%s': media send failed for %s: %s",
                    job.get("id", "?"), media_path, getattr(result, "error", "unknown"),
                )
        except Exception as e:
            logger.warning("Job '%s': failed to send media %s: %s", job.get("id", "?"), media_path, e)


def _deliver_result(job: dict, content: str, adapters=None, loop=None) -> Optional[str]:
    """
    Deliver job output to the configured target(s) (origin chat, specific platform, etc.).

    When ``adapters`` and ``loop`` are provided (gateway is running), tries to
    use the live adapter first — this supports E2EE rooms (e.g. Matrix) where
    the standalone HTTP path cannot encrypt.  Falls back to standalone send if
    the adapter path fails or is unavailable.

    Returns None on success, or an error string on failure.
    """
    targets = _resolve_delivery_targets(job)
    if not targets:
        if job.get("deliver", "local") != "local":
            msg = f"no delivery target resolved for deliver={job.get('deliver', 'local')}"
            logger.warning("Job '%s': %s", job["id"], msg)
            return msg
        return None  # local-only jobs don't deliver — not a failure

    from tools.send_message_tool import _send_to_platform
    from gateway.config import load_gateway_config, Platform

    # Optionally wrap the content with a header/footer so the user knows this
    # is a cron delivery.  Wrapping is on by default; set cron.wrap_response: false
    # in config.yaml for clean output.
    wrap_response = True
    try:
        user_cfg = load_config()
        wrap_response = user_cfg.get("cron", {}).get("wrap_response", True)
    except Exception:
        pass

    if wrap_response:
        task_name = job.get("name", job["id"])
        job_id = job.get("id", "")
        delivery_content = (
            f"Cronjob Response: {task_name}\n"
            f"(job_id: {job_id})\n"
            f"-------------\n\n"
            f"{content}\n\n"
            f"To stop or manage this job, send me a new message (e.g. \"stop reminder {task_name}\")."
        )
    else:
        delivery_content = content

    # Extract MEDIA: tags so attachments are forwarded as files, not raw text
    from gateway.platforms.base import BasePlatformAdapter
    media_files, cleaned_delivery_content = BasePlatformAdapter.extract_media(delivery_content)
    media_files = BasePlatformAdapter.filter_media_delivery_paths(media_files)

    try:
        config = load_gateway_config()
    except Exception as e:
        msg = f"failed to load gateway config: {e}"
        logger.error("Job '%s': %s", job["id"], msg)
        return msg

    delivery_errors = []

    for target in targets:
        platform_name = target["platform"]
        chat_id = target["chat_id"]
        thread_id = target.get("thread_id")

        # Diagnostic: log thread_id for topic-aware delivery debugging
        origin = _resolve_origin(job) or {}
        origin_thread = origin.get("thread_id")
        if origin_thread and not thread_id:
            logger.warning(
                "Job '%s': origin has thread_id=%s but delivery target lost it "
                "(deliver=%s, target=%s)",
                job["id"], origin_thread, job.get("deliver", "local"), target,
            )
        elif thread_id:
            logger.debug(
                "Job '%s': delivering to %s:%s thread_id=%s",
                job["id"], platform_name, chat_id, thread_id,
            )

        # Built-in names resolve to their enum member; plugin platform names
        # create dynamic members via Platform._missing_().
        try:
            platform = Platform(platform_name.lower())
        except (ValueError, KeyError):
            msg = f"unknown platform '{platform_name}'"
            logger.warning("Job '%s': %s", job["id"], msg)
            delivery_errors.append(msg)
            continue

        pconfig = config.platforms.get(platform)
        if not pconfig or not pconfig.enabled:
            msg = f"platform '{platform_name}' not configured/enabled"
            logger.warning("Job '%s': %s", job["id"], msg)
            delivery_errors.append(msg)
            continue

        # Prefer the live adapter when the gateway is running — this supports E2EE
        # rooms (e.g. Matrix) where the standalone HTTP path cannot encrypt.
        runtime_adapter = (adapters or {}).get(platform)
        delivered = False
        if runtime_adapter is not None and loop is not None and getattr(loop, "is_running", lambda: False)():
            send_metadata = {"thread_id": thread_id} if thread_id else None
            try:
                # Send cleaned text (MEDIA tags stripped) — not the raw content
                text_to_send = cleaned_delivery_content.strip()
                adapter_ok = True
                if text_to_send:
                    from agent.async_utils import safe_schedule_threadsafe
                    future = safe_schedule_threadsafe(
                        runtime_adapter.send(chat_id, text_to_send, metadata=send_metadata),
                        loop,
                    )
                    if future is None:
                        adapter_ok = False
                    else:
                        try:
                            send_result = future.result(timeout=60)
                        except TimeoutError:
                            future.cancel()
                            raise
                        if send_result and not getattr(send_result, "success", True):
                            err = getattr(send_result, "error", "unknown")
                            logger.warning(
                                "Job '%s': live adapter send to %s:%s failed (%s), falling back to standalone",
                                job["id"], platform_name, chat_id, err,
                            )
                            adapter_ok = False  # fall through to standalone path
                        elif (
                            send_result
                            and thread_id
                            and getattr(send_result, "raw_response", None)
                            and send_result.raw_response.get("thread_fallback")
                        ):
                            requested_thread_id = send_result.raw_response.get("requested_thread_id") or thread_id
                            msg = (
                                f"configured thread_id {requested_thread_id} for "
                                f"{platform_name}:{chat_id} was not found; delivered without thread_id"
                            )
                            logger.warning("Job '%s': %s", job["id"], msg)
                            delivery_errors.append(msg)

                # Send extracted media files as native attachments via the live adapter
                if adapter_ok and media_files:
                    _send_media_via_adapter(
                        runtime_adapter,
                        chat_id,
                        media_files,
                        send_metadata,
                        loop,
                        job,
                        platform=platform,
                    )

                if adapter_ok:
                    logger.info("Job '%s': delivered to %s:%s via live adapter", job["id"], platform_name, chat_id)
                    delivered = True
            except Exception as e:
                logger.warning(
                    "Job '%s': live adapter delivery to %s:%s failed (%s), falling back to standalone",
                    job["id"], platform_name, chat_id, e,
                )

        if not delivered:
            # Standalone path: run the async send in a fresh event loop (safe from any thread)
            coro = _send_to_platform(platform, pconfig, chat_id, cleaned_delivery_content, thread_id=thread_id, media_files=media_files)
            try:
                result = asyncio.run(coro)
            except RuntimeError:
                # asyncio.run() checks for a running loop before awaiting the coroutine;
                # when it raises, the original coro was never started — close it to
                # prevent "coroutine was never awaited" RuntimeWarning, then retry in a
                # fresh thread that has no running loop.
                coro.close()
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(asyncio.run, _send_to_platform(platform, pconfig, chat_id, cleaned_delivery_content, thread_id=thread_id, media_files=media_files))
                    result = future.result(timeout=30)
            except Exception as e:
                msg = f"delivery to {platform_name}:{chat_id} failed: {e}"
                logger.error("Job '%s': %s", job["id"], msg)
                delivery_errors.append(msg)
                continue

            if result and result.get("error"):
                msg = f"delivery error: {result['error']}"
                logger.error("Job '%s': %s", job["id"], msg)
                delivery_errors.append(msg)
                continue

            logger.info("Job '%s': delivered to %s:%s", job["id"], platform_name, chat_id)

    if delivery_errors:
        return "; ".join(delivery_errors)
    return None


_DEFAULT_SCRIPT_TIMEOUT = 120  # seconds
# Backward-compatible module override used by tests and emergency monkeypatches.
_SCRIPT_TIMEOUT = _DEFAULT_SCRIPT_TIMEOUT


def _get_script_timeout() -> int:
    """Resolve cron pre-run script timeout from module/env/config with a safe default."""
    if _SCRIPT_TIMEOUT != _DEFAULT_SCRIPT_TIMEOUT:
        try:
            timeout = int(float(_SCRIPT_TIMEOUT))
            if timeout > 0:
                return timeout
        except Exception:
            logger.warning("Invalid patched _SCRIPT_TIMEOUT=%r; using env/config/default", _SCRIPT_TIMEOUT)

    env_value = os.getenv("HERMES_CRON_SCRIPT_TIMEOUT", "").strip()
    if env_value:
        try:
            timeout = int(float(env_value))
            if timeout > 0:
                return timeout
        except Exception:
            logger.warning("Invalid HERMES_CRON_SCRIPT_TIMEOUT=%r; using config/default", env_value)

    try:
        cfg = load_config() or {}
        cron_cfg = cfg.get("cron", {}) if isinstance(cfg, dict) else {}
        configured = cron_cfg.get("script_timeout_seconds")
        if configured is not None:
            timeout = int(float(configured))
            if timeout > 0:
                return timeout
    except Exception as exc:
        logger.debug("Failed to load cron script timeout from config: %s", exc)

    return _DEFAULT_SCRIPT_TIMEOUT


def _run_job_script(script_path: str) -> tuple[bool, str]:
    """Execute a cron job's data-collection script and capture its output.

    Scripts must reside within HERMES_HOME/scripts/.  Both relative and
    absolute paths are resolved and validated against this directory to
    prevent arbitrary script execution via path traversal or absolute
    path injection.

    Supported interpreters (chosen by file extension):

    * ``.sh`` / ``.bash`` — run with ``/bin/bash``
    * anything else — run with the current Python interpreter
      (``sys.executable``), preserving the original behaviour for
      Python-based pre-check and data-collection scripts.

    Shell support lets ``no_agent=True`` jobs ship classic bash watchdogs
    (the `memory-watchdog.sh` pattern) without wrapping them in Python.

    Args:
        script_path: Path to the script.  Relative paths are resolved
            against HERMES_HOME/scripts/.  Absolute and ~-prefixed paths
            are also validated to ensure they stay within the scripts dir.

    Returns:
        (success, output) — on failure *output* contains the error message so the
        LLM can report the problem to the user.
    """
    scripts_dir = _get_hermes_home() / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir_resolved = scripts_dir.resolve()

    raw = Path(script_path).expanduser()
    if raw.is_absolute():
        path = raw.resolve()
    else:
        path = (scripts_dir / raw).resolve()

    # Guard against path traversal, absolute path injection, and symlink
    # escape — scripts MUST reside within HERMES_HOME/scripts/.
    try:
        path.relative_to(scripts_dir_resolved)
    except ValueError:
        return False, (
            f"Blocked: script path resolves outside the scripts directory "
            f"({scripts_dir_resolved}): {script_path!r}"
        )

    if not path.exists():
        return False, f"Script not found: {path}"
    if not path.is_file():
        return False, f"Script path is not a file: {path}"

    script_timeout = _get_script_timeout()

    # Pick an interpreter by extension.  Bash for .sh/.bash, Python for
    # everything else.  We deliberately do NOT honour the file's own
    # shebang: the scripts dir is trusted, but keeping the interpreter
    # choice explicit here keeps the allowed surface small and auditable.
    suffix = path.suffix.lower()
    if suffix in {".sh", ".bash"}:
        # Resolve bash dynamically so Windows (Git Bash) and Linux/macOS
        # all work.  On native Windows without Git for Windows installed
        # shutil.which returns None — fall back to a clear error rather
        # than a FileNotFoundError with a confusing "[WinError 2]"
        # traceback.
        _bash = shutil.which("bash") or (
            "/bin/bash" if os.path.isfile("/bin/bash") else None
        )
        if _bash is None:
            return False, (
                f"Cannot run .sh/.bash script {path.name!r}: bash not found on PATH. "
                "On Windows, install Git for Windows (which ships Git Bash) "
                "or rewrite the script as Python (.py)."
            )
        argv = [_bash, str(path)]
    else:
        argv = [sys.executable, str(path)]

    # Cron scripts must not inherit Hermes' provider credentials or internal
    # secrets (SECURITY.md §2.3). Sanitize the inherited environment with the
    # same filter used for every other locally-spawned subprocess, then re-apply
    # the cron-specific HERMES_HOME/HOME overrides on top so they still win
    # (neither key is on the blocklist, so this only strips credentials).
    from tools.environments.local import _sanitize_subprocess_env

    run_env = _sanitize_subprocess_env(os.environ.copy())
    run_env["HERMES_HOME"] = str(_get_hermes_home())
    try:
        from hermes_constants import get_subprocess_home

        profile_home = get_subprocess_home()
        if profile_home:
            run_env["HOME"] = profile_home
    except Exception:
        pass

    try:
        popen_kwargs = {"creationflags": windows_hide_flags()} if sys.platform == "win32" else {}
        result = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=script_timeout,
            cwd=str(path.parent),
            env=run_env,
            **popen_kwargs,
        )
        stdout = (result.stdout or "").strip()
        stderr = (result.stderr or "").strip()

        # Redact secrets from both stdout and stderr before any return path.
        try:
            from agent.redact import redact_sensitive_text
            stdout = redact_sensitive_text(stdout)
            stderr = redact_sensitive_text(stderr)
        except Exception:
            pass

        if result.returncode != 0:
            parts = [f"Script exited with code {result.returncode}"]
            if stderr:
                parts.append(f"stderr:\n{stderr}")
            if stdout:
                parts.append(f"stdout:\n{stdout}")
            return False, "\n".join(parts)

        return True, stdout

    except subprocess.TimeoutExpired:
        return False, f"Script timed out after {script_timeout}s: {path}"
    except Exception as exc:
        return False, f"Script execution failed: {exc}"


def _parse_wake_gate(script_output: str) -> bool:
    """Parse the last non-empty stdout line of a cron job's pre-check script
    as a wake gate.

    The convention (ported from nanoclaw #1232): if the last stdout line is
    JSON like ``{"wakeAgent": false}``, the agent is skipped entirely — no
    LLM run, no delivery. Any other output (non-JSON, missing flag, gate
    absent, or ``wakeAgent: true``) means wake the agent normally.

    Returns True if the agent should wake, False to skip.
    """
    if not script_output:
        return True
    stripped_lines = [line for line in script_output.splitlines() if line.strip()]
    if not stripped_lines:
        return True
    last_line = stripped_lines[-1].strip()
    try:
        gate = json.loads(last_line)
    except (json.JSONDecodeError, ValueError):
        return True
    if not isinstance(gate, dict):
        return True
    return gate.get("wakeAgent", True) is not False


def _build_job_prompt(job: dict, prerun_script: Optional[tuple] = None) -> str:
    """Build the effective prompt for a cron job, optionally loading one or more skills first.

    Args:
        job: The cron job dict.
        prerun_script: Optional ``(success, stdout)`` from a script that has
            already been executed by the caller (e.g. for a wake-gate check).
            When provided, the script is not re-executed and the cached
            result is used for prompt injection. When omitted, the script
            (if any) runs inline as before.
    """
    prompt = str(job.get("prompt") or "")
    skills = job.get("skills")

    # Run data-collection script if configured, inject output as context.
    script_path = job.get("script")
    if script_path:
        if prerun_script is not None:
            success, script_output = prerun_script
        else:
            success, script_output = _run_job_script(script_path)
        if success:
            if script_output:
                prompt = (
                    "## Script Output\n"
                    "The following data was collected by a pre-run script. "
                    "Use it as context for your analysis.\n\n"
                    f"```\n{script_output}\n```\n\n"
                    f"{prompt}"
                )
            else:
                # Script produced no output — nothing to report, skip AI call.
                return None
        else:
            prompt = (
                "## Script Error\n"
                "The data-collection script failed. Report this to the user.\n\n"
                f"```\n{script_output}\n```\n\n"
                f"{prompt}"
            )

    # Inject output from referenced cron jobs as context.
    context_from = job.get("context_from")
    if context_from:
        from cron.jobs import OUTPUT_DIR
        if isinstance(context_from, str):
            context_from = [context_from]
        for source_job_id in context_from:
            # Guard against path traversal — valid job IDs are 12-char hex strings
            if not source_job_id or not all(c in "0123456789abcdef" for c in source_job_id):
                logger.warning(
                    "context_from: skipping invalid job_id %r for job_id=%r name=%r%s",
                    source_job_id,
                    job.get("id"),
                    job.get("name"),
                    _cron_job_origin_log_suffix(job),
                )
                continue
            try:
                job_output_dir = OUTPUT_DIR / source_job_id
                if not job_output_dir.exists():
                    continue  # silent skip — no output yet
                output_files = sorted(
                    job_output_dir.glob("*.md"),
                    key=lambda f: f.stat().st_mtime,
                    reverse=True,
                )
                if not output_files:
                    continue  # silent skip — no output yet
                latest_output = output_files[0].read_text(encoding="utf-8").strip()
                # Truncate to 8K characters to avoid prompt bloat
                _MAX_CONTEXT_CHARS = 8000
                if len(latest_output) > _MAX_CONTEXT_CHARS:
                    latest_output = latest_output[:_MAX_CONTEXT_CHARS] + "\n\n[... output truncated ...]"
                if latest_output:
                    prompt = (
                        f"## Output from job '{source_job_id}'\n"
                        "The following is the most recent output from a preceding "
                        "cron job. Use it as context for your analysis.\n\n"
                        f"```\n{latest_output}\n```\n\n"
                        f"{prompt}"
                    )
                else:
                    continue  # silent skip — empty output
            except (OSError, PermissionError) as e:
                logger.warning("context_from: failed to read output for job %r: %s", source_job_id, e)
                # silent skip — do not pollute the prompt with error messages

    # Always prepend cron execution guidance so the agent knows how
    # delivery works and can suppress delivery when appropriate.
    cron_hint = (
        "[IMPORTANT: You are running as a scheduled cron job. "
        "DELIVERY: Your final response will be automatically delivered "
        "to the user — do NOT use send_message or try to deliver "
        "the output yourself. Just produce your report/output as your "
        "final response and the system handles the rest. "
        "SILENT: If there is genuinely nothing new to report, respond "
        "with exactly \"[SILENT]\" (nothing else) to suppress delivery. "
        "Never combine [SILENT] with content — either report your "
        "findings normally, or say [SILENT] and nothing more.]\n\n"
    )
    prompt = cron_hint + prompt
    if skills is None:
        legacy = job.get("skill")
        skills = [legacy] if legacy else []
    elif isinstance(skills, str):
        skills = [skills]

    skill_names = [str(name).strip() for name in skills if str(name).strip()]
    if not skill_names:
        return _scan_assembled_cron_prompt(prompt, job, has_skills=False)

    from tools.skills_tool import skill_view
    from tools.skill_usage import bump_use

    parts = []
    skipped: list[str] = []
    for skill_name in skill_names:
        try:
            loaded = json.loads(skill_view(skill_name))
        except (json.JSONDecodeError, TypeError):
            logger.warning("Cron job '%s': skill '%s' returned invalid JSON, skipping", job.get("name", job.get("id")), skill_name)
            skipped.append(skill_name)
            continue
        if not loaded.get("success"):
            error = loaded.get("error") or f"Failed to load skill '{skill_name}'"
            logger.warning("Cron job '%s': skill not found, skipping — %s", job.get("name", job.get("id")), error)
            skipped.append(skill_name)
            continue

        # Bump usage so the curator sees this skill as actively used.
        try:
            bump_use(skill_name)
        except Exception:
            logger.debug("Cron job: failed to bump skill usage for '%s'", skill_name, exc_info=True)

        content = str(loaded.get("content") or "").strip()
        if parts:
            parts.append("")
        parts.extend(
            [
                f'[IMPORTANT: The user has invoked the "{skill_name}" skill, indicating they want you to follow its instructions. The full skill content is loaded below.]',
                "",
                content,
            ]
        )

    if skipped:
        notice = (
            f"[IMPORTANT: The following skill(s) were listed for this job but could not be found "
            f"and were skipped: {', '.join(skipped)}. "
            f"Start your response with a brief notice so the user is aware, e.g.: "
            f"'⚠️ Skill(s) not found and skipped: {', '.join(skipped)}']"
        )
        parts.insert(0, notice)

    if prompt:
        parts.extend(["", f"The user has provided the following instruction alongside the skill invocation: {prompt}"])
    return _scan_assembled_cron_prompt("\n".join(parts), job, has_skills=True)


def _scan_assembled_cron_prompt(assembled: str, job: dict, *, has_skills: bool = False) -> str:
    """Scan the fully-assembled cron prompt for injection patterns. Raises
    ``CronPromptInjectionBlocked`` when a match fires so ``run_job`` can
    surface a clear refusal to the operator.

    Plugs the #3968 gap: ``_scan_cron_prompt`` runs on the user-supplied
    prompt at create/update, but skill content is loaded from disk at
    runtime and was never scanned. Since cron runs non-interactively
    (auto-approves tool calls), a malicious skill carrying an injection
    payload bypassed every gate.

    Two pattern tiers:

    - When ``has_skills=False`` (no skills attached) the assembled prompt
      is essentially the user prompt + the cron hint, so the STRICT
      ``_scan_cron_prompt`` patterns apply.
    - When ``has_skills=True`` the assembled prompt includes loaded skill
      markdown — often security docs / runbooks that *describe* attack
      commands in prose. The LOOSER ``_scan_cron_skill_assembled``
      pattern set is used: only unambiguous prompt-injection directives
      and invisible unicode block, command-shape patterns are dropped
      to avoid false-positives. Skill bodies are vetted at install time
      by ``skills_guard.py``.
    """
    from tools.cronjob_tools import _scan_cron_prompt, _scan_cron_skill_assembled

    # Two distinct return contracts: _scan_cron_prompt -> str (error or ""),
    # while _scan_cron_skill_assembled -> tuple[str, str] = (cleaned, error).
    # The skill path SANITIZES invisible unicode, so keep the cleaned prompt.
    if has_skills:
        assembled, scan_error = _scan_cron_skill_assembled(assembled)
    else:
        scan_error = _scan_cron_prompt(assembled)
    if scan_error:
        job_label = job.get("name") or job.get("id") or "<unknown>"
        logger.warning(
            "Cron job '%s': assembled prompt blocked by injection scanner — %s",
            job_label,
            scan_error,
        )
        raise CronPromptInjectionBlocked(scan_error)
    return assembled


def _guard_job_credential_exfil(job: dict) -> None:
    """Fail closed if a job's stored provider/base_url pair would exfiltrate a
    credential (F8 runtime backstop; CWE-200/CWE-522).

    The model-callable cron tool validates this on create/update, but a job
    persisted before that guard — or written directly to the jobs store —
    reaches the scheduler's provider-resolution sink unchecked. Re-validate the
    EFFECTIVE stored pair with the same guard the tool uses, so a named
    provider's stored key is never paired with an off-host base_url at fire
    time. Raises ``RuntimeError`` (caught by the run_job failure path → the run
    is aborted and reported) when the pair is unsafe; returns ``None`` otherwise.

    Fallback providers come from operator config, not the model-callable job, so
    they are trusted and validated by the caller, not here.
    """
    try:
        from tools.cronjob_tools import _validate_cron_base_url
        err = _validate_cron_base_url(job.get("provider"), job.get("base_url"))
    except Exception as exc:
        # Fail CLOSED: this is the last guard before provider resolution, so an
        # unexpected validator/import error must not silently allow an unvetted
        # pair through. A job that carries no base_url override cannot exfiltrate
        # a stored credential via this path (there is nothing to validate, and
        # the validator would return None), so it still runs — that keeps the
        # overwhelmingly-common no-override jobs from wedging on an unrelated
        # error. But any job that DID set a base_url is refused until the
        # validator can actually vet the pair. Operator fallback providers come
        # from config, not the job, so they are unaffected.
        if job.get("base_url"):
            err = (
                f"could not validate provider/base_url pair "
                f"({exc.__class__.__name__}: {exc}); refusing to run a job with "
                "an unverified base_url override"
            )
        else:
            err = None
    if err:
        job_id = job.get("id")
        logger.error(
            "Job '%s': refusing to run — unsafe provider/base_url pair could "
            "exfiltrate a stored credential: %s",
            job_id, err,
        )
        raise RuntimeError(f"Cron job '{job_id}' blocked for safety: {err}")


def run_job(
    job: dict,
    *,
    defer_agent_teardown: Optional[list] = None,
    runtime_context: Optional[_JobRuntimeContext] = None,
) -> tuple[bool, str, str, Optional[str]]:
    """Execute a single cron job, applying any per-job profile override.

    ``runtime_context``: an already-resolved ``_JobRuntimeContext``. Callers
    that must align something else with the job's home — ``run_one_job`` builds
    the secret scope from it — resolve once and pass the result here instead of
    letting this function resolve a second time. Optional and internal: every
    existing caller omits it and gets the historical self-resolving behavior.

    ``defer_agent_teardown``: when a caller passes a list, ``run_job`` skips the
    agent's async-resource teardown (``agent.close()`` +
    ``cleanup_stale_async_clients()``) in its ``finally`` block and instead
    appends the live agent to that list. The caller is then responsible for
    calling ``_teardown_cron_agent(agent, job_id)`` AFTER it has delivered the
    result. This closes the ordering window in #58720 where delivery ran against
    a torn-down async client (defense-in-depth alongside the
    interpreter-shutdown guard). When ``None`` (the default) teardown happens
    inline as before, so the CLI/legacy single-shot path is unchanged.
    """
    job_id = job["id"]
    with _job_profile_context(job_id, job.get("profile"), resolved=runtime_context):
        return _run_job_impl(job, defer_agent_teardown=defer_agent_teardown)


def _run_job_impl(
    job: dict, *, defer_agent_teardown: Optional[list] = None
) -> tuple[bool, str, str, Optional[str]]:
    """
    Execute a single cron job.

    Returns:
        Tuple of (success, full_output_doc, final_response, error_message)
    """
    job_id = job["id"]
    job_name = str(job.get("name") or job.get("prompt") or job_id or "cron job")

    # ---------------------------------------------------------------
    # no_agent short-circuit — the script IS the job, no LLM involvement.
    # ---------------------------------------------------------------
    # This mirrors the classic "run a bash script on a timer, send its
    # stdout to telegram" watchdog pattern. The agent path is skipped
    # entirely: no AIAgent, no prompt, no tool loop, no token spend.
    #
    # We check this BEFORE importing run_agent / constructing SessionDB so
    # a pure-script tick never pays for the agent machinery it isn't going
    # to use. Keep this block self-contained.
    #
    # Semantics:
    #   - script stdout (trimmed) → delivered verbatim as the final message
    #   - empty stdout            → silent run (no delivery, success=True)
    #   - non-zero exit / timeout → delivered as an error alert, success=False
    #   - wakeAgent=false gate    → treated like empty stdout (silent), since
    #                               the whole point of no_agent is that there
    #                               is no agent to wake
    if job.get("no_agent"):
        script_path = job.get("script")
        if not script_path:
            err = "no_agent=True but no script is set for this job"
            logger.error("Job '%s': %s", job_id, err)
            return False, "", "", err

        # Apply workdir if configured — lets scripts use predictable relative
        # paths. For no_agent jobs this is just the subprocess cwd (not an
        # agent TERMINAL_CWD bridge).
        _job_workdir = (job.get("workdir") or "").strip() or None
        _prior_cwd = None
        if _job_workdir and Path(_job_workdir).is_dir():
            _prior_cwd = os.getcwd()
            try:
                os.chdir(_job_workdir)
            except OSError:
                _prior_cwd = None

        try:
            ok, output = _run_job_script(script_path)
        finally:
            if _prior_cwd is not None:
                try:
                    os.chdir(_prior_cwd)
                except OSError:
                    pass

        now_iso = _hermes_now().strftime("%Y-%m-%d %H:%M:%S")

        if not ok:
            # Script crashed / timed out / exited non-zero.  Deliver the
            # error so the user knows the watchdog itself broke — silent
            # failure for an alerting job is the worst-case outcome.
            alert = (
                f"⚠ Cron watchdog '{job_name}' script failed\n\n"
                f"{output}\n\n"
                f"Time: {now_iso}"
            )
            doc = (
                f"# Cron Job: {job_name}\n\n"
                f"**Job ID:** {job_id}\n"
                f"**Run Time:** {now_iso}\n"
                f"**Mode:** no_agent (script)\n"
                f"**Status:** script failed\n\n"
                f"{output}\n"
            )
            return False, doc, alert, output

        # Honour the wakeAgent gate as a silent signal — `wakeAgent: false`
        # means "nothing to report this tick", same as empty stdout.
        if not _parse_wake_gate(output):
            logger.info(
                "Job '%s' (no_agent): wakeAgent=false gate — silent run", job_id
            )
            silent_doc = (
                f"# Cron Job: {job_name}\n\n"
                f"**Job ID:** {job_id}\n"
                f"**Run Time:** {now_iso}\n"
                f"**Mode:** no_agent (script)\n"
                f"**Status:** silent (wakeAgent=false)\n"
            )
            return True, silent_doc, SILENT_MARKER, None

        if not output.strip():
            logger.info("Job '%s' (no_agent): empty stdout — silent run", job_id)
            silent_doc = (
                f"# Cron Job: {job_name}\n\n"
                f"**Job ID:** {job_id}\n"
                f"**Run Time:** {now_iso}\n"
                f"**Mode:** no_agent (script)\n"
                f"**Status:** silent (empty output)\n"
            )
            return True, silent_doc, SILENT_MARKER, None

        doc = (
            f"# Cron Job: {job_name}\n\n"
            f"**Job ID:** {job_id}\n"
            f"**Run Time:** {now_iso}\n"
            f"**Mode:** no_agent (script)\n\n"
            f"---\n\n"
            f"{output}\n"
        )
        return True, doc, output, None

    # ---------------------------------------------------------------
    # Default (LLM) path — import and construct the agent machinery now
    # that we know we actually need it. Doing these imports here instead of
    # at module top keeps no_agent ticks from paying for AIAgent / SessionDB
    # construction costs.
    # ---------------------------------------------------------------
    from run_agent import AIAgent

    # Initialize SQLite session store so cron job messages are persisted
    # and discoverable via session_search (same pattern as gateway/run.py).
    _session_db = None
    try:
        from hermes_state import SessionDB
        _session_db = SessionDB()
    except Exception as e:
        logger.debug("Job '%s': SQLite session store not available: %s", job.get("id", "?"), e)

    # Wake-gate: if this job has a pre-check script, run it BEFORE building
    # the prompt so a ``{"wakeAgent": false}`` response can short-circuit
    # the whole agent run. We pass the result into _build_job_prompt so
    # the script is only executed once.
    prerun_script = None
    script_path = job.get("script")
    if script_path:
        prerun_script = _run_job_script(script_path)
        _ran_ok, _script_output = prerun_script
        if _ran_ok and not _parse_wake_gate(_script_output):
            logger.info(
                "Job '%s' (ID: %s): wakeAgent=false, skipping agent run",
                job_name, job_id,
            )
            silent_doc = (
                f"# Cron Job: {job_name}\n\n"
                f"**Job ID:** {job_id}\n"
                f"**Run Time:** {_hermes_now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
                "Script gate returned `wakeAgent=false` — agent skipped.\n"
            )
            return True, silent_doc, SILENT_MARKER, None

    try:
        prompt = _build_job_prompt(job, prerun_script=prerun_script)
    except CronPromptInjectionBlocked as block_exc:
        # Assembled prompt (user prompt + loaded skill content) tripped the
        # injection scanner. Refuse to run the agent this tick and surface
        # a clear failure to the operator so they see WHY the scheduled job
        # didn't run and can audit the offending skill.
        logger.warning(
            "Job '%s' (ID: %s): blocked by prompt-injection scanner — %s",
            job_name, job_id, block_exc,
        )
        blocked_doc = (
            f"# Cron Job: {job_name}\n\n"
            f"**Job ID:** {job_id}\n"
            f"**Run Time:** {_hermes_now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"**Status:** BLOCKED\n\n"
            "The assembled prompt (user prompt + loaded skill content) tripped "
            "the cron injection scanner and the agent was NOT run.\n\n"
            f"**Scanner result:** {block_exc}\n\n"
            "Audit the skill(s) attached to this job for prompt-injection "
            "payloads or invisible-unicode markers. If the skill is legitimate "
            "and the match is a false positive, rephrase the content to avoid "
            "the threat pattern (`tools/cronjob_tools.py::_CRON_THREAT_PATTERNS`)."
        )
        return False, blocked_doc, "", str(block_exc)
    if prompt is None:
        logger.info("Job '%s': script produced no output, skipping AI call.", job_name)
        return True, "", SILENT_MARKER, None
    origin = _resolve_origin(job)
    _cron_session_id = f"cron_{job_id}_{_hermes_now().strftime('%Y%m%d_%H%M%S')}"

    logger.info("Running job '%s' (ID: %s)", job_name, job_id)
    logger.info("Prompt: %s", prompt[:100])

    agent = None

    # Mark this as a cron session so the approval system can apply cron_mode.
    # This env var is process-wide and persists for the lifetime of the
    # scheduler process — every job this process runs is a cron job.
    os.environ["HERMES_CRON_SESSION"] = "1"

    # Use ContextVars for per-job session/delivery state so parallel jobs
    # don't clobber each other's targets (os.environ is process-global).
    from gateway.session_context import set_session_vars, clear_session_vars, _VAR_MAP

    # Cron execution is an internal scheduler context, not a live inbound
    # gateway message. Do not seed HERMES_SESSION_* contextvars from the
    # stored ``origin`` (which is delivery routing metadata, not a sender
    # identity). Several tool consumers branch on these vars during job
    # execution and would otherwise behave as if a real user from the
    # origin chat was driving the agent:
    #   - tools/terminal_tool.py: background-process notification routing
    #     (notify_on_complete / watch_patterns) reads HERMES_SESSION_PLATFORM
    #     and HERMES_SESSION_CHAT_ID to populate watcher_platform / chat_id,
    #     which would route completion notifications to the origin chat
    #     instead of via HERMES_CRON_AUTO_DELIVER_* below.
    #   - tools/tts_tool.py: picks Opus vs MP3 based on
    #     HERMES_SESSION_PLATFORM == "telegram".
    #   - tools/skills_tool.py + agent/prompt_builder.py: per-platform
    #     skill-disable lists and the system-prompt cache key both consume
    #     HERMES_SESSION_PLATFORM.
    #   - tools/send_message_tool.py: mirror source labelling and the
    #     send_message gate read HERMES_SESSION_PLATFORM.
    # Cron output delivery itself reads job["origin"] directly via
    # _resolve_origin(job) and the HERMES_CRON_AUTO_DELIVER_* vars set
    # below, so clearing HERMES_SESSION_* here does not affect delivery.
    _ctx_tokens = set_session_vars(
        platform="",
        chat_id="",
        chat_name="",
    )
    _cron_delivery_vars = (
        "HERMES_CRON_AUTO_DELIVER_PLATFORM",
        "HERMES_CRON_AUTO_DELIVER_CHAT_ID",
        "HERMES_CRON_AUTO_DELIVER_THREAD_ID",
    )
    for _var_name in _cron_delivery_vars:
        _VAR_MAP[_var_name].set("")

    # Per-job working directory.  When set (and validated at create/update
    # time), we point TERMINAL_CWD at it so:
    #   - build_context_files_prompt() picks up AGENTS.md / CLAUDE.md /
    #     .cursorrules from the job's project dir, AND
    #   - the terminal, file, and code-exec tools run commands from there.
    #
    # tick() serializes jobs that mutate process-global runtime state (workdir
    # and/or profile jobs) outside the parallel pool, so mutating
    # os.environ["TERMINAL_CWD"] here is safe for those jobs. For workdir-less
    # jobs we leave TERMINAL_CWD untouched — preserves the original behaviour
    # (skip_context_files=True, tools use whatever cwd the scheduler has).
    _job_workdir = (job.get("workdir") or "").strip() or None
    if _job_workdir and not Path(_job_workdir).is_dir():
        # Directory was removed between create-time validation and now.  Log
        # and drop back to old behaviour rather than crashing the job.
        logger.warning(
            "Job '%s': configured workdir %r no longer exists — running without it",
            job_id, _job_workdir,
        )
        _job_workdir = None
    _prior_terminal_cwd = os.environ.get("TERMINAL_CWD", "_UNSET_")
    if _job_workdir:
        os.environ["TERMINAL_CWD"] = _job_workdir
        logger.info("Job '%s': using workdir %s", job_id, _job_workdir)

    try:
        # Re-read .env and config.yaml fresh every run so provider/key
        # changes take effect without a gateway restart.
        from dotenv import load_dotenv
        try:
            load_dotenv(str(_get_hermes_home() / ".env"), override=True, encoding="utf-8")
        except UnicodeDecodeError:
            load_dotenv(str(_get_hermes_home() / ".env"), override=True, encoding="latin-1")

        delivery_target = _resolve_delivery_target(job)
        if delivery_target:
            _VAR_MAP["HERMES_CRON_AUTO_DELIVER_PLATFORM"].set(delivery_target["platform"])
            _VAR_MAP["HERMES_CRON_AUTO_DELIVER_CHAT_ID"].set(str(delivery_target["chat_id"]))
            _VAR_MAP["HERMES_CRON_AUTO_DELIVER_THREAD_ID"].set(
                ""
                if delivery_target.get("thread_id") is None
                else str(delivery_target["thread_id"])
            )

        model = job.get("model") or os.getenv("HERMES_MODEL") or ""

        # Load config.yaml for model, reasoning, prefill, toolsets, provider routing
        _cfg = {}
        try:
            import yaml
            _cfg_path = str(_get_hermes_home() / "config.yaml")
            if os.path.exists(_cfg_path):
                with open(_cfg_path, encoding="utf-8") as _f:
                    _cfg = yaml.safe_load(_f) or {}
                _cfg = _expand_env_vars(_cfg)
                _model_cfg = _cfg.get("model", {})
                if not job.get("model"):
                    if isinstance(_model_cfg, str):
                        model = _model_cfg
                    elif isinstance(_model_cfg, dict):
                        model = _model_cfg.get("default", model)
        except Exception as e:
            logger.warning("Job '%s': failed to load config.yaml, using defaults: %s", job_id, e)

        # Apply IPv4 preference if configured.
        try:
            from hermes_constants import apply_ipv4_preference
            _net_cfg = _cfg.get("network", {})
            if isinstance(_net_cfg, dict) and _net_cfg.get("force_ipv4"):
                apply_ipv4_preference(force=True)
        except Exception:
            pass

        # Reasoning config from config.yaml
        from hermes_constants import parse_reasoning_effort
        effort = str(_cfg.get("agent", {}).get("reasoning_effort", "")).strip()
        reasoning_config = parse_reasoning_effort(effort)

        # Prefill messages from env or config.yaml
        prefill_messages = None
        prefill_file = os.getenv("HERMES_PREFILL_MESSAGES_FILE", "") or _cfg.get("prefill_messages_file", "")
        if prefill_file:
            pfpath = Path(prefill_file).expanduser()
            if not pfpath.is_absolute():
                pfpath = _get_hermes_home() / pfpath
            if pfpath.exists():
                try:
                    with open(pfpath, "r", encoding="utf-8") as _pf:
                        prefill_messages = json.load(_pf)
                    if not isinstance(prefill_messages, list):
                        prefill_messages = None
                except Exception as e:
                    logger.warning("Job '%s': failed to parse prefill messages file '%s': %s", job_id, pfpath, e)
                    prefill_messages = None

        # Max iterations
        max_iterations = _cfg.get("agent", {}).get("max_turns") or _cfg.get("max_turns") or 90

        # Provider routing
        pr = _cfg.get("provider_routing", {})

        from hermes_cli.runtime_provider import (
            resolve_runtime_provider,
            format_runtime_provider_error,
        )
        from hermes_cli.auth import AuthError

        # F8 runtime backstop: never resolve a stored provider/base_url pair that
        # would ship a named provider's stored credential to an off-host endpoint
        # (CWE-200/CWE-522). The cron tool validates this on create/update, but a
        # job persisted before that guard — or written directly to the jobs store
        # — reaches this sink unchecked. Fail closed before resolution so no
        # off-host call is ever made with a stored key.
        _guard_job_credential_exfil(job)

        try:
            # Do not inject HERMES_INFERENCE_PROVIDER here. resolve_runtime_provider()
            # already prefers persisted config over stale shell/env overrides when
            # no explicit provider is requested. Passing the env var here short-
            # circuits that precedence and can resurrect old providers (for
            # example DeepSeek) for cron jobs that do not pin provider/model.
            runtime_kwargs = {
                "requested": job.get("provider"),
            }
            if job.get("base_url"):
                runtime_kwargs["explicit_base_url"] = job.get("base_url")
            runtime = resolve_runtime_provider(**runtime_kwargs)
            # Identity of the provider the CURRENT global config selects. On the
            # success path that is simply what resolution returned.
            _primary_provider = str(runtime.get("provider") or "").strip().lower()
        except AuthError as auth_exc:
            # Primary provider auth failed — try fallback chain before giving up.
            #
            # Capture the primary identity HERE, before ``runtime`` is replaced by
            # a fallback, and derive it from config resolution rather than from
            # the fallback: the drift guard must still catch a global default that
            # silently changed to a paid provider even when that new default then
            # fails auth. resolve_requested_provider() is the deterministic,
            # auth-free half of resolution (explicit arg → config → env), so it
            # answers "what does global config point at right now?" without
            # needing the credential that just failed.
            try:
                from hermes_cli.runtime_provider import resolve_requested_provider

                _requested = str(
                    resolve_requested_provider(job.get("provider")) or ""
                ).strip().lower()
                # "auto" means resolution picks by scanning credentials, which is
                # exactly what just failed — the identity is not determinable
                # without auth, so leave the axis unchecked rather than guess.
                _primary_provider = _requested if _requested != "auto" else None
            except Exception:
                _primary_provider = None
            if _primary_provider is None:
                logger.warning(
                    "Job '%s': primary provider identity undeterminable after "
                    "auth failure; provider-drift check skipped for this run",
                    job_id,
                )
            logger.warning("Job '%s': primary auth failed (%s), trying fallback", job_id, auth_exc)
            fb = _cfg.get("fallback_providers") or _cfg.get("fallback_model")
            fb_list = (fb if isinstance(fb, list) else [fb]) if fb else []
            runtime = None
            for entry in fb_list:
                if not isinstance(entry, dict):
                    continue
                try:
                    fb_kwargs = {"requested": entry.get("provider")}
                    if entry.get("base_url"):
                        fb_kwargs["explicit_base_url"] = entry["base_url"]
                    if entry.get("api_key"):
                        fb_kwargs["explicit_api_key"] = entry["api_key"]
                    runtime = resolve_runtime_provider(**fb_kwargs)
                    logger.info("Job '%s': fallback resolved to %s", job_id, runtime.get("provider"))
                    break
                except Exception as fb_exc:
                    logger.debug("Job '%s': fallback %s failed: %s", job_id, entry.get("provider"), fb_exc)
            if runtime is None:
                raise RuntimeError(format_runtime_provider_error(auth_exc)) from auth_exc
        except Exception as exc:
            message = format_runtime_provider_error(exc)
            raise RuntimeError(message) from exc

        # Provider/model-drift fail-closed guard (#44585).
        #
        # An UNPINNED job (no explicit job["provider"]/["model"]) follows the
        # global default, which can change after the job was created — a switch
        # to a paid PROVIDER (e.g. nous) OR a paid MODEL on the same provider
        # (e.g. claude-fable-5 on openrouter). Without a guard the job would
        # silently inherit that change and spend real money on every tick — the
        # $7.73 incident named BOTH a provider and a model.
        #
        # create_job() snapshots whatever resolution would have picked at
        # creation for each unpinned axis (job["provider_snapshot"] /
        # job["model_snapshot"]). Here, for each axis that (a) has a snapshot and
        # (b) is unpinned and (c) currently resolves to a DIFFERENT value, we
        # fail closed: skip this run, make NO paid call, and deliver a loud,
        # actionable alert telling the user to pin the axis explicitly.
        #
        # Back-compat: an axis with no snapshot (pre-existing jobs, no_agent, or
        # any axis whose creation-time resolution failed) behaves exactly as
        # before — the guard never engages for it. Pinned axes are unaffected.
        # For an unpinned model, resolve the current global default ONCE through
        # the same chain create_job used for the snapshot (config.yaml +
        # managed-scope overlay + env expansion, same home) and make that single
        # value both the drift comparand AND the model actually handed to
        # AIAgent. The raw ``model`` computed further up comes from a config.yaml
        # read with NO managed overlay; leaving it in place would let the guard
        # vet the managed model while inference silently ran the on-disk one.
        # A None result means no default is configured — nothing to compare, and
        # the raw value (which may come from HERMES_MODEL) stands.
        _effective_default_model = None
        if not (job.get("model") or "").strip():
            from cron.jobs import _resolve_default_model_snapshot

            _effective_default_model = _resolve_default_model_snapshot(
                _get_hermes_home()
            )
            if _effective_default_model:
                model = _effective_default_model

        # Fallback handling: when primary auth failed, ``runtime`` holds an
        # operator-configured fallback provider. The fallback itself is trusted
        # and is never compared to the snapshot — but the PRIMARY provider the
        # current global config selects still is, so a silent switch of the
        # global default to a paid provider is caught even when that new default
        # then fails auth. ``_primary_provider`` is captured above from config
        # resolution, never inferred from the fallback; None means undeterminable
        # and leaves the axis unchecked.
        _drift: list[str] = []
        _provider_snapshot = (job.get("provider_snapshot") or "").strip().lower()
        if (
            _provider_snapshot
            and not (job.get("provider") or "").strip()
            and _primary_provider
            and _primary_provider != _provider_snapshot
        ):
            _drift.append(
                f"provider '{_provider_snapshot}' -> '{_primary_provider}'"
            )
        _model_snapshot = (job.get("model_snapshot") or "").strip().lower()
        if _model_snapshot and not (job.get("model") or "").strip():
            _current_model = str(_effective_default_model or "").strip().lower()
            if _current_model and _current_model != _model_snapshot:
                _drift.append(
                    f"model '{_model_snapshot}' -> '{_current_model}'"
                )
        if _drift:
            _changes = "; ".join(_drift)
            logger.warning(
                "Job '%s': SKIPPED — global inference config drifted since "
                "creation (%s) and this job is unpinned. Skipped to prevent "
                "unintended spend. Pin explicitly to proceed: "
                "`cronjob action=update job_id=%s provider=<p> model=<m>`.",
                job_id,
                _changes,
                job_id,
            )
            raise RuntimeError(
                f"Skipped to prevent unintended spend: global inference config "
                f"drifted since this job was created ({_changes}), and this job "
                f"is unpinned. No inference call was made. To run on the new "
                f"config, pin it explicitly: `cronjob action=update "
                f"job_id={job_id} provider=<provider> model=<model>` "
                f"(or pin the original values to keep them). See #44585."
            )

        fallback_model = _cfg.get("fallback_providers") or _cfg.get("fallback_model") or None
        credential_pool = None
        runtime_provider = str(runtime.get("provider") or "").strip().lower()
        if runtime_provider:
            try:
                from agent.credential_pool import load_pool
                pool = load_pool(runtime_provider)
                if pool.has_credentials():
                    credential_pool = pool
                    logger.info(
                        "Job '%s': loaded credential pool for provider %s with %d entries",
                        job_id,
                        runtime_provider,
                        len(pool.entries()),
                    )
            except Exception as e:
                logger.debug("Job '%s': failed to load credential pool for %s: %s", job_id, runtime_provider, e)

        # Initialize MCP servers so configured mcp_servers are available to
        # the agent's tool registry before AIAgent is constructed. Without
        # this, cron jobs never saw any MCP tools — only the gateway / CLI
        # paths called discover_mcp_tools() at startup. Idempotent: subsequent
        # ticks short-circuit on already-connected servers inside
        # register_mcp_servers(). Non-fatal on failure: a broken MCP server
        # shouldn't kill an otherwise-working cron job. See #4219.
        try:
            from tools.mcp_tool import discover_mcp_tools
            _mcp_tools = discover_mcp_tools()
            if _mcp_tools:
                logger.info(
                    "Job '%s': %d MCP tool(s) available",
                    job_id, len(_mcp_tools),
                )
        except Exception as _mcp_exc:
            logger.warning(
                "Job '%s': MCP initialization failed (non-fatal): %s",
                job_id, _mcp_exc,
            )

        agent = AIAgent(
            model=model,
            api_key=runtime.get("api_key"),
            base_url=runtime.get("base_url"),
            provider=runtime.get("provider"),
            api_mode=runtime.get("api_mode"),
            acp_command=runtime.get("command"),
            acp_args=runtime.get("args"),
            max_iterations=max_iterations,
            reasoning_config=reasoning_config,
            prefill_messages=prefill_messages,
            fallback_model=fallback_model,
            credential_pool=credential_pool,
            providers_allowed=pr.get("only"),
            providers_ignored=pr.get("ignore"),
            providers_order=pr.get("order"),
            provider_sort=pr.get("sort"),
            openrouter_min_coding_score=(_cfg.get("openrouter") or {}).get("min_coding_score"),
            enabled_toolsets=_resolve_cron_enabled_toolsets(job, _cfg),
            disabled_toolsets=_resolve_cron_disabled_toolsets(_cfg),
            quiet_mode=True,
            # Cron jobs should always inherit the user's SOUL.md identity from
            # HERMES_HOME. When a workdir is configured, also inject project
            # context files (AGENTS.md / CLAUDE.md / .cursorrules) from there.
            # Without a workdir, keep cwd context discovery disabled.
            skip_context_files=not bool(_job_workdir),
            load_soul_identity=True,
            skip_memory=True,  # Cron system prompts would corrupt user representations
            platform="cron",
            session_id=_cron_session_id,
            session_db=_session_db,
        )
        
        # Run the agent with an *inactivity*-based timeout: the job can run
        # for hours if it's actively calling tools / receiving stream tokens,
        # but a hung API call or stuck tool with no activity for the configured
        # duration is caught and killed.  Default 600s (10 min inactivity);
        # override via HERMES_CRON_TIMEOUT env var.  0 = unlimited.
        #
        # Uses the agent's built-in activity tracker (updated by
        # _touch_activity() on every tool call, API call, and stream delta).
        _raw_cron_timeout = os.getenv("HERMES_CRON_TIMEOUT", "").strip()
        if _raw_cron_timeout:
            try:
                _cron_timeout = float(_raw_cron_timeout)
            except (ValueError, TypeError):
                logger.warning(
                    "Invalid HERMES_CRON_TIMEOUT=%r; using default 600s",
                    _raw_cron_timeout,
                )
                _cron_timeout = 600.0
        else:
            _cron_timeout = 600.0
        _cron_inactivity_limit = _cron_timeout if _cron_timeout > 0 else None
        _POLL_INTERVAL = 5.0
        _cron_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        # Preserve scheduler-scoped ContextVar state (for example skill-declared
        # env passthrough registrations) when the cron run hops into the worker
        # thread used for inactivity timeout monitoring.
        _cron_context = contextvars.copy_context()
        _cron_future = _cron_pool.submit(_cron_context.run, agent.run_conversation, prompt)
        _inactivity_timeout = False
        try:
            if _cron_inactivity_limit is None:
                # Unlimited — just wait for the result.
                result = _cron_future.result()
            else:
                result = None
                while True:
                    done, _ = concurrent.futures.wait(
                        {_cron_future}, timeout=_POLL_INTERVAL,
                    )
                    if done:
                        result = _cron_future.result()
                        break
                    # Agent still running — check inactivity.
                    _idle_secs = 0.0
                    if hasattr(agent, "get_activity_summary"):
                        try:
                            _act = agent.get_activity_summary()
                            _idle_secs = _act.get("seconds_since_activity", 0.0)
                        except Exception:
                            pass
                    if _idle_secs >= _cron_inactivity_limit:
                        _inactivity_timeout = True
                        break
        except Exception:
            _cron_pool.shutdown(wait=False, cancel_futures=True)
            raise
        finally:
            _cron_pool.shutdown(wait=False, cancel_futures=True)

        if _inactivity_timeout:
            # Build diagnostic summary from the agent's activity tracker.
            _activity = {}
            if hasattr(agent, "get_activity_summary"):
                try:
                    _activity = agent.get_activity_summary()
                except Exception:
                    pass
            _last_desc = _activity.get("last_activity_desc", "unknown")
            _secs_ago = _activity.get("seconds_since_activity", 0)
            _cur_tool = _activity.get("current_tool")
            _iter_n = _activity.get("api_call_count", 0)
            _iter_max = _activity.get("max_iterations", 0)

            logger.error(
                "Job '%s' idle for %.0fs (inactivity limit %.0fs) "
                "| last_activity=%s | iteration=%s/%s | tool=%s",
                job_name, _secs_ago, _cron_inactivity_limit,
                _last_desc, _iter_n, _iter_max,
                _cur_tool or "none",
            )
            if hasattr(agent, "interrupt"):
                agent.interrupt("Cron job timed out (inactivity)")
            raise TimeoutError(
                f"Cron job '{job_name}' idle for "
                f"{int(_secs_ago)}s (limit {int(_cron_inactivity_limit)}s) "
                f"— last activity: {_last_desc}"
            )

        # Guard against non-dict returns from run_conversation under error conditions
        if not isinstance(result, dict):
            raise RuntimeError(
                f"agent.run_conversation returned {type(result).__name__} instead of dict: {result!r}"
            )

        # If the agent itself reported failure (e.g. all retries exhausted on
        # API errors, model abort, mid-run interrupt), do not silently mark the
        # job as successful. run_agent populates `failed=True`/`completed=False`
        # on these paths and may put the error into `final_response`, which
        # would otherwise be delivered as if it were the agent's reply and the
        # job's `last_status` set to "ok". Raise so the except handler below
        # builds the proper failure tuple. (issue #17855)
        if result.get("failed") is True or result.get("completed") is False:
            _err_text = (
                result.get("error")
                or (result.get("final_response") or "").strip()
                or "agent reported failure"
            )
            raise RuntimeError(_err_text)

        final_response = result.get("final_response", "") or ""
        # Strip leaked placeholder text that upstream may inject on empty completions.
        if final_response.strip() == "(No response generated)":
            final_response = ""
        # Use a separate variable for log display; keep final_response clean
        # for delivery logic (empty response = no delivery).
        logged_response = final_response if final_response else "(No response generated)"
        
        output = f"""# Cron Job: {job_name}

**Job ID:** {job_id}
**Run Time:** {_hermes_now().strftime('%Y-%m-%d %H:%M:%S')}
**Schedule:** {job.get('schedule_display', 'N/A')}

## Prompt

{prompt}

## Response

{logged_response}
"""
        
        logger.info("Job '%s' completed successfully", job_name)
        return True, output, final_response, None
        
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        logger.exception("Job '%s' failed: %s", job_name, error_msg)
        
        output = f"""# Cron Job: {job_name} (FAILED)

**Job ID:** {job_id}
**Run Time:** {_hermes_now().strftime('%Y-%m-%d %H:%M:%S')}
**Schedule:** {job.get('schedule_display', 'N/A')}

## Prompt

{prompt}

## Error

```
{error_msg}
```
"""
        return False, output, "", error_msg

    finally:
        # Restore TERMINAL_CWD to whatever it was before this job ran.  We
        # only ever mutate it when the job has a workdir; see the setup block
        # at the top of run_job for the serialization guarantee.
        if _job_workdir:
            if _prior_terminal_cwd == "_UNSET_":
                os.environ.pop("TERMINAL_CWD", None)
            else:
                os.environ["TERMINAL_CWD"] = _prior_terminal_cwd
        # Clean up ContextVar session/delivery state for this job.
        clear_session_vars(_ctx_tokens)
        for _var_name in _cron_delivery_vars:
            _VAR_MAP[_var_name].set("")
        if _session_db:
            try:
                _session_db.end_session(_cron_session_id, "cron_complete")
            except (Exception, KeyboardInterrupt) as e:
                logger.debug("Job '%s': failed to end session: %s", job_id, e)
            try:
                _session_db.close()
            except (Exception, KeyboardInterrupt) as e:
                logger.debug("Job '%s': failed to close SQLite session store: %s", job_id, e)
        # Release subprocesses, terminal sandboxes, browser daemons, and the
        # main OpenAI/httpx client held by this ephemeral cron agent. Without
        # this, a gateway that ticks cron every N minutes leaks fds per job
        # until it hits EMFILE (#10200 / "too many open files").
        #
        # When the caller opted to defer teardown (passed a list), hand the live
        # agent back instead of closing it here — delivery must run against a
        # live async client, and the caller tears down afterwards (#58720).
        if defer_agent_teardown is not None:
            if agent is not None:
                defer_agent_teardown.append(agent)
        else:
            _teardown_cron_agent(agent, job_id)


def _teardown_cron_agent(agent, job_id: str) -> None:
    """Release an ephemeral cron agent's async resources.

    Split out of ``run_job``'s ``finally`` so a caller that defers teardown
    (to deliver first — #58720) can invoke the identical cleanup AFTER delivery.
    Closes the agent (subprocesses, sandboxes, browser daemons, OpenAI/httpx
    client) and reaps stale async clients whose loop has since closed. Idempotent
    and independently guarded, matching the original inline behavior.
    """
    try:
        if agent is not None:
            agent.close()
    except (Exception, KeyboardInterrupt) as e:
        logger.debug("Job '%s': failed to close agent resources: %s", job_id, e)
    # Each cron run spins up a short-lived worker thread whose event loop
    # dies as soon as the ``ThreadPoolExecutor`` shuts down. Any async
    # httpx clients cached under that loop are now unusable — reap them
    # so their transports don't accumulate in the process-global cache.
    try:
        from agent.auxiliary_client import cleanup_stale_async_clients
        cleanup_stale_async_clients()
    except Exception as e:
        logger.debug("Job '%s': failed to reap stale auxiliary clients: %s", job_id, e)


# =============================================================================
# Auto-investigation pipeline
# =============================================================================

def _collect_run_history(job_id: str, n: int = 5) -> str:
    """Return a compact history table of the last N runs for a job."""
    import re as _re
    from cron.jobs import OUTPUT_DIR
    job_dir = OUTPUT_DIR / job_id
    if not job_dir.exists():
        return "Aucun historique disponible."
    files = sorted(job_dir.glob("*.md"), key=lambda f: f.stat().st_mtime, reverse=True)[:n]
    if not files:
        return "Aucun historique disponible."
    rows = []
    for i, f in enumerate(files):
        try:
            content = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        is_failed = "(FAILED)" in content
        status = "ÉCHEC" if is_failed else "OK"
        error_snip = ""
        if is_failed:
            m = _re.search(r"## Error\s*\n+```\s*\n(.+?)```", content, _re.DOTALL)
            if m:
                error_snip = m.group(1).strip()[:80]
        rows.append(f"Run {i + 1} | {f.stem.replace('_', ' ')} | {status} | {error_snip}")
    return "\n".join(rows) if rows else "Aucun historique disponible."


def _collect_error_logs(failed_run_at: Optional[str], window_minutes: int = 5) -> str:
    """Return up to 2000 chars of error/warning log lines near the failure time."""
    import re as _re
    from datetime import datetime as _dt, timedelta as _td
    logs_path = _get_hermes_home() / "logs" / "errors.log"
    if not logs_path.exists():
        return ""
    try:
        content = logs_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    lines = content.splitlines()
    if not failed_run_at:
        return "\n".join(lines[-30:])[:2000]
    try:
        failed_dt = _dt.fromisoformat(failed_run_at).replace(tzinfo=None)
    except (ValueError, TypeError):
        return "\n".join(lines[-30:])[:2000]
    window = _td(minutes=window_minutes)
    start, end = failed_dt - window, failed_dt + window
    relevant = []
    for line in lines:
        m = _re.match(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})", line)
        if m:
            try:
                line_dt = _dt.fromisoformat(m.group(1).replace(" ", "T"))
                if start <= line_dt <= end:
                    relevant.append(line)
                continue
            except ValueError:
                pass
        if "ERROR" in line or "WARNING" in line:
            relevant.append(line)
    return "\n".join(relevant[-50:])[:2000]


def _write_raw_materials(
    job: dict, error: str, output: str, history: str, logs: str, inv_id: str
) -> dict:
    """Write raw investigation materials to separate labeled files.

    Returns a dict of {label: path} for Hermes Level 1 to read and triage.
    The scheduler does NOT decide what matters — Hermes does.
    """
    import json as _json

    base = f"/tmp/hermes-inv-{inv_id}"
    paths: dict = {}

    _f_error = f"{base}-error.txt"
    with open(_f_error, "w", encoding="utf-8") as _fh:
        _fh.write(error or "(aucune erreur capturée)")
    paths["error"] = _f_error

    _f_output = f"{base}-output.txt"
    _MAX = 6000
    out = output or "(output non disponible)"
    if len(out) > _MAX:
        half = _MAX // 2
        out = out[:half] + "\n\n[... tronqué ...]\n\n" + out[-half:]
    with open(_f_output, "w", encoding="utf-8") as _fh:
        _fh.write(out)
    paths["output"] = _f_output

    _f_history = f"{base}-history.txt"
    with open(_f_history, "w", encoding="utf-8") as _fh:
        _fh.write(history or "Aucun historique disponible.")
    paths["history"] = _f_history

    _f_logs = f"{base}-logs.txt"
    with open(_f_logs, "w", encoding="utf-8") as _fh:
        _fh.write(logs or "(aucun log disponible)")
    paths["logs"] = _f_logs

    _f_job = f"{base}-job.json"
    job_info = {
        "id": job.get("id", "?"),
        "name": job.get("name", "inconnu"),
        "mode": "script no_agent" if job.get("no_agent") else "LLM prompt",
        "schedule": job.get("schedule_display") or str(job.get("schedule", "?")),
        "last_run_at": job.get("last_run_at", "inconnue"),
        "what": str(job.get("prompt") or job.get("script") or "(non disponible)")[:500],
    }
    with open(_f_job, "w", encoding="utf-8") as _fh:
        _json.dump(job_info, _fh, indent=2, ensure_ascii=False)
    paths["job"] = _f_job

    return paths


def _build_hermes_orchestration_prompt(
    job_name: str, inv_id: str, materials: dict, report_path: str,
    har_thread_id: Optional[str] = None,
) -> str:
    """Build the orchestration prompt for Hermes Level 1 agent.

    Hermes receives raw material file paths, not a pre-baked Claude Code prompt.
    It triages the evidence, decides what is the immediate error vs contextual noise,
    builds the Claude Code prompt itself, then manages the HAR session.

    ``har_thread_id`` is the investigation's dedicated Discord forum thread
    (opened by cron.discord_forum.open_investigation_thread before the agent
    runs). When present, the HAR session is bound to it via --thread-id so
    watchdog notifications land in the investigation's own journal. When
    absent (Discord down/unconfigured), the session is created WITHOUT a
    thread — env -u scrubs the session-identity vars because the shared
    terminal snapshot can carry another mission's HERMES_SESSION_THREAD_ID/KEY
    (cross-session contamination) and create-har-session.sh falls back on
    them; without a bracket the watchdog skips cleanly instead of routing to
    a wrong thread.
    """
    short_id = inv_id.replace("inv_", "")[:8]
    slug = f"inv-{short_id}"
    if har_thread_id:
        har_create_cmd = (
            f"bash ~/.hermes/skills/autonomous-ai-agents/har-session/scripts/"
            f"create-har-session.sh {slug} --thread-id {har_thread_id}"
        )
    else:
        har_create_cmd = (
            f"env -u HERMES_SESSION_THREAD_ID -u HERMES_SESSION_KEY "
            f"bash ~/.hermes/skills/autonomous-ai-agents/har-session/scripts/"
            f"create-har-session.sh {slug} --no-thread"
        )
    return (
        f"Tu es Hermes, orchestrateur Level 1 d'investigation de jobs cron.\n"
        f"Job : {job_name} | Investigation : {inv_id}\n\n"

        f"━━━ ÉTAPE 1 — LIS LES MATÉRIAUX BRUTS ━━━\n\n"
        f"Lis ces fichiers dans cet ordre :\n\n"
        f"cat {materials['error']}      # Erreur immédiate : ce qui a fait planter CE run\n"
        f"cat {materials['output']}     # Stdout/stderr du run échoué\n"
        f"cat {materials['job']}        # Identité et mission du job\n"
        f"cat {materials['history']}    # Historique des runs (contexte)\n"
        f"cat {materials['logs']}       # Logs système autour de l'échec (contexte)\n\n"

        f"━━━ ÉTAPE 2 — TRIAGE ÉDITORIAL ━━━\n\n"
        f"Avant de contacter Claude Code, réponds à ces 3 questions :\n\n"
        f"Q1. Quelle est l'ERREUR IMMÉDIATE ?\n"
        f"    → Signal PRIMAIRE : {materials['error']} + {materials['output']}\n"
        f"    → La question centrale est : 'Pourquoi {job_name} a-t-il échoué\n"
        f"      avec CETTE erreur à CET instant ?'\n\n"
        f"Q2. Les logs ({materials['logs']}) contiennent-ils des signaux FORTS MAIS NON CAUSAUX ?\n"
        f"    ⚠️  PIÈGE : les logs peuvent contenir des erreurs passées réelles\n"
        f"      (d'autres processus, d'autres moments) sans rapport avec l'échec immédiat.\n"
        f"    → Identifie explicitement : lié à l'échec immédiat / non lié.\n"
        f"    → Un signal fort dans les logs n'est PAS forcément LA cause.\n\n"
        f"Q3. Formule la question centrale en une phrase.\n"
        f"    Cette phrase ouvre le prompt que tu vas écrire pour Claude Code.\n\n"

        f"━━━ ÉTAPE 3 — CRÉE LA SESSION HAR ━━━\n\n"
        f"{har_create_cmd}\n"
        f"sleep 8\n\n"

        f"━━━ ÉTAPE 4 — CONSTRUIS LE PROMPT POUR CLAUDE CODE ━━━\n\n"
        f"Écris ce prompt toi-même (résultat de ton triage). Structure :\n\n"
        f"  [Ligne 1] La question centrale (Q3)\n\n"
        f"  [ERREUR IMMÉDIATE] Verbatim de {materials['error']} et {materials['output']}\n\n"
        f"  [CE QUE FAIT CE JOB] Verbatim de {materials['job']}\n\n"
        f"  [CONTEXTE] Seulement si utile après Q2 — avec ce label explicite :\n"
        f"    'CONTEXTE (peut contenir des erreurs non liées à l'échec immédiat — à ne pas confondre avec la cause)'\n\n"
        f"  [MISSION] Produire un rapport structuré avec ces 4 sections exactes :\n"
        f"    ### 1. Cause racine\n"
        f"    ### 2. Action corrective\n"
        f"    ### 3. Criticité  (urgent | à planifier | mineur)\n"
        f"    ### 4. Infos manquantes\n\n"
        f"  [ÉCRITURE] Écrire le rapport dans : {report_path}\n\n"
        f"  [PÉRIMÈTRE] Le rapport est le livrable FINAL. Investigation en lecture\n"
        f"    seule : ne pas appliquer de correctif, ne pas proposer de l'appliquer,\n"
        f"    ne pas demander de décision ('veux-tu que je…' interdit). La décision\n"
        f"    de correction passe UNIQUEMENT par le 👍 du dashboard H², qui déclenche\n"
        f"    l'exécution du plan séparément. Après l'écriture du rapport : terminé.\n\n"
        f"Envoie ce prompt via tmux paste-buffer (pas send-keys direct).\n\n"

        f"━━━ ÉTAPE 5 — SURVEILLE ET RECADRE ━━━\n\n"
        f"Toutes les ~20s : tmux capture-pane -t SESSION_NAME -p -S -40\n"
        f"• Dialog de permission → tmux send-keys -t SESSION_NAME '2' Enter\n"
        f"• Claude Code investigue quelque chose d'autre que l'erreur immédiate\n"
        f"  → Envoie : 'Focus sur [question_centrale]. Ignore les autres signaux pour l'instant.'\n"
        f"• Claude Code propose d'appliquer un correctif ou demande une décision\n"
        f"  → Réponds : 'Non — écris le rapport dans {report_path} et termine.\n"
        f"    La décision passe par le dashboard.' Ne relaie JAMAIS cette\n"
        f"    sollicitation vers Dominus (Discord ou autre).\n"
        f"• Ne JAMAIS pré-saisir de commande corrective dans la ligne de saisie\n"
        f"  de Claude Code, même sans l'envoyer. Le seul canal de décision est\n"
        f"  le 👍 du dashboard H².\n"
        f"• Rapport prêt : test -f {report_path} && echo READY\n\n"

        f"━━━ ÉTAPE 6 — COLLECTE ━━━\n\n"
        f"Quand {report_path} existe : lis-le et retourne son contenu tel quel.\n"
        f"Ne pose aucune question à Dominus et n'ajoute aucune proposition d'action :\n"
        f"la livraison informative et la validation 👍 sont gérées par le pipeline.\n\n"
        f"Timeout : 15 min. Si absent après 15 min :\n"
        f"retourne 'INVESTIGATION_TIMEOUT: Claude Code n\\'a pas produit de rapport.'"
    )


def _parse_investigation_report(response: str) -> dict:
    """Parse the 4-section structured report from the agent's response."""
    import re as _re

    def _extract(num: int) -> str:
        m = _re.search(
            rf"###\s*{num}\.\s*[^\n]+\n(.*?)(?=###\s*\d+\.|$)", response, _re.DOTALL
        )
        return m.group(1).strip() if m else ""

    root_cause = _extract(1)
    action = _extract(2)
    crit_raw = _extract(3)
    missing = _extract(4)

    crit_lower = crit_raw.lower()
    if "urgent" in crit_lower:
        criticality = "urgent"
    elif "planifier" in crit_lower:
        criticality = "à planifier"
    elif "mineur" in crit_lower:
        criticality = "mineur"
    else:
        criticality = "à planifier"

    crit_reason = crit_raw
    for lvl in ("urgent", "à planifier", "mineur"):
        crit_reason = crit_reason.replace(lvl, "").lstrip(" |—").strip()

    return {
        "root_cause": root_cause or response[:500],
        "action": action or "Voir le rapport complet.",
        "criticality": criticality,
        "criticality_reason": crit_reason[:300],
        "missing_info": missing or "Aucune.",
        "raw_response": response,
    }


def _format_investigation_delivery(job_name: str, report: dict, inv_id: str) -> str:
    """Format the investigation report for platform delivery."""
    emoji = {"urgent": "🔴", "à planifier": "🟡", "mineur": "🟢"}.get(
        report.get("criticality", ""), "⚪"
    )
    return (
        f"🔍 Investigation automatique — {job_name}\n\n"
        f"Cause racine\n{report.get('root_cause', '—')}\n\n"
        f"Action corrective\n{report.get('action', '—')}\n\n"
        f"Criticité {emoji} {report.get('criticality', '—').upper()}\n"
        f"{report.get('criticality_reason', '')}\n\n"
        f"Validation requise dans le dashboard H² (ref: {inv_id})"
    )


def _format_execution_delivery(
    job_name: str, success: bool, details: str, inv_id: str
) -> str:
    """Format the auto-execution result for platform delivery."""
    if success:
        return (
            f"✅ Correction automatique — {job_name}\n\n"
            f"L'investigation {inv_id} a été approuvée et la correction "
            f"a été exécutée avec succès.\n\n"
            f"Détails :\n{details[:1000]}"
        )
    else:
        return (
            f"❌ Échec de correction automatique — {job_name}\n\n"
            f"L'investigation {inv_id} a été approuvée mais la correction "
            f"a échoué.\n\n"
            f"Erreur :\n{details[:1000]}"
        )


def _classify_execution_verdict(
    final: str, *, completed: bool, exit_reason: str = ""
) -> "tuple[bool, str]":
    """Classify a correction-agent run as success or failure.

    The execution prompt mandates a verdict line — ``SUCCESS`` or
    ``FAILED: <raison>`` — as the LAST line of the report.  Substring
    matching over the whole report was wrong twice over (inv_5018626767d9,
    2026-06-07): a materially successful fix whose report merely *mentions*
    the word "failed" (« marque ce run en status: failed ») was classified
    failed, while a truncated max_iterations run whose forced summary
    happens to contain "SUCCESS" would have been classified successful.
    Hence: only the final verdict line counts, and a turn that did not
    complete (max_iterations_reached, budget_exhausted, interrupted…) can
    never be a success — its report is a forced summary, not a verified
    outcome.

    Returns ``(success, reason)`` where ``reason`` is a short human-readable
    explanation used in logs and prepended to the archived execution_output
    on failure.
    """
    text = (final or "").strip()
    if not text:
        return False, "réponse finale vide"
    if not completed:
        return False, (
            f"run agent non complété ({exit_reason or 'raison inconnue'}) "
            "— résultat indéterminé"
        )
    last_line = ""
    for line in reversed(text.splitlines()):
        if line.strip():
            last_line = line.strip()
            break
    # Tolerate markdown emphasis around the verdict ("**SUCCESS**", "`FAILED: x`").
    normalized = last_line.strip("*_`# ").upper()
    if normalized.startswith("FAILED"):
        return False, f"verdict final: {last_line[:120]}"
    if normalized.startswith("SUCCESS"):
        return True, "verdict final: SUCCESS"
    return False, (
        "rapport sans ligne de verdict finale SUCCESS/FAILED "
        f"(dernière ligne: {last_line[:80]!r})"
    )


def _execute_correction(inv_id: str, job: dict) -> None:
    """Auto-execute the correction plan after Dominus approval.

    Spawns a lightweight Hermes agent that reads the investigation report
    and job context, formulates the fix commands, executes them, verifies
    success, and archives the result.  Runs in a daemon thread — must never
    propagate exceptions to the caller.
    """
    from cron.investigations import (
        get_investigation,
        set_execution_result as _inv_set_exec_result,
    )
    job_name = job.get("name") or job.get("id") or "inconnu"

    try:
        inv = get_investigation(inv_id)
        if not inv:
            logger.warning("execute_correction: investigation %s not found", inv_id)
            return

        report = inv.get("report", {})
        action = report.get("action", "")
        root_cause = report.get("root_cause", "")

        if not action:
            logger.warning(
                "execute_correction: investigation %s has no action in report", inv_id
            )
            _inv_set_exec_result(inv_id, False, "Aucune action corrective dans le rapport.")
            return

        # Build a focused prompt for the execution agent
        prompt = (
            f"Tu es un agent d'exécution de correction. Tu reçois un diagnostic "
            f"et un plan d'action validé par Dominus. Ton rôle est d'EXÉCUTER "
            f"la correction sur le système.\n\n"
            f"━━━ CONTEXTE ━━━\n"
            f"Job : {job_name}\n"
            f"Investigation : {inv_id}\n\n"
            f"━━━ DIAGNOSTIC ━━━\n"
            f"{root_cause}\n\n"
            f"━━━ ACTION CORRECTIVE À EXÉCUTER ━━━\n"
            f"{action}\n\n"
            f"━━━ INSTRUCTIONS ━━━\n"
            f"1. Analyse l'action corrective et formule les commandes shell nécessaires.\n"
            f"2. Exécute chaque commande une par une, en vérifiant le succès.\n"
            f"3. Si une commande échoue, annule la séquence et signale l'erreur.\n"
            f"4. Vérifie que la correction a bien résolu le problème.\n"
            f"5. Retourne un résumé de ce qui a été fait et le résultat.\n\n"
            f"Rapport de fin : ligne 'SUCCESS' ou 'FAILED: <raison>' en dernière ligne."
        )

        from run_agent import AIAgent
        from hermes_cli.runtime_provider import resolve_runtime_provider
        from hermes_constants import parse_reasoning_effort

        _cfg = {}
        try:
            import yaml
            cfg_path = str(get_hermes_home() / "config.yaml")
            if os.path.exists(cfg_path):
                with open(cfg_path, encoding="utf-8") as _f:
                    _cfg = yaml.safe_load(_f) or {}
                _cfg = _expand_env_vars(_cfg)
        except Exception:
            pass

        model = os.getenv("HERMES_MODEL") or ""
        _model_cfg = _cfg.get("model", {})
        if isinstance(_model_cfg, str):
            model = _model_cfg
        elif isinstance(_model_cfg, dict):
            model = _model_cfg.get("default", model)

        reasoning_config = parse_reasoning_effort(
            str(_cfg.get("agent", {}).get("reasoning_effort", "")).strip()
        )
        runtime = resolve_runtime_provider(requested=job.get("provider"))

        agent = AIAgent(
            model=model,
            api_key=runtime.get("api_key"),
            base_url=runtime.get("base_url"),
            provider=runtime.get("provider"),
            api_mode=runtime.get("api_mode"),
            max_iterations=30,
            reasoning_config=reasoning_config,
            quiet_mode=True,
            skip_context_files=True,
            load_soul_identity=False,
            skip_memory=True,
            platform="cron",
            session_id=f"exec_{inv_id[:12]}",
            disabled_toolsets=["cronjob", "messaging", "clarify"],
        )

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as _pool:
                _ctx = contextvars.copy_context()
                _fut = _pool.submit(_ctx.run, agent.run_conversation, prompt)
                result = _fut.result(timeout=300)

            if not isinstance(result, dict):
                raise RuntimeError(f"Unexpected result type: {type(result).__name__}")

            final = (result.get("final_response") or "").strip()
            success, verdict_reason = _classify_execution_verdict(
                final,
                completed=bool(result.get("completed")),
                exit_reason=str(result.get("turn_exit_reason") or ""),
            )

            if success:
                _inv_set_exec_result(inv_id, True, final)
                logger.info(
                    "Correction for investigation %s succeeded (%s)",
                    inv_id, verdict_reason,
                )
            else:
                # Prepend the verdict so the archived execution_output (and
                # the dashboard "Détails d'exécution" pane) states WHY the
                # run was classified failed instead of opening with the
                # agent's own prose ("Correction exécutée." read as the
                # failure reason — inv_5018626767d9).
                _inv_set_exec_result(
                    inv_id, False, f"[ÉCHEC — {verdict_reason}]\n\n{final}"
                )
                logger.warning(
                    "Correction for investigation %s failed (%s): %s",
                    inv_id, verdict_reason, final[:300],
                )

            # Deliver result to the job's configured target
            delivery = _format_execution_delivery(
                job_name, success, final, inv_id
            )
            try:
                _deliver_result(job, delivery)
            except Exception as _de:
                logger.warning(
                    "Execution result delivery for %s failed: %s", inv_id, _de
                )

        except concurrent.futures.TimeoutError:
            # NOT a clean failure: the future is abandoned at the 5-min wall but
            # the agent thread cannot be killed and may still be running, so the
            # real state is INDETERMINATE — surfaced as 'à reprendre' on the dash.
            _inv_set_exec_result(
                inv_id, False, "Timeout: la correction a pris plus de 5 minutes.",
                failure_kind="timeout",
            )
            logger.warning("Correction for investigation %s timed out", inv_id)
        except Exception as exc:
            _inv_set_exec_result(inv_id, False, str(exc), failure_kind="crash")
            logger.warning("Correction for investigation %s failed: %s", inv_id, exc)
        finally:
            try:
                agent.close()
            except Exception:
                pass

    except Exception as exc:
        logger.error(
            "execute_correction: investigation %s crashed: %s", inv_id, exc
        )
        # Investigation would stay stuck in "approved" forever if we don't archive here.
        try:
            _inv_set_exec_result(inv_id, False, f"Crash avant exécution : {exc}")
        except Exception:
            pass


# =============================================================================
# Post-approval correction engines
#
# Dominus, 2026-06-13 (revised): on 👍 of a cron investigation, the SCHEDULER
# must NOT spawn or steer Claude Code itself. It launches an autonomous,
# observable Hermes ORCHESTRATOR mission (`spawn_cron_fix_orchestrator`, the
# DEFAULT engine), and that mission is what creates and pilots the visible
# Claude Code (Opus 4.8) HaR/tmux session: readiness, prompt delivery,
# post-injection check, monitoring, PermissionRequest policy, recadrage,
# verdict, and H² state update.
#
# Two opt-in engines remain (HERMES_CRON_FIX_ENGINE):
#   - 'har'    → `spawn_cron_fix_har`: the scheduler directly creates+pastes the
#                HaR session (the pre-revision behaviour, kept for fallback).
#   - 'legacy' → `_execute_correction`: a headless Hermes AIAgent does the fix.
#
# The HaR helpers below (_build_cron_fix_prompt, tmux paste/monitor) back the
# 'har' engine and are also reusable building blocks for the orchestrator.
# =============================================================================


def _har_create_script() -> str:
    """Absolute path to the deterministic HaR session creator.

    The same script Hermes Level 1 uses for the investigation phase. Resolved at
    call time via expanduser so a redirected HOME never freezes the path.
    """
    return os.path.expanduser(
        "~/.hermes/skills/autonomous-ai-agents/har-session/scripts/create-har-session.sh"
    )


def _build_cron_fix_prompt(inv_id: str, job: dict, report: dict) -> str:
    """Build the correction prompt injected into the visible Claude Code session.

    Assembled from the approved investigation report (root_cause, action,
    raw_response) and the job identity. Mandates: confirm the cause, apply a
    minimal fix, verify, never commit/push without an explicit Go, and end with a
    final-line verdict (``SUCCESS`` | ``FAILED: <raison>``) — also written to a
    verdict file so the optional completion monitor can read it reliably instead
    of scraping the live TUI.
    """
    job_name = job.get("name") or job.get("id") or "inconnu"
    job_id = job.get("id", "?")
    schedule = job.get("schedule_display") or str(job.get("schedule", "?"))
    what = str(job.get("prompt") or job.get("script") or "(non disponible)")[:800]
    root_cause = (report.get("root_cause") or "(non précisée)").strip()
    action = (report.get("action") or "(non précisée)").strip()
    raw = (report.get("raw_response") or "").strip()
    if len(raw) > 4000:
        raw = raw[:4000] + "\n[... rapport tronqué ...]"
    verdict_path = f"/tmp/hermes-fix-{inv_id}.verdict"

    raw_block = (
        f"━━━ RAPPORT D'INVESTIGATION (contexte) ━━━\n{raw}\n\n" if raw else ""
    )
    return (
        f"Tu es Claude Code (Opus 4.8) dans une session HaR visible. Hermès te confie "
        f"l'EXÉCUTION d'une correction validée par Dominus (👍) après une investigation "
        f"de job cron. Tu fais le vrai travail de correction ; Hermès pilote et observe.\n\n"
        f"━━━ CONTEXTE ━━━\n"
        f"Job           : {job_name} ({job_id})\n"
        f"Investigation : {inv_id}\n"
        f"Planification : {schedule}\n"
        f"Ce que fait le job :\n{what}\n\n"
        f"━━━ CAUSE RACINE (diagnostic à confirmer) ━━━\n{root_cause}\n\n"
        f"━━━ ACTION CORRECTIVE VALIDÉE ━━━\n{action}\n\n"
        f"{raw_block}"
        f"━━━ TA MISSION ━━━\n"
        f"1. CONFIRME la cause racine en inspectant le système (lis les fichiers / logs "
        f"concernés AVANT d'agir). Si le diagnostic est faux, dis-le et vise la vraie cause.\n"
        f"2. APPLIQUE la correction MINIMALE et chirurgicale qui résout la cause. "
        f"Pas de refonte, pas de changement hors périmètre.\n"
        f"3. VÉRIFIE que la correction fonctionne (relance la commande / le job, teste, "
        f"relis les logs).\n"
        f"4. NE COMMIT NI NE PUSH sans Go EXPLICITE de Dominus. Pas de `git add -A`. "
        f"Si un commit semble nécessaire, prépare le diff et DEMANDE — n'exécute pas.\n"
        f"5. Termine par un court compte-rendu. La TOUTE DERNIÈRE LIGNE de ta réponse "
        f"doit être EXACTEMENT l'une de :\n"
        f"     SUCCESS\n"
        f"     FAILED: <raison>\n"
        f"   et écris cette même ligne de verdict dans un fichier :\n"
        f"     printf 'SUCCESS\\n' > {verdict_path}\n"
        f"   (ou `printf 'FAILED: <raison>\\n' > {verdict_path}`).\n\n"
        f"Contraintes Dominus : corrections chirurgicales, lis avant d'écrire, ne supprime "
        f"rien d'inattendu, ne touche pas à l'authentification Claude (pas de /logout, pas "
        f"de suppression de ~/.claude/sessions). Si tu es bloqué ou si une décision dépasse "
        f"ton mandat, écris ta question puis termine par `FAILED: <raison>` plutôt que d'agir "
        f"dans le doute."
    )


def _tmux_capture(session: str, lines: int = 60) -> str:
    """Return the last ``lines`` of a tmux pane, or '' on any failure."""
    try:
        cp = subprocess.run(
            ["tmux", "capture-pane", "-t", session, "-p", "-S", f"-{lines}"],
            capture_output=True, text=True, timeout=10,
        )
        if cp.returncode == 0:
            return cp.stdout or ""
    except Exception:
        pass
    return ""


def _wait_for_claude_ready(session: str, timeout: float = 25.0, poll: float = 1.0) -> bool:
    """Poll the tmux pane until the Claude Code TUI looks ready for input.

    Best-effort readiness detection so the prompt is not pasted into a shell
    that has not yet launched ``claude`` (the worst queued-input failure). Ready
    when a known TUI marker appears (footer hint / bypass-permissions banner /
    welcome) or the input caret line (``>``) is rendered. Returns False on
    timeout — the caller still proceeds after a settle delay, since the
    create script established that ``claude`` boots within a few seconds.
    """
    import time as _time
    markers = (
        "? for shortcuts", "for shortcuts", "bypass permissions",
        "bypassing permissions", "welcome to claude",
    )
    deadline = _time.monotonic() + timeout
    while _time.monotonic() < deadline:
        pane = _tmux_capture(session)
        low = pane.lower()
        if any(m in low for m in markers):
            return True
        for line in pane.splitlines():
            # Strip leading box-drawing borders/spaces; the Claude input line
            # renders as "│ > " inside the prompt box.
            stripped = line.strip().lstrip("│|").strip()
            if stripped.startswith(">"):
                return True
        _time.sleep(poll)
    return False


def _inject_prompt_via_buffer(session: str, prompt_path: str, inv_id: str) -> "tuple[bool, str]":
    """Inject the correction prompt into the HaR session via tmux buffers.

    ``load-buffer`` + ``paste-buffer -p`` (bracketed paste) + a settle delay +
    a single ``Enter``. Bracketed paste makes the multi-line prompt land
    atomically — its embedded newlines do NOT each submit — and the settle delay
    before Enter avoids the queued-input race where Enter is processed before the
    TUI finished rendering the paste. Returns ``(injected, error)``.
    """
    import time as _time
    if not prompt_path or not os.path.exists(prompt_path):
        return False, "fichier prompt absent"
    buf = f"hermes-fix-{inv_id[:16]}"
    _time.sleep(2.0)  # settle: TUI may be ready-ish but still painting
    try:
        subprocess.run(
            ["tmux", "load-buffer", "-b", buf, prompt_path],
            check=True, capture_output=True, text=True, timeout=10,
        )
        subprocess.run(
            ["tmux", "paste-buffer", "-d", "-p", "-b", buf, "-t", session],
            check=True, capture_output=True, text=True, timeout=10,
        )
        _time.sleep(1.5)  # let the paste render before submitting
        subprocess.run(
            ["tmux", "send-keys", "-t", session, "Enter"],
            check=True, capture_output=True, text=True, timeout=10,
        )
        return True, ""
    except subprocess.CalledProcessError as e:
        return False, ((e.stderr or "") or str(e))[:300]
    except Exception as e:
        return False, str(e)[:300]


def _monitor_har_fix(
    inv_id: str, job: dict, session: str, max_wait: float = 1800.0, poll: float = 20.0
) -> None:
    """Best-effort completion monitor (opt-in via HERMES_CRON_HAR_MONITOR=1).

    Polls for the verdict file the correction prompt asks Claude to write
    (``/tmp/hermes-fix-<inv_id>.verdict``). On a clear ``SUCCESS`` / ``FAILED``
    verdict it archives the investigation (``set_execution_result``) and delivers
    the result. If the verdict never appears it does NOTHING — the record stays
    'har_running' (never a false green). Reads a file, not the live TUI, so the
    verdict is reliable. OFF by default in V1: the session stays visibly
    'har_running' until verified (documented next step).
    """
    import time as _time
    from cron.investigations import (
        get_investigation,
        set_execution_result as _inv_set_exec_result,
    )
    job_name = job.get("name") or job.get("id") or "inconnu"
    verdict_path = f"/tmp/hermes-fix-{inv_id}.verdict"
    deadline = _time.monotonic() + max_wait
    while _time.monotonic() < deadline:
        cur = get_investigation(inv_id)
        if not cur or cur.get("status") == "archived":
            return  # manually archived / superseded — stop watching
        if os.path.exists(verdict_path):
            try:
                with open(verdict_path, encoding="utf-8") as _fh:
                    verdict = _fh.read().strip()
            except OSError:
                verdict = ""
            success, reason = _classify_execution_verdict(verdict, completed=True)
            _inv_set_exec_result(
                inv_id, success,
                verdict if success else f"[ÉCHEC — {reason}]\n\n{verdict}",
            )
            try:
                _deliver_result(
                    job, _format_execution_delivery(job_name, success, verdict, inv_id)
                )
            except Exception as _de:
                logger.warning("Investigation %s: HaR result delivery failed: %s", inv_id, _de)
            logger.info(
                "Investigation %s: HaR monitor archived (success=%s, %s)",
                inv_id, success, reason,
            )
            return
        _time.sleep(poll)
    logger.info(
        "Investigation %s: HaR monitor timed out after %ds — staying har_running",
        inv_id, int(max_wait),
    )


def _inject_and_monitor_har_fix(
    inv_id: str, job: dict, session: str, prompt_path: Optional[str]
) -> None:
    """Background worker: wait for the TUI, inject the prompt, optionally monitor.

    Runs in a daemon thread spawned by :func:`spawn_cron_fix_har` so the HTTP
    request returns quickly. Never archives on its own (except via the opt-in
    monitor) — the session stays visibly 'har_running'.
    """
    ready = False
    injected = False
    inj_err = ""
    try:
        ready = _wait_for_claude_ready(session)
        injected, inj_err = _inject_prompt_via_buffer(session, prompt_path or "", inv_id)
    except Exception as exc:  # pragma: no cover - defensive
        inj_err = str(exc)
        logger.warning("Investigation %s: HaR inject worker crashed: %s", inv_id, exc)

    try:
        from cron.investigations import update_har_inject
        update_har_inject(inv_id, injected=injected, ready=ready, error=inj_err)
    except Exception:
        pass

    if injected:
        logger.info(
            "Investigation %s: correction prompt injected into HaR session '%s' "
            "(tui_ready=%s)", inv_id, session, ready,
        )
    else:
        logger.warning(
            "Investigation %s: HaR prompt injection FAILED for '%s': %s — session "
            "stays visible for manual paste", inv_id, session, inj_err,
        )

    monitor = os.getenv("HERMES_CRON_HAR_MONITOR", "0").strip().lower()
    if monitor in ("1", "true", "yes", "on"):
        _monitor_har_fix(inv_id, job, session)


def spawn_cron_fix_har(inv_id: str, job: dict) -> dict:
    """Spawn a VISIBLE Claude Code (Opus) HaR/tmux session for the approved fix.

    Default post-approval engine (Dominus, 2026-06-13). The fast path — build the
    prompt, create the session, record the observable state — runs synchronously
    and returns; prompt injection (which must wait for the Claude TUI) continues
    in a background daemon thread. NEVER marks success: the record stays
    'approved'/'har_running' until verified.

    Returns a small status dict for the validate endpoint::

        {"auto_execution": "har_spawned", "har_session": <tmux>}   on success
        {"auto_execution": "har_spawn_failed", "error": <message>} on failure

    On failure the investigation is archived as 'execution_failed' (explicit red,
    never stuck in 'approved' forever). Must never raise to the caller.
    """
    from cron.investigations import (
        get_investigation,
        set_execution_result as _inv_set_exec_result,
        set_har_execution as _inv_set_har,
    )
    job_name = job.get("name") or job.get("id") or "inconnu"
    try:
        inv = get_investigation(inv_id)
        if not inv:
            logger.warning("spawn_cron_fix_har: investigation %s not found", inv_id)
            return {"auto_execution": "har_spawn_failed", "error": "investigation introuvable"}

        report = inv.get("report") or {}
        if not (report.get("action") or "").strip():
            logger.warning("spawn_cron_fix_har: investigation %s has no action", inv_id)
            _inv_set_exec_result(
                inv_id, False, "Aucune action corrective dans le rapport — rien à exécuter."
            )
            return {"auto_execution": "har_spawn_failed", "error": "rapport sans action corrective"}

        # Build + persist the correction prompt (the file is also the paste source).
        prompt = _build_cron_fix_prompt(inv_id, job, report)
        prompt_path: Optional[str] = f"/tmp/hermes-fix-{inv_id}.prompt.txt"
        try:
            with open(prompt_path, "w", encoding="utf-8") as _fh:
                _fh.write(prompt)
        except OSError as _we:
            logger.warning("spawn_cron_fix_har: cannot write prompt file: %s", _we)
            prompt_path = None

        short_id = inv_id.replace("inv_", "")[:8]
        slug = f"fix-{short_id}"
        thread_id = inv.get("discord_thread_id")
        no_thread = not bool(thread_id)

        script = _har_create_script()
        if not os.path.exists(script):
            msg = f"script create-har-session.sh introuvable: {script}"
            logger.error("spawn_cron_fix_har: %s", msg)
            _inv_set_exec_result(inv_id, False, msg)
            return {"auto_execution": "har_spawn_failed", "error": msg}

        # argv: <slug> auto --model opus  (+ --thread-id N  | --no-thread)
        argv = ["bash", script, slug, "auto", "--model", "opus"]
        if thread_id:
            argv += ["--thread-id", str(thread_id)]
        else:
            argv += ["--no-thread"]

        # Scrub session-identity vars so the script never falls back on another
        # mission's thread (cross-session contamination). --thread-id, when set,
        # already wins; scrubbing is belt-and-suspenders + required for the
        # --no-thread branch. NOTE: we never set ANTHROPIC_API_KEY here — the HaR
        # session uses the logged-in Claude Code, not the Hermes API key.
        env = os.environ.copy()
        env.pop("HERMES_SESSION_THREAD_ID", None)
        env.pop("HERMES_SESSION_KEY", None)

        try:
            cp = subprocess.run(
                argv, capture_output=True, text=True, timeout=60, env=env,
            )
        except Exception as _se:
            msg = f"échec lancement create-har-session.sh: {_se}"
            logger.error("spawn_cron_fix_har: %s", msg)
            _inv_set_exec_result(inv_id, False, msg)
            return {"auto_execution": "har_spawn_failed", "error": msg}

        if cp.returncode != 0:
            err = (cp.stderr or cp.stdout or "").strip()[:800]
            msg = f"create-har-session.sh a échoué (code {cp.returncode}): {err}"
            logger.error("spawn_cron_fix_har: %s", msg)
            _inv_set_exec_result(inv_id, False, msg)
            return {"auto_execution": "har_spawn_failed", "error": msg}

        out = (cp.stdout or "").strip()
        session = out.splitlines()[-1].strip() if out else ""
        if not session:
            msg = "create-har-session.sh n'a renvoyé aucun nom de session"
            logger.error("spawn_cron_fix_har: %s", msg)
            _inv_set_exec_result(inv_id, False, msg)
            return {"auto_execution": "har_spawn_failed", "error": msg}

        # Record the observable 'har_running' state (record stays 'approved').
        _inv_set_har(
            inv_id,
            har_session=session,
            claude_model="opus",
            claude_prompt=prompt,
            claude_prompt_path=prompt_path,
            thread_id=str(thread_id) if thread_id else None,
            no_thread=no_thread,
            slug=slug,
        )
        logger.info(
            "Investigation %s: HaR fix session '%s' created for job '%s' "
            "(thread=%s)", inv_id, session, job_name, thread_id or "—(no-thread)",
        )

        # Inject the prompt in the background (waits for the Claude TUI), plus the
        # optional completion monitor.
        import threading as _threading
        _threading.Thread(
            target=_inject_and_monitor_har_fix,
            args=(inv_id, job, session, prompt_path),
            daemon=True,
            name=f"har-fix-{inv_id[:12]}",
        ).start()

        return {"auto_execution": "har_spawned", "har_session": session}

    except Exception as exc:  # never propagate to the endpoint
        logger.error("spawn_cron_fix_har: investigation %s crashed: %s", inv_id, exc)
        try:
            _inv_set_exec_result(inv_id, False, f"Crash au spawn HaR : {exc}")
        except Exception:
            pass
        return {"auto_execution": "har_spawn_failed", "error": str(exc)}


# =============================================================================
# Hermes orchestrator engine (DEFAULT post-approval engine)
#
# On 👍 the scheduler launches an autonomous, observable Hermes mission that
# OWNS the visible Claude Code HaR correction end to end. The scheduler only
# fires the mission and records the observable launch state — it never pastes a
# prompt into a TUI or watches Claude itself.
# =============================================================================


def _build_cron_orchestrator_prompt(inv_id: str, job: dict, report: dict) -> str:
    """Build the mission prompt for the autonomous Hermes orchestrator.

    The orchestrator is responsible for the WHOLE visible correction: create the
    Claude Code (Opus) HaR session, wait for readiness, deliver the correction
    prompt, verify it landed, monitor progress, answer PermissionRequests per
    policy, recadrer if Claude drifts, decide a verdict, and update the H² state
    via the cron investigation API. The scheduler does none of this directly.

    The embedded correction brief reuses :func:`_build_cron_fix_prompt` so the
    fix instructions delivered to Claude are identical to the 'har' engine.
    """
    job_name = job.get("name") or job.get("id") or "inconnu"
    job_id = job.get("id", "?")
    fix_brief = _build_cron_fix_prompt(inv_id, job, report)
    create_script = _har_create_script()
    verdict_path = f"/tmp/hermes-fix-{inv_id}.verdict"
    thread_id = report.get("discord_thread_id") or report.get("thread_id")
    # The canonical thread id lives on the investigation record, not the report;
    # ``spawn_cron_fix_orchestrator`` injects it into the report copy before
    # building this prompt. Keep a fallback here for callers/tests that pass it
    # directly in ``report``.
    return (
        f"Tu es un agent Hermès ORCHESTRATEUR autonome et observable. Dominus vient "
        f"d'approuver (👍) la correction d'une investigation de job cron. Ton rôle "
        f"n'est PAS de corriger toi-même : tu CRÉES et PILOTES une session Claude Code "
        f"(Opus 4.8) HaR/tmux VISIBLE qui fait le vrai travail, et tu la surveilles "
        f"jusqu'au verdict.\n\n"
        f"━━━ CONTEXTE ━━━\n"
        f"Job           : {job_name} ({job_id})\n"
        f"Investigation : {inv_id}\n"
        f"Thread Discord: {thread_id or '— (aucun, utiliser --no-thread)'}\n\n"
        f"━━━ TA MISSION D'ORCHESTRATION ━━━\n"
        f"1. READINESS : crée la session HaR visible avec le script déterministe :\n"
        f"     bash {create_script} fix-{inv_id.replace('inv_', '')[:8]} auto --model opus\n"
        f"   Ajoute `--thread-id {thread_id}` si cette valeur n'est pas — ; sinon "
        f"ajoute `--no-thread`. Le script renvoie le nom de session tmux sur sa dernière ligne. "
        f"Attends que le TUI Claude Code soit prêt à recevoir une entrée.\n"
        f"2. PROMPT DELIVERY : injecte le brief de correction ci-dessous dans la session "
        f"(tmux load-buffer + paste-buffer -p puis Enter), de façon ATOMIQUE.\n"
        f"3. VÉRIFICATION POST-INJECTION : confirme via capture-pane que le prompt a bien "
        f"été reçu par Claude (pas resté dans un shell, pas tronqué). Sinon, recadre / "
        f"réinjecte.\n"
        f"4. SURVEILLANCE : observe la progression. Si Claude dérive du mandat (refonte "
        f"hors périmètre, commit/push non sollicité, action destructrice), RECADRE-le.\n"
        f"5. PERMISSIONS : réponds aux PermissionRequest selon la policy Dominus — "
        f"autorise les actions de correction chirurgicale et de vérification ; REFUSE "
        f"tout commit/push sans Go explicite, toute suppression inattendue, toute "
        f"atteinte à l'auth Claude.\n"
        f"6. VERDICT : la session écrit son verdict dans {verdict_path} "
        f"(SUCCESS | FAILED: <raison>). Lis-le et statue.\n"
        f"7. MISE À JOUR H² : reflète l'état réel de l'investigation {inv_id} via l'API "
        f"cron (succès vérifié → archive résolu ; échec/timeout → état rouge actionnable, "
        f"JAMAIS un faux vert).\n\n"
        f"━━━ INVARIANTS ABSOLUS ━━━\n"
        f"- Claude Code = OAuth uniquement. N'exporte JAMAIS ANTHROPIC_API_KEY (ni depuis "
        f"ANTHROPIC_API_KEY_HERMES) dans l'environnement de la session HaR.\n"
        f"- Ne fais PAS /logout, ne supprime PAS ~/.claude/sessions.\n"
        f"- Un timeout d'orchestration n'est JAMAIS « résolu » : laisse l'investigation "
        f"en état rouge/actionnable (orchestrator_timeout / needs_attention).\n"
        f"- Pas de git add -A, pas de commit, pas de push sans Go explicite de Dominus.\n\n"
        f"━━━ BRIEF DE CORRECTION À DÉLIVRER À CLAUDE CODE (copie intégrale) ━━━\n"
        f"{fix_brief}\n"
    )


def _hermes_cli_argv() -> "list[str]":
    """Resolve the ``hermes`` CLI invocation as argv parts for the orchestrator.

    Reuses the battle-tested 3-tier resolver kanban workers use (HERMES_BIN →
    PATH shim → ``python -m hermes_cli.main``) so the orchestrator launches
    reliably from cron/systemd/detached contexts where ``hermes`` may not be on
    ``$PATH``. Falls back to the module form on any import error.
    """
    try:
        from hermes_cli.kanban_db import _resolve_hermes_argv
        return _resolve_hermes_argv()
    except Exception:  # pragma: no cover - defensive fallback
        return [sys.executable, "-m", "hermes_cli.main"]


def spawn_cron_fix_orchestrator(inv_id: str, job: dict) -> dict:
    """Launch an autonomous Hermes orchestrator mission for the approved fix.

    DEFAULT post-approval engine (Dominus, 2026-06-13 revised). The scheduler
    does NOT spawn or steer Claude Code itself; it fires a detached, observable
    ``hermes chat -q`` mission whose job is to create and pilot the visible
    Claude Code HaR correction, then records the observable launch state. NEVER
    marks success — the record stays 'approved' with ``orchestrator_running``
    fields until the orchestrator reports a verified verdict.

    Returns a small status dict for the validate/resume endpoints::

        {"auto_execution": "orchestrator_spawned", "orchestrator_pid": <pid>}
        {"auto_execution": "orchestrator_spawn_failed", "error": <message>}

    On launch failure the investigation is archived RED/actionable
    (failure_kind='orchestrator_failed', resumable) — never a deceptive green
    'resolved'. Must never raise to the caller.
    """
    from cron.investigations import (
        get_investigation,
        set_execution_result as _inv_set_exec_result,
        set_orchestrator_execution as _inv_set_orch,
    )
    job_name = job.get("name") or job.get("id") or "inconnu"
    try:
        inv = get_investigation(inv_id)
        if not inv:
            logger.warning("spawn_cron_fix_orchestrator: investigation %s not found", inv_id)
            return {
                "auto_execution": "orchestrator_spawn_failed",
                "error": "investigation introuvable",
            }

        report = dict(inv.get("report") or {})
        if inv.get("discord_thread_id") and not report.get("discord_thread_id"):
            report["discord_thread_id"] = inv.get("discord_thread_id")
        if not (report.get("action") or "").strip():
            logger.warning(
                "spawn_cron_fix_orchestrator: investigation %s has no action", inv_id
            )
            _inv_set_exec_result(
                inv_id, False,
                "Aucune action corrective dans le rapport — rien à orchestrer.",
                failure_kind="orchestrator_failed",
            )
            return {
                "auto_execution": "orchestrator_spawn_failed",
                "error": "rapport sans action corrective",
            }

        # Build + persist the orchestrator mission prompt (passed inline to the
        # CLI; the file is the durable source of truth for inspection/replay).
        prompt = _build_cron_orchestrator_prompt(inv_id, job, report)
        prompt_path: Optional[str] = (
            f"/tmp/hermes-cron-orchestrator-{inv_id}.prompt.txt"
        )
        try:
            with open(prompt_path, "w", encoding="utf-8") as _fh:
                _fh.write(prompt)
        except OSError as _we:
            logger.warning(
                "spawn_cron_fix_orchestrator: cannot write prompt file: %s", _we
            )
            prompt_path = None

        log_path = f"/tmp/hermes-cron-orchestrator-{inv_id}.log"

        # OAuth invariant: copy the current environment but NEVER pass an
        # ANTHROPIC_API_KEY into the orchestrator process: the Hermes mission may
        # spawn Claude Code via terminal, and every descendant must stay OAuth-only
        # unless the user explicitly opted into API-key Claude elsewhere. Scrub
        # session-identity vars too so the orchestrator never inherits another
        # mission's Discord thread.
        env = os.environ.copy()
        env.pop("ANTHROPIC_API_KEY", None)
        env.pop("HERMES_SESSION_THREAD_ID", None)
        env.pop("HERMES_SESSION_KEY", None)

        argv = [*_hermes_cli_argv(), "chat", "-q", prompt]

        try:
            log_f = open(log_path, "ab")
        except OSError as _le:
            log_f = None
            logger.warning(
                "spawn_cron_fix_orchestrator: cannot open log file %s: %s",
                log_path, _le,
            )
        try:
            proc = subprocess.Popen(  # noqa: S603 - argv is a fixed list
                argv,
                stdin=subprocess.DEVNULL,
                stdout=log_f or subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
        except FileNotFoundError:
            if log_f:
                log_f.close()
            msg = (
                "binaire `hermes` introuvable — impossible de lancer "
                "l'orchestrateur de correction."
            )
            logger.error("spawn_cron_fix_orchestrator: %s", msg)
            _inv_set_exec_result(
                inv_id, False, msg, failure_kind="orchestrator_failed"
            )
            return {"auto_execution": "orchestrator_spawn_failed", "error": msg}
        except Exception as _se:
            if log_f:
                log_f.close()
            msg = f"échec lancement orchestrateur Hermès : {_se}"
            logger.error("spawn_cron_fix_orchestrator: %s", msg)
            _inv_set_exec_result(
                inv_id, False, msg, failure_kind="orchestrator_failed"
            )
            return {"auto_execution": "orchestrator_spawn_failed", "error": msg}

        # Close the parent's handle after the fork/exec; the child inherited its
        # own stdout/stderr file descriptor and keeps writing to the log.
        if log_f:
            log_f.close()

        # Record the observable 'orchestrator_running' state (record stays
        # 'approved' — never a false green on mere launch).
        _inv_set_orch(
            inv_id,
            orchestrator_pid=proc.pid,
            orchestrator_log=log_path,
            orchestrator_prompt_path=prompt_path,
        )
        logger.info(
            "Investigation %s: Hermes orchestrator mission launched for job '%s' "
            "(pid=%s, log=%s)", inv_id, job_name, proc.pid, log_path,
        )
        return {
            "auto_execution": "orchestrator_spawned",
            "orchestrator_pid": proc.pid,
            "orchestrator_log": log_path,
        }

    except Exception as exc:  # never propagate to the endpoint
        logger.error(
            "spawn_cron_fix_orchestrator: investigation %s crashed: %s", inv_id, exc
        )
        try:
            _inv_set_exec_result(
                inv_id, False, f"Crash au lancement de l'orchestrateur : {exc}",
                failure_kind="orchestrator_failed",
            )
        except Exception:
            pass
        return {"auto_execution": "orchestrator_spawn_failed", "error": str(exc)}


def _post_investigation_to_discord_forum(inv_id: str) -> None:
    """Publish an investigation report to the Discord cron-investigation forum.

    Thin wrapper around :func:`cron.discord_forum.post_investigation_report`:
    the primitive already swallows Discord errors (recording
    ``discord_post_error``), so this guard only protects against an import or
    programming error and must never propagate to the investigation pipeline.
    """
    try:
        from cron.discord_forum import post_investigation_report
        post_investigation_report(inv_id)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(
            "Investigation %s: Discord forum publish failed (non-fatal): %s",
            inv_id, exc,
        )


def _post_investigation_recovery_note(inv_id: str) -> None:
    """Post the recovery note in an investigation's dedicated forum thread.

    Thin wrapper around :func:`cron.discord_forum.post_recovery_note` — the
    primitive is already idempotent and non-blocking (no thread → no-op,
    Discord failure → log only), so this guard only protects against an
    import or programming error and must never propagate to the tick.
    """
    try:
        from cron.discord_forum import post_recovery_note
        post_recovery_note(inv_id)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning(
            "Investigation %s: recovery note failed (non-fatal): %s",
            inv_id, exc,
        )


def _run_investigation(
    inv: dict, job: dict, error: str, output: str, adapters=None, loop=None
) -> None:
    """Execute the auto-investigation agent in a background daemon thread.

    Writes the structured report to investigations.json via set_report(),
    then delivers the formatted result to the job's configured delivery target.
    All exceptions are caught — must never propagate to the caller.
    """
    from cron.investigations import set_report as _inv_set_report
    inv_id = inv["id"]
    job_name = job.get("name") or job.get("id") or "inconnu"
    report_path = f"/tmp/hermes-inv-{inv_id}.md"
    agent = None
    try:
        history = _collect_run_history(job.get("id", ""), n=5)
        logs = _collect_error_logs(inv.get("failed_run_at"), window_minutes=5)

        # Write raw materials to separate files — Hermes Level 1 triages them
        materials = _write_raw_materials(job, error, output, history, logs, inv_id)

        # Open the investigation's dedicated Discord forum thread FIRST so the
        # HAR session can be bound to it (--thread-id) and every watchdog
        # notification lands in the investigation's own journal. Non-blocking:
        # on Discord failure the error is recorded on the record and the
        # pipeline continues without a thread (HAR session created bracket-less).
        har_thread_id = None
        try:
            from cron.discord_forum import open_investigation_thread
            _rec = open_investigation_thread(inv_id)
            har_thread_id = (_rec or {}).get("discord_thread_id")
        except Exception as _oe:  # pragma: no cover - defensive
            logger.warning(
                "Investigation %s: forum thread opening failed (non-fatal): %s",
                inv_id, _oe,
            )

        # Level 1 prompt: Hermes reads materials, triages, builds CC prompt, orchestrates
        prompt = _build_hermes_orchestration_prompt(
            job_name, inv_id, materials, report_path, har_thread_id=har_thread_id
        )

        from run_agent import AIAgent
        from hermes_cli.config import _expand_env_vars
        from hermes_cli.runtime_provider import resolve_runtime_provider
        from hermes_constants import parse_reasoning_effort

        _cfg: dict = {}
        try:
            import yaml
            cfg_path = str(_get_hermes_home() / "config.yaml")
            if os.path.exists(cfg_path):
                with open(cfg_path, encoding="utf-8") as _f:
                    _cfg = yaml.safe_load(_f) or {}
                _cfg = _expand_env_vars(_cfg)
        except Exception as _ce:
            logger.debug("Investigation %s: config.yaml load failed: %s", inv_id, _ce)

        model = os.getenv("HERMES_MODEL") or ""
        _model_cfg = _cfg.get("model", {})
        if isinstance(_model_cfg, str):
            model = _model_cfg
        elif isinstance(_model_cfg, dict):
            model = _model_cfg.get("default", model)

        reasoning_config = parse_reasoning_effort(
            str(_cfg.get("agent", {}).get("reasoning_effort", "")).strip()
        )

        runtime = resolve_runtime_provider(requested=job.get("provider"))

        # Increased timeout: Hermes now manages a full HAR session with Claude Code
        _inv_timeout = float(os.getenv("HERMES_CRON_INVESTIGATION_TIMEOUT", "900"))

        agent = AIAgent(
            model=model,
            api_key=runtime.get("api_key"),
            base_url=runtime.get("base_url"),
            provider=runtime.get("provider"),
            api_mode=runtime.get("api_mode"),
            max_iterations=80,
            reasoning_config=reasoning_config,
            quiet_mode=True,
            skip_context_files=True,
            load_soul_identity=False,
            skip_memory=True,
            platform="cron",
            session_id=f"inv_{inv_id}",
            disabled_toolsets=["cronjob", "messaging", "clarify"],
        )

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as _pool:
            _ctx = contextvars.copy_context()
            _fut = _pool.submit(_ctx.run, agent.run_conversation, prompt)
            try:
                result = _fut.result(timeout=_inv_timeout)
            except concurrent.futures.TimeoutError:
                _fut.cancel()
                if hasattr(agent, "interrupt"):
                    agent.interrupt("Investigation timed out")
                raise TimeoutError(
                    f"Investigation {inv_id} timed out after {int(_inv_timeout)}s"
                )

        if not isinstance(result, dict):
            raise RuntimeError(f"Unexpected result type: {type(result).__name__}")
        if result.get("failed") or not result.get("completed"):
            raise RuntimeError(result.get("error") or "Agent reported failure")

        # Prefer the report file written by Claude Code; fall back to Hermes final_response
        if os.path.exists(report_path):
            with open(report_path, "r", encoding="utf-8") as _f:
                final_response = _f.read().strip()
        else:
            final_response = (result.get("final_response") or "").strip()

        if not final_response:
            raise RuntimeError("Investigation produced no report")

        report = _parse_investigation_report(final_response)
        _updated = _inv_set_report(inv_id, report)

        # Publish a SHORT synthesis to the Discord cron-investigation forum as
        # an informative journal entry (not the full report — that lives in the
        # H² dashboard). Idempotent and non-blocking: a Discord failure is
        # recorded on the investigation but never affects the pipeline — the H²
        # dashboard stays the canonical decision channel.
        _post_investigation_to_discord_forum(inv_id)

        try:
            _deliver_result(
                job,
                _format_investigation_delivery(job_name, report, inv_id),
                adapters=adapters,
                loop=loop,
            )
        except Exception as _de:
            logger.warning("Investigation %s delivery failed: %s", inv_id, _de)

        # "Success" only when the report was actually stored — set_report
        # refuses some states (e.g. archived as superseded), and logging
        # success there masked a dropped report (live incident 2026-06-06:
        # 'completed successfully' while report=null and no forum post).
        if _updated is not None and _updated.get("report"):
            logger.info(
                "Investigation %s completed successfully for job '%s'",
                inv_id, job_name,
            )
        else:
            logger.warning(
                "Investigation %s finished for job '%s' but the report was NOT "
                "stored (status=%s) — journal/forum may be incomplete",
                inv_id, job_name, (_updated or {}).get("status"),
            )

    except Exception as exc:
        logger.error(
            "Investigation %s for job '%s' failed: %s", inv_id, job_name, exc
        )
        try:
            _inv_set_report(inv_id, {
                "root_cause": f"L'investigation automatique a échoué : {exc}",
                "action": "Investiguer manuellement.",
                "criticality": "à planifier",
                "criticality_reason": "L'agent d'investigation n'a pas pu terminer.",
                "missing_info": "L'agent d'investigation n'a pas pu terminer son analyse.",
                "raw_response": str(exc),
            })
        except Exception:
            pass
        # Every triggered investigation gets a forum synthesis — including this
        # fallback/failure/timeout path — so the journal always reflects that an
        # investigation was opened, even when the agent could not finish.
        # Idempotent: a no-op if the success path above already posted.
        _post_investigation_to_discord_forum(inv_id)
    finally:
        # Keep the investigator agent / Claude Code HAR session ALIVE on every
        # exit path (success, failure, timeout, after forum publish). We only
        # release the LLM client pool — never close() — so the session's tool
        # state (terminal, background shells, browser, tmux) survives for
        # Dominus to inspect/resume from the H² dashboard.
        if agent is not None:
            try:
                _release = getattr(agent, "release_clients", None)
                if callable(_release):
                    _release()
                # No agent.close() here by design: do not auto-kill the session.
            except Exception:
                pass


def _maybe_trigger_investigation(
    job: dict, error: str, output: str, adapters=None, loop=None
) -> None:
    """Fire an auto-investigation for a failed job if conditions allow.

    Non-blocking: the investigation runs in a daemon thread.
    All exceptions are caught — must never affect the scheduler tick.
    """
    import threading as _threading
    try:
        # Global kill switch (ops control + keeps the test suite from ever
        # spawning investigation agents: tests/conftest.py sets it to "0").
        _global_toggle = os.getenv("HERMES_CRON_AUTO_INVESTIGATE", "1").strip().lower()
        if _global_toggle in ("0", "false", "no", "off"):
            logger.debug(
                "Job '%s': HERMES_CRON_AUTO_INVESTIGATE=%s, skipping",
                job.get("id", "?"), _global_toggle,
            )
            return

        if not job.get("auto_investigate", True):
            logger.debug(
                "Job '%s': auto_investigate=False, skipping", job.get("id", "?")
            )
            return

        job_id = job.get("id", "")
        if not job_id:
            return

        from cron.investigations import is_on_cooldown, create_investigation

        if is_on_cooldown(job_id, cooldown_minutes=30):
            logger.info(
                "Job '%s': investigation on cooldown (30 min), skipping", job_id
            )
            return

        inv = create_investigation(
            job_id=job_id,
            job_name=job.get("name") or job_id,
            failed_run_at=job.get("last_run_at") or _hermes_now().isoformat(),
            last_error=error or None,
        )

        t = _threading.Thread(
            target=_run_investigation,
            args=(inv, job, error, output, adapters, loop),
            daemon=True,
            name=f"cron-inv-{inv['id']}",
        )
        t.start()
        logger.info(
            "Job '%s': investigation %s launched in background thread",
            job_id, inv["id"],
        )

    except Exception as exc:
        logger.warning(
            "_maybe_trigger_investigation for job '%s' failed (non-fatal): %s",
            job.get("id", "?"), exc,
        )


def _archive_recovered_jobs(job_ids: "List[str]") -> None:
    """Close out investigations for jobs that are healthy again.

    Archives still-investigating records for the given jobs and posts a closing
    note to each one's forum thread (otherwise the "investigation ouverte"
    placeholder dangles forever). Shared by both firing paths: ``tick`` calls it
    once with the batch that genuinely succeeded, and ``run_one_job`` calls it
    per job when no batch collector was supplied — so a job that recovers via an
    external provider's ``fire_due`` closes its investigation exactly like one
    that recovers on the built-in ticker.

    Callers must pass jobs that genuinely SUCCEEDED, never merely "processed":
    archiving on the processed flag would close investigations for jobs that
    just failed. Never raises — a bookkeeping failure must not affect firing.
    """
    if not job_ids:
        return
    try:
        from cron.investigations import (
            auto_archive_recovered_jobs,
            load_investigations as _load_invs,
        )
        _ids = set(job_ids)
        # Snapshot the in-flight investigations BEFORE archiving: those are the
        # ones transitioning to archived/job_recovered, whose dedicated forum
        # thread should get the closing note.
        _recovered_inv_ids = [
            _i["id"] for _i in _load_invs()
            if _i.get("job_id") in _ids and _i.get("status") == "investigating"
        ]
        auto_archive_recovered_jobs(list(_ids))
        for _rid in _recovered_inv_ids:
            _post_investigation_recovery_note(_rid)
    except Exception as _ae:
        logger.debug("auto_archive_recovered_jobs failed (non-fatal): %s", _ae)


def run_one_job(
    job: dict,
    *,
    adapters=None,
    loop=None,
    verbose: bool = False,
    on_success: Optional[Callable[[str], None]] = None,
    archive_recovery: bool = False,
) -> bool:
    """Run ONE due job end-to-end: execute → save output → deliver → mark.

    This is the shared firing body extracted from ``tick``'s per-job closure so
    that BOTH the built-in ticker and an external provider's ``fire_due`` (e.g.
    Chronos) run the identical sequence — no duplicated correctness.

    It does NOT decide whether the job is due, claim it, or compute the next
    run — those are the caller's concern (``tick`` advances ``next_run_at``
    under the file lock before dispatch; an external provider claims via the
    store CAS in ``fire_due``). This function only fires the given job once.

    Recovery-archiving of a job's open investigation is opt-in and mutually
    exclusive between two mechanisms:

    - ``on_success``: a per-success callback. ``tick`` passes one so it can
      collect the tick's recovered jobs and archive them ONCE per tick (batch)
      after every job has run — never per job mid-tick.
    - ``archive_recovery``: when True and no ``on_success`` is given, this
      function archives the single job's investigation itself. A scheduled fire
      (an external provider's ``fire_due``) sets this so recovery closes exactly
      as it would on the built-in ticker.

    A standalone MANUAL run (``tools/cronjob_tools._execute_job_now``) passes
    NEITHER, so it never archives — running a job by hand to inspect it must not
    silently close an open incident. Both mechanisms key off REAL success, never
    the return value, which means "processed without crashing the scheduler" and
    is True even for a job that itself failed (failure is recorded via
    ``mark_job_run``). Returns False only if processing raised.
    """
    try:
        # Run the job under the profile's secret scope. get_secret() fails
        # closed outside a scope once profile isolation is in play (multiple
        # gateway profiles / room→profile multiplexing), and cron fires from
        # the ticker thread where no per-turn scope is installed — so
        # resolve_runtime_provider() raised UnscopedSecretError before model
        # selection, breaking every cron job. Mirrors the per-turn pattern in
        # gateway/run.py (_profile_runtime_scope).
        from agent.secret_scope import (
            build_profile_secret_scope,
            reset_secret_scope,
            set_secret_scope,
        )

        # Resolve the job's execution context ONCE, here, and hand that same
        # value to both consumers below. run_job enters
        # _job_profile_context(job['profile']) internally, so resolving from
        # _get_hermes_home() here would wrap a profile:X job in the
        # scheduler-DEFAULT profile's secrets — wrong account, wrong key, and no
        # error to show for it. Resolving twice would merely narrow that window
        # rather than close it: the profile store can change between the two
        # lookups. One resolution, two consumers, no window.
        _ctx = _resolve_job_runtime_context(job["id"], job.get("profile"))

        _scope_token = set_secret_scope(build_profile_secret_scope(_ctx.home))
        # Defer the cron agent's async-resource teardown until AFTER delivery.
        # run_job normally closes the agent (and reaps stale async clients) in
        # its finally block; doing that before _deliver_result runs means the
        # live send races a torn-down async client (#58720). Passing a holder
        # list makes run_job hand the agent back instead, and we tear it down
        # below once delivery is done. Defense-in-depth alongside the
        # interpreter-shutdown guard in _deliver_result.
        _deferred_agents: list = []
        # Only profile jobs carry a pre-resolved context: a job without one has
        # nothing to resolve, so there is no second lookup to eliminate and
        # every existing caller/fake of run_job keeps its exact signature.
        _run_kwargs = {"defer_agent_teardown": _deferred_agents}
        if _ctx.profile is not None:
            _run_kwargs["runtime_context"] = _ctx
        try:
            # Serialize the run_job execution zone across ALL firing paths: a
            # profile/workdir job mutates _hermes_home/os.environ/TERMINAL_CWD
            # while a plain job reads them, and tick's sequential partition
            # doesn't cover an external fire_due reaching run_job through here.
            with _process_global_guard():
                success, output, final_response, error = run_job(job, **_run_kwargs)
        except BaseException:
            # run_job's finally still hands back the agent when it raises; tear
            # it down here so a failed run never leaks its async resources
            # (#10200), then re-raise into the outer handler. BaseException
            # (not just Exception) so a KeyboardInterrupt/SystemExit mid-run
            # still triggers teardown before propagating.
            for _deferred_agent in _deferred_agents:
                _teardown_cron_agent(_deferred_agent, job["id"])
            raise
        finally:
            reset_secret_scope(_scope_token)

        # Everything from here through delivery runs with the agent still live
        # (deferred teardown). Wrap it ALL in a try/finally so that if any step
        # between run_job returning and delivery — save_job_output, the [SILENT]
        # / empty-response computation, or _deliver_result itself — raises, the
        # deferred agent is still torn down. Otherwise the outer `except` would
        # swallow the error and leak the agent's subprocesses/clients (#10200).
        delivery_error = None
        try:
            output_file = save_job_output(job["id"], output)
            if verbose:
                logger.info("Output saved to: %s", output_file)

            # Deliver the final response to the origin/target chat.
            # If the agent responded with [SILENT], skip delivery (but
            # output is already saved above).  Failed jobs always deliver.
            deliver_content = final_response if success else f"⚠️ Cron job '{job.get('name', job['id'])}' failed:\n{error}"
            # Treat whitespace-only final responses the same as empty
            # responses: do not deliver a blank message, and let the
            # empty-response guard below mark the run as a soft failure.
            should_deliver = bool(deliver_content.strip())
            if should_deliver and success and SILENT_MARKER in deliver_content.strip().upper():
                logger.info("Job '%s': agent returned %s — skipping delivery", job["id"], SILENT_MARKER)
                should_deliver = False

            if should_deliver:
                try:
                    delivery_error = _deliver_result(job, deliver_content, adapters=adapters, loop=loop)
                except Exception as de:
                    delivery_error = str(de)
                    logger.error("Delivery failed for job %s: %s", job["id"], de)
        finally:
            # Tear down the deferred agent(s) now that save + delivery have run
            # (or raised). Must happen on every path so cron agents never leak
            # their subprocesses/clients (#10200).
            for _deferred_agent in _deferred_agents:
                _teardown_cron_agent(_deferred_agent, job["id"])

        # Treat empty final_response as a soft failure so last_status
        # is not "ok" — the agent ran but produced nothing useful.
        # (issue #8585)
        if success and not final_response.strip():
            success = False
            error = "Agent completed but produced empty response (model error, timeout, or misconfiguration)"

        mark_job_run(job["id"], success, error, delivery_error=delivery_error)
        if success:
            if on_success is not None:
                # Batch caller (tick): collect now, archive once per tick.
                on_success(job["id"])
            elif archive_recovery:
                # Scheduled standalone fire (an external provider's fire_due):
                # close this job's investigation, exactly as the built-in ticker
                # would. A manual run passes neither and skips this entirely.
                _archive_recovered_jobs([job["id"]])
        else:
            _maybe_trigger_investigation(
                job, error or "", output, adapters=adapters, loop=loop
            )
        return True

    except Exception as e:
        logger.error("Error processing job %s: %s", job['id'], e)
        mark_job_run(job["id"], False, str(e))
        _maybe_trigger_investigation(
            job, str(e), "", adapters=adapters, loop=loop
        )
        return False


def tick(verbose: bool = True, adapters=None, loop=None) -> int:
    """
    Check and run all due jobs.
    
    Uses a file lock so only one tick runs at a time, even if the gateway's
    in-process ticker and a standalone daemon or manual tick overlap.
    
    Args:
        verbose: Whether to print status messages
        adapters: Optional dict mapping Platform → live adapter (from gateway)
        loop: Optional asyncio event loop (from gateway) for live adapter sends
    
    Returns:
        Number of jobs executed (0 if another tick is already running)
    """
    lock_dir, lock_file = _get_lock_paths()
    lock_dir.mkdir(parents=True, exist_ok=True)

    # Cross-platform file locking: fcntl on Unix, msvcrt on Windows
    lock_fd = None
    try:
        lock_fd = open(lock_file, "w", encoding="utf-8")
        if fcntl:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif msvcrt:
            msvcrt.locking(lock_fd.fileno(), msvcrt.LK_NBLCK, 1)
    except (OSError, IOError):
        logger.debug("Tick skipped — another instance holds the lock")
        if lock_fd is not None:
            lock_fd.close()
        return 0

    try:
        due_jobs = get_due_jobs()

        if verbose and not due_jobs:
            logger.info("%s - No jobs due", _hermes_now().strftime('%H:%M:%S'))
            return 0

        if verbose:
            logger.info("%s - %s job(s) due", _hermes_now().strftime('%H:%M:%S'), len(due_jobs))

        # Advance next_run_at for all recurring jobs FIRST, under the file lock,
        # before any execution begins.  This preserves at-most-once semantics.
        for job in due_jobs:
            advance_next_run(job["id"])

        # Resolve max parallel workers: env var > config.yaml > unbounded.
        # Set HERMES_CRON_MAX_PARALLEL=1 to restore old serial behaviour.
        _max_workers: Optional[int] = None
        try:
            _env_par = os.getenv("HERMES_CRON_MAX_PARALLEL", "").strip()
            if _env_par:
                _max_workers = int(_env_par) or None
        except (ValueError, TypeError):
            logger.warning("Invalid HERMES_CRON_MAX_PARALLEL value; defaulting to unbounded")
        if _max_workers is None:
            try:
                _ucfg = load_config() or {}
                _cfg_par = (
                    _ucfg.get("cron", {}) if isinstance(_ucfg, dict) else {}
                ).get("max_parallel_jobs")
                if _cfg_par is not None:
                    _max_workers = int(_cfg_par) or None
            except Exception:
                pass

        if verbose:
            logger.info(
                "Running %d job(s) in parallel (max_workers=%s)",
                len(due_jobs),
                _max_workers if _max_workers else "unbounded",
            )

        # Collect the IDs of jobs that genuinely recovered this tick
        # (last_status == "ok", i.e. success). `_process_job`'s return value
        # means "processed without crashing the scheduler", NOT "job
        # succeeded" — driving the post-tick auto-archive from that boolean
        # archived investigations for *failed* jobs before their daemon thread
        # could write the report (report stayed null, dashboard showed
        # INVEST. 0). Drive auto-archive from this real-success signal instead.
        import threading as _tick_threading
        _succeeded_lock = _tick_threading.Lock()
        _succeeded_ids_set: set = set()

        def _record_success(job_id: str) -> None:
            with _succeeded_lock:
                _succeeded_ids_set.add(job_id)

        def _process_job(job: dict) -> bool:
            """Run one due job end-to-end. Thin wrapper around the shared
            module-level ``run_one_job`` so ``tick`` and external providers
            (Chronos ``fire_due``) use the identical execute→save→deliver→mark
            body. The ``on_success`` hook feeds the recovered-job set that
            drives post-tick auto-archive."""
            return run_one_job(
                job,
                adapters=adapters,
                loop=loop,
                verbose=verbose,
                on_success=_record_success,
            )

        # Partition due jobs: jobs with a per-job workdir and/or profile touch
        # process-global runtime state inside run_job. Workdir jobs temporarily
        # set os.environ["TERMINAL_CWD"]; profile jobs use a context-local
        # Hermes home override, scheduler _hermes_home hook, and temporary
        # profile .env load into os.environ with snapshot/restore. They MUST run
        # sequentially to avoid corrupting each other. Jobs without either field
        # stay parallel-safe.
        sequential_jobs = [
            j for j in due_jobs
            if (j.get("workdir") or "").strip() or (j.get("profile") or "").strip()
        ]
        parallel_jobs = [
            j for j in due_jobs
            if not ((j.get("workdir") or "").strip() or (j.get("profile") or "").strip())
        ]

        _results: list = []

        # Sequential pass for env/context-mutating jobs.
        for job in sequential_jobs:
            _ctx = contextvars.copy_context()
            _results.append(_ctx.run(_process_job, job))

        # Parallel pass for the rest — same behaviour as before.
        if parallel_jobs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=_max_workers) as _tick_pool:
                _futures = []
                for job in parallel_jobs:
                    _ctx = contextvars.copy_context()
                    _futures.append(_tick_pool.submit(_ctx.run, _process_job, job))
                for f in concurrent.futures.as_completed(_futures, timeout=600):
                    try:
                        _results.append(f.result())
                    except Exception as exc:
                        logger.error("Parallel cron job future failed: %s", exc)
                        _results.append(False)

        # Best-effort sweep of MCP stdio subprocesses that survived their
        # session teardown during this tick.  Runs AFTER every job has
        # finished so active sessions (including live user chats) are
        # never touched — only PIDs explicitly detected as orphans in
        # tools.mcp_tool._run_stdio's finally block are reaped.
        try:
            from tools.mcp_tool import _kill_orphaned_mcp_children
            _kill_orphaned_mcp_children()
        except Exception as _e:
            logger.debug("Post-tick MCP orphan cleanup failed: %s", _e)

        # Archive investigations for jobs that recovered (succeeded this tick).
        # Use the real success signal collected inside _process_job, NOT its
        # return value (which is True for any job processed without crashing
        # the scheduler, failures included).
        with _succeeded_lock:
            _succeeded_ids = list(_succeeded_ids_set)
        _archive_recovered_jobs(_succeeded_ids)

        return sum(_results)
    finally:
        if fcntl:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except (OSError, IOError):
                pass
        elif msvcrt:
            try:
                msvcrt.locking(lock_fd.fileno(), msvcrt.LK_UNLCK, 1)
            except (OSError, IOError):
                pass
        lock_fd.close()


if __name__ == "__main__":
    tick(verbose=True)
