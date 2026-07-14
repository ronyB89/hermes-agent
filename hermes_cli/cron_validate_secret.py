"""Shared secret for server-to-server cron investigation validation.

The H² dashboard (a separate Express process) must call
``POST /api/cron/investigations/{id}/validate`` on the Hermes dashboard
server to trigger the approved-correction execution.  The Hermes dashboard
API is otherwise protected by an ephemeral per-start session token that
external processes cannot know, so these calls authenticate with a
persistent shared secret stored in a 0600 file both processes can read:

    ~/.hermes/cron/.validate_secret

The secret is generated on first use by the Hermes dashboard server.  The
H² Express route reads the same file and sends its content in the
``X-Hermes-Cron-Secret`` header.  Requests carrying a valid secret are
accepted ONLY for paths under ``/api/cron/investigations`` and ONLY from
loopback clients — everything else still requires the session token (or
the OAuth gate when it is active).
"""

from __future__ import annotations

import hmac
import logging
import os
import secrets
from pathlib import Path

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

#: Header carrying the shared secret on server-to-server validation calls.
CRON_SECRET_HEADER = "X-Hermes-Cron-Secret"

#: Path prefix the shared secret is allowed to authenticate.
CRON_SECRET_PATH_PREFIX = "/api/cron/investigations"


def _secret_file() -> Path:
    return get_hermes_home().resolve() / "cron" / ".validate_secret"


def ensure_cron_validate_secret() -> Path:
    """Create the shared secret file if missing and return its path."""
    path = _secret_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or not path.read_text(encoding="utf-8").strip():
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(secrets.token_urlsafe(32))
            logger.info("Cron validate secret created at %s", path)
        try:
            os.chmod(path, 0o600)
        except (OSError, NotImplementedError):
            pass
    except OSError as exc:
        logger.warning("Could not ensure cron validate secret %s: %s", path, exc)
    return path


def _read_secret() -> str:
    try:
        return _secret_file().read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _is_loopback_client(request) -> bool:
    host = request.client.host if request.client else ""
    return host in ("127.0.0.1", "::1", "localhost")


def request_has_valid_cron_secret(request) -> bool:
    """True when the request may bypass session auth via the shared secret.

    Strictly scoped: loopback client + investigation path prefix + matching
    non-empty secret.  Constant-time comparison; an empty/unreadable secret
    file never matches.
    """
    try:
        if not request.url.path.startswith(CRON_SECRET_PATH_PREFIX):
            return False
        if not _is_loopback_client(request):
            return False
        provided = request.headers.get(CRON_SECRET_HEADER, "")
        expected = _read_secret()
        if not provided or not expected:
            return False
        return hmac.compare_digest(provided.encode(), expected.encode())
    except Exception:
        return False
