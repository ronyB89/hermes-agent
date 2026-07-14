"""Unit tests for _classify_execution_verdict (cron/scheduler.py).

Regression suite for inv_5018626767d9 (2026-06-07): the correction agent's
report ended with a literal ``SUCCESS`` line but mentioned the word
"failed" in its body (« marque ce run en status: failed »), so the old
whole-report substring heuristic (``"FAILED" in final.upper()``) archived
a materially successful correction as execution_failed.  Symmetrically, a
max_iterations_reached run must NEVER be classified successful: its final
text is a forced summary (_handle_max_iterations), not a verified outcome.
"""

import pytest

from cron.scheduler import _classify_execution_verdict


# Trimmed reproduction of the inv_5018626767d9 execution report: trailing
# SUCCESS verdict, body legitimately containing the word "failed".
_INV_5018_REPORT = (
    "Correction exécutée.\n\n"
    "Ce qui a été vérifié / fait :\n"
    "1. Le script actuel ne contient plus de bloc `[LIVE_TEST]`, ni `exit 42`.\n"
    "2. `/api/cron/backfill` marque maintenant `2026-06-06_23-53-00.md` en "
    "`status: failed`\n"
    "3. `/api/cron/history/bb469f76e74a` marque aussi ce run en `status: failed`\n\n"
    "SUCCESS"
)


# ---------------------------------------------------------------------------
# The two regressions the classifier exists to prevent
# ---------------------------------------------------------------------------


def test_body_mentioning_failed_with_final_success_line_is_success():
    """inv_5018626767d9 case: 'failed' in body must not poison the verdict."""
    success, reason = _classify_execution_verdict(
        _INV_5018_REPORT, completed=True, exit_reason="text_response"
    )
    assert success is True
    assert "SUCCESS" in reason


def test_max_iterations_run_is_never_success_even_with_success_line():
    """A forced summary after budget exhaustion is indeterminate, not a win."""
    success, reason = _classify_execution_verdict(
        _INV_5018_REPORT,
        completed=False,
        exit_reason="max_iterations_reached(30/30)",
    )
    assert success is False
    assert "max_iterations_reached(30/30)" in reason
    assert "indéterminé" in reason


# ---------------------------------------------------------------------------
# Verdict-line contract
# ---------------------------------------------------------------------------


def test_failed_last_line_is_failure():
    success, reason = _classify_execution_verdict(
        "Tentative de fix.\n\nFAILED: pm2 restart a renvoyé errored",
        completed=True,
    )
    assert success is False
    assert "FAILED: pm2 restart" in reason


def test_markdown_emphasized_verdict_is_tolerated():
    success, _ = _classify_execution_verdict(
        "Tout est réparé.\n\n**SUCCESS**", completed=True
    )
    assert success is True


def test_trailing_blank_lines_are_ignored():
    success, _ = _classify_execution_verdict(
        "Réparé.\n\nSUCCESS\n\n   \n", completed=True
    )
    assert success is True


def test_report_without_verdict_line_is_failure():
    """No SUCCESS/FAILED contract line → never assume success."""
    success, reason = _classify_execution_verdict(
        "J'ai exécuté la correction et tout semble bon.", completed=True
    )
    assert success is False
    assert "sans ligne de verdict" in reason


def test_success_mentioned_mid_report_only_is_failure():
    """The old heuristic's other false positive: SUCCESS buried in the body."""
    success, _ = _classify_execution_verdict(
        "Le run précédent affichait SUCCESS dans ses logs.\n"
        "Mais je n'ai pas pu vérifier la correction.",
        completed=True,
    )
    assert success is False


@pytest.mark.parametrize("final", ["", "   \n  "])
def test_empty_final_response_is_failure(final):
    success, reason = _classify_execution_verdict(final, completed=True)
    assert success is False
    assert "vide" in reason
