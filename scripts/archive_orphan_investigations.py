#!/usr/bin/env python3
"""Archive orphan cron investigations (job_id absent from jobs.json).

Cleans up investigations that can never progress — typically seeded demo
records (fake-*) or records whose job has been deleted: without a matching
job they can neither execute a correction nor auto-archive on recovery, so
they sit in the dashboard forever.

Safe by design:
  * dry-run by default — prints what WOULD be archived, touches nothing;
  * --apply first copies investigations.json to a timestamped .bak file,
    then archives (status='archived', archive_reason='manual_cleanup')
    via the cron.investigations module (atomic write);
  * never deletes records.

Usage:
    python scripts/archive_orphan_investigations.py            # dry-run
    python scripts/archive_orphan_investigations.py --apply    # do it
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from cron.investigations import (  # noqa: E402
    INVESTIGATIONS_FILE,
    load_investigations,
    save_investigations,
)
from cron.jobs import load_jobs  # noqa: E402
from hermes_time import now as hermes_now  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply", action="store_true",
        help="Actually archive (default: dry-run, print only)",
    )
    args = parser.parse_args()

    job_ids = {j.get("id") for j in load_jobs()}
    investigations = load_investigations()

    orphans = [
        inv for inv in investigations
        if inv.get("status") != "archived" and inv.get("job_id") not in job_ids
    ]

    if not orphans:
        print("Aucune investigation orpheline non archivée. Rien à faire.")
        return 0

    print(f"{len(orphans)} investigation(s) orpheline(s) non archivée(s) :")
    for inv in orphans:
        print(
            f"  - {inv.get('id')} | job_id={inv.get('job_id')!r} "
            f"({inv.get('job_name')!r}) | status={inv.get('status')} "
            f"| created_at={inv.get('created_at')}"
        )

    if not args.apply:
        print("\nDry-run : rien n'a été modifié. Relancer avec --apply pour archiver.")
        return 0

    backup = INVESTIGATIONS_FILE.with_name(
        f"{INVESTIGATIONS_FILE.name}.bak.{int(time.time())}"
    )
    shutil.copy2(INVESTIGATIONS_FILE, backup)
    print(f"\nBackup créé : {backup}")

    now = hermes_now().isoformat()
    orphan_ids = {inv["id"] for inv in orphans}
    for inv in investigations:
        if inv["id"] in orphan_ids:
            inv["status"] = "archived"
            inv["archived_at"] = now
            inv["archive_reason"] = "manual_cleanup"
    save_investigations(investigations)

    print(f"{len(orphan_ids)} investigation(s) archivée(s) (reason=manual_cleanup).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
