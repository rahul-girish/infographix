"""Threshold & Drift Retraining Trigger Evaluator (for GitHub Actions / Cron).

Checks Supabase `generation_runs` against `retraining_consumed_runs` to count valid,
unconsumed human-approved poster corrections and outputs a machine-readable JSON decision.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retraining.supabase_ingest import count_pending_valid_feedback


def evaluate_trigger(
    database_url: str,
    threshold: int = 100,
    min_rating: int = 4,
    force_retrain: bool = False,
    trigger_reason: str = "scheduled_check",
) -> dict:
    if force_retrain:
        return {
            "should_retrain": True,
            "reason": trigger_reason or "forced",
            "pending_valid_count": None,
            "threshold": threshold,
        }
    if not database_url:
        return {
            "should_retrain": False,
            "reason": "database_url_not_configured",
            "pending_valid_count": 0,
            "threshold": threshold,
        }

    stats = count_pending_valid_feedback(database_url=database_url, min_rating=min_rating)
    pending = int(stats["pending_valid_count"])
    should = pending >= threshold
    return {
        "should_retrain": should,
        "reason": (
            f"feedback_threshold_reached ({pending} >= {threshold})"
            if should
            else f"insufficient_feedback ({pending} < {threshold})"
        ),
        "pending_valid_count": pending,
        "pending_invalid_skipped": int(stats["pending_invalid_skipped"]),
        "threshold": threshold,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Check whether Supabase feedback meets retraining threshold.")
    parser.add_argument("--database-url", type=str, default=os.environ.get("DATABASE_URL", "").strip())
    parser.add_argument(
        "--threshold",
        type=int,
        default=int(os.environ.get("RETRAIN_FEEDBACK_THRESHOLD", "100")),
    )
    parser.add_argument(
        "--min-rating",
        type=int,
        default=int(os.environ.get("SUPABASE_MIN_RATING", "4")),
    )
    parser.add_argument("--force", action="store_true", default=False)
    parser.add_argument("--reason", type=str, default="scheduled_check")
    parser.add_argument("--github-output", type=Path, default=None)
    args = parser.parse_args()

    decision = evaluate_trigger(
        database_url=args.database_url,
        threshold=args.threshold,
        min_rating=args.min_rating,
        force_retrain=args.force,
        trigger_reason=args.reason,
    )
    print(json.dumps(decision, indent=2))

    gh_out = args.github_output or (Path(os.environ["GITHUB_OUTPUT"]) if os.environ.get("GITHUB_OUTPUT") else None)
    if gh_out is not None:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.write(f"should_retrain={'true' if decision['should_retrain'] else 'false'}\n")
            fh.write(f"trigger_reason={decision['reason']}\n")
            fh.write(f"pending_valid_count={decision.get('pending_valid_count') or 0}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
