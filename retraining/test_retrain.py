"""Unit tests for the Infographix cloud retraining entrypoint (retraining/retrain.py)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from sqlalchemy import create_engine, text

from retraining.check_trigger import evaluate_trigger
from retraining.retrain import (
    apply_drift_aware_train_sampling,
    check_quality_gate,
    compute_next_patch_version,
)
from retraining.supabase_ingest import (
    compute_next_snapshot_name,
    count_pending_valid_feedback,
    ingest_supabase_into_parquets,
    mark_runs_as_consumed,
    version_and_push_minidvc_snapshot,
)


class TestRetrainEntrypoint(unittest.TestCase):
    def test_compute_next_patch_version(self) -> None:
        self.assertEqual(compute_next_patch_version(["0.1.0", "2.2.0", "1.9.5"]), "2.2.1")
        self.assertEqual(compute_next_patch_version(["v2.2.1", "v2.2.9"]), "2.2.10")
        self.assertEqual(compute_next_patch_version([], default_initial="2.2.1"), "2.2.1")

    def test_drift_aware_train_sampling_never_touches_dev_or_test(self) -> None:
        df = pd.DataFrame(
            [
                {"poster_id": 1, "split": "train", "orientation": "landscape", "total_element_count": 40},
                {"poster_id": 2, "split": "train", "orientation": "portrait", "total_element_count": 18},
                {"poster_id": 3, "split": "dev", "orientation": "landscape", "total_element_count": 42},
                {"poster_id": 4, "split": "test", "orientation": "landscape", "total_element_count": 45},
            ]
        )
        out = apply_drift_aware_train_sampling(
            posters_df=df,
            focus_orientation="landscape",
            min_elements=35,
            oversample_factor=3,
        )
        # Train poster 1 boosted 3x -> 3 + 1 = 4 train rows; dev and test untouched (1 each)
        self.assertEqual(int((out["split"] == "train").sum()), 4)
        self.assertEqual(int((out["split"] == "dev").sum()), 1)
        self.assertEqual(int((out["split"] == "test").sum()), 1)

    def test_quality_gate_pass_and_reject(self) -> None:
        ok, reasons = check_quality_gate(
            {"iou_mean": 0.12, "unintended_overlap_rate": 0.05, "column_accuracy": 0.76},
            min_val_iou=0.08,
            max_val_overlap_rate=0.12,
            min_val_col_acc=0.60,
        )
        self.assertTrue(ok)
        self.assertEqual(reasons, [])

        ok_bad, reasons_bad = check_quality_gate(
            {"iou_mean": 0.04, "unintended_overlap_rate": 0.25, "column_accuracy": 0.45},
            min_val_iou=0.08,
            max_val_overlap_rate=0.12,
            min_val_col_acc=0.60,
        )
        self.assertFalse(ok_bad)
        self.assertEqual(len(reasons_bad), 3)

    def test_supabase_ingest_dedup_schema_and_minidvc_versioning(self) -> None:
        self.assertEqual(compute_next_snapshot_name("v3", ["v0", "v1", "v2", "v3"]), "v4")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fdir = tmp_dir / "v1"
            fdir.mkdir(parents=True)

            # Copy a tiny real slice (5 posters) from local enriched parquets
            src_fdir = Path("data/processed/features/v1")
            p_full = pd.read_parquet(src_fdir / "posters.parquet")
            e_full = pd.read_parquet(src_fdir / "elements.parquet")
            sample_pids = p_full[p_full["split"] == "train"]["poster_id"].head(5).tolist()
            p_sub = p_full[p_full["poster_id"].isin(sample_pids)].copy()
            e_sub = e_full[e_full["poster_id"].isin(sample_pids)].copy()
            p_sub.to_parquet(fdir / "posters.parquet", index=False)
            e_sub.to_parquet(fdir / "elements.parquet", index=False)

            # Create local SQLite generation_runs table mimicking Supabase
            db_url = f"sqlite:///{tmp_dir / 'supabase_mock.db'}"
            eng = create_engine(db_url)
            with eng.begin() as conn:
                conn.execute(
                    text(
                        """
                        CREATE TABLE generation_runs (
                            id TEXT PRIMARY KEY,
                            updated_at TEXT,
                            orientation TEXT,
                            request_features TEXT,
                            generated_layout TEXT,
                            edited_layout TEXT,
                            was_edited BOOLEAN,
                            exported_formats TEXT,
                            feedback_rating INTEGER
                        )
                        """
                    )
                )
                sample_layout = {
                    "width": 1000,
                    "height": 700,
                    "orientation": "landscape",
                    "columns": 3,
                    "elements": [
                        {"id": "bg", "semanticRole": "header_background", "x": 16, "y": 16, "width": 968, "height": 110},
                        {"id": "b_title", "semanticRole": "title", "x": 40, "y": 24, "width": 920, "height": 50, "text": "User Edited Poster Title"},
                        {"id": "b_auth", "semanticRole": "author_info", "x": 40, "y": 80, "width": 920, "height": 30, "text": "Jane Doe — AI Lab"},
                        {"id": "sec1_h", "semanticRole": "section", "x": 30, "y": 150, "width": 300, "height": 32, "text": "Introduction"},
                        {"id": "sec1_p", "semanticRole": "text", "x": 30, "y": 190, "width": 300, "height": 180, "text": "This poster layout was edited by a human user."},
                        {"id": "fig1", "semanticRole": "figure", "sourceBlockId": "fig1", "x": 350, "y": 150, "width": 300, "height": 200},
                        {"id": "fig1_cap", "semanticRole": "caption", "x": 350, "y": 356, "width": 300, "height": 34, "text": "Figure 1: Edited diagram"},
                    ],
                }
                req_feats = {
                    "blocks": [
                        {"block_id": "fig1", "visual_type": "figure", "aspect_ratio": 1.75},
                    ]
                }
                # Row 1: approved via edit (should be ingested)
                conn.execute(
                    text("INSERT INTO generation_runs VALUES (:id, :ts, :ori, :rf, :gl, :el, :ed, :ex, :rt)"),
                    {
                        "id": "11111111-1111-1111-1111-111111111111",
                        "ts": "2026-11-29T10:00:00Z",
                        "ori": "landscape",
                        "rf": json.dumps(req_feats),
                        "gl": json.dumps(sample_layout),
                        "el": json.dumps(sample_layout),
                        "ed": True,
                        "ex": json.dumps(["pdf"]),
                        "rt": 5,
                    },
                )
                # Row 2: unedited + low rating (should be skipped)
                conn.execute(
                    text("INSERT INTO generation_runs VALUES (:id, :ts, :ori, :rf, :gl, :el, :ed, :ex, :rt)"),
                    {
                        "id": "22222222-2222-2222-2222-222222222222",
                        "ts": "2026-11-29T10:05:00Z",
                        "ori": "landscape",
                        "rf": json.dumps(req_feats),
                        "gl": json.dumps(sample_layout),
                        "el": None,
                        "ed": False,
                        "ex": json.dumps([]),
                        "rt": 2,
                    },
                )
            eng.dispose()

            # Before ingestion: trigger sees 1 valid pending correction (row 1); row 2 skipped
            pre_trigger = evaluate_trigger(db_url, threshold=2, min_rating=4)
            self.assertFalse(pre_trigger["should_retrain"])
            self.assertEqual(pre_trigger["pending_valid_count"], 1)
            self.assertTrue(evaluate_trigger(db_url, threshold=1, min_rating=4)["should_retrain"])

            n_p, n_e, new_pids, consumed_pairs = ingest_supabase_into_parquets(fdir, database_url=db_url, min_rating=4)
            self.assertEqual(n_p, 1)
            self.assertEqual(n_e, 6)  # 7 Konva elements minus decorative header_background
            self.assertEqual(len(new_pids), 1)
            self.assertEqual(len(consumed_pairs), 1)

            # Failure-safe check: runs are NOT marked consumed until mark_runs_as_consumed() is called
            self.assertEqual(count_pending_valid_feedback(db_url, min_rating=4)["pending_valid_count"], 1)

            # Verify schema parity, train-only split, and leak-free figure intrinsic aspect ratio
            p_after = pd.read_parquet(fdir / "posters.parquet")
            e_after = pd.read_parquet(fdir / "elements.parquet")
            self.assertEqual(list(p_after.columns), list(p_sub.columns))
            self.assertEqual(list(e_after.columns), list(e_sub.columns))
            self.assertEqual(len(p_after), 6)
            hitl_el = e_after[e_after["poster_id"] == new_pids[0]]
            self.assertTrue((hitl_el["split"] == "train").all())
            fig_row = hitl_el[hitl_el["category_slug"] == "figure"].iloc[0]
            self.assertTrue(bool(fig_row["has_aspect_ratio"]))
            self.assertAlmostEqual(float(fig_row["intrinsic_aspect_ratio"]), 1.75, places=3)

            # Mark consumed -> pending drops to 0, re-running ingestion returns 0
            marked = mark_runs_as_consumed(db_url, consumed_pairs, dataset_snapshot="v4", clearml_task_id="task_123")
            self.assertEqual(marked, 1)
            self.assertEqual(count_pending_valid_feedback(db_url, min_rating=4)["pending_valid_count"], 0)
            # Idempotent second mark_runs_as_consumed inserts 0
            self.assertEqual(mark_runs_as_consumed(db_url, consumed_pairs, dataset_snapshot="v4"), 0)

            n_p2, n_e2, new_pids2, pairs2 = ingest_supabase_into_parquets(fdir, database_url=db_url, min_rating=4)
            self.assertEqual((n_p2, n_e2, new_pids2, pairs2), (0, 0, [], []))

            # Verify minidvc snapshot + push invocation
            with patch("retraining.supabase_ingest.subprocess.run") as mock_run:
                snap = version_and_push_minidvc_snapshot(fdir, base_snapshot="v3", project_root=tmp_dir)
                self.assertEqual(snap, "v4")
                self.assertEqual(mock_run.call_count, 2)
                self.assertEqual(mock_run.call_args_list[0][0][0][:3], ["minidvc", "snapshot", "v4"])
                self.assertEqual(mock_run.call_args_list[1][0][0], ["minidvc", "push", "v4"])


if __name__ == "__main__":
    unittest.main()
