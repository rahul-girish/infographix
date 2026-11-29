"""Supabase Human-in-the-Loop (HITL) Poster Ingestion & Minidvc Versioning.

Queries user-approved poster runs (`was_edited=TRUE` or `feedback_rating >= min_rating`)
from Supabase `generation_runs`, transforms their Konva canvas layouts into the exact
canonical `posters.parquet` and `elements.parquet` schemas using `src/features/`,
merges them strictly into `split="train"` (never leaking into `dev`/`test`), and
optionally snapshots & pushes the updated dataset via `minidvc`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

from src.features.config import EPS, SCIPOST_CATEGORIES
from src.features.helpers import category_slug
from src.features.pdf_content import compute_document_structure_features
from src.features.posters import build_posters_table
from src.features.relations import build_relations_and_spatial_summaries

logger = logging.getLogger("retrain.supabase_ingest")

SLUG_TO_CAT_ID: dict[str, int] = {category_slug(name): cid for cid, name in SCIPOST_CATEGORIES.items()}
SLUG_TO_CAT_NAME: dict[str, str] = {category_slug(name): name for name in SCIPOST_CATEGORIES.values()}
DECORATIVE_ROLES = {"header_background", "figure_label", "table_label", "background"}


def _parse_json_field(val: Any, default: Any) -> Any:
    if val is None:
        return default
    if isinstance(val, (dict, list)):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return default
    return default


def deterministic_poster_id_from_run_id(run_id: str) -> int:
    """Map a Supabase run UUID into a collision-free int64 poster_id in [5_000_000_000, 8_999_999_999]."""
    digest = hashlib.sha256(str(run_id).encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], "big") % 4_000_000_000
    return 5_000_000_000 + offset


def compute_next_snapshot_name(base_snapshot: str, existing_snapshots: list[str] | None = None) -> str:
    """Compute the next sequential minidvc snapshot name (e.g. 'v3' -> 'v4')."""
    candidates = list(existing_snapshots or [])
    if base_snapshot:
        candidates.append(base_snapshot)
    max_num = -1
    for name in candidates:
        m = re.fullmatch(r"v(\d+)", str(name).strip())
        if m:
            max_num = max(max_num, int(m.group(1)))
    if max_num >= 0:
        return f"v{max_num + 1}"
    ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
    return f"{base_snapshot or 'hitl'}-{ts}"


def ensure_consumed_runs_table(database_url: str) -> None:
    """Create the idempotent retraining_consumed_runs tracking table if absent."""
    engine = create_engine(database_url, pool_pre_ping=True)
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    """
                    CREATE TABLE IF NOT EXISTS retraining_consumed_runs (
                        run_id TEXT PRIMARY KEY,
                        poster_id BIGINT NOT NULL,
                        dataset_snapshot TEXT NOT NULL,
                        clearml_task_id TEXT,
                        consumed_at TEXT NOT NULL
                    )
                    """
                )
            )
    finally:
        engine.dispose()


def mark_runs_as_consumed(
    database_url: str,
    consumed_pairs: list[tuple[str, int]],
    dataset_snapshot: str,
    clearml_task_id: str | None = None,
) -> int:
    """Persist consumed Supabase run_ids AFTER dataset versioning/retraining succeeds.

    If a retraining execution fails before this call, feedback remains unconsumed and
    will be retried on the next execution without data loss.
    """
    if not consumed_pairs:
        return 0
    ensure_consumed_runs_table(database_url)
    now_iso = datetime.now(timezone.utc).isoformat()
    engine = create_engine(database_url, pool_pre_ping=True)
    inserted = 0
    try:
        with engine.begin() as conn:
            for run_id, poster_id in consumed_pairs:
                exists = conn.execute(
                    text("SELECT 1 FROM retraining_consumed_runs WHERE run_id = :rid"),
                    {"rid": str(run_id)},
                ).first()
                if exists is not None:
                    continue
                conn.execute(
                    text(
                        """
                        INSERT INTO retraining_consumed_runs
                            (run_id, poster_id, dataset_snapshot, clearml_task_id, consumed_at)
                        VALUES (:rid, :pid, :snap, :tid, :ts)
                        """
                    ),
                    {
                        "rid": str(run_id),
                        "pid": int(poster_id),
                        "snap": str(dataset_snapshot),
                        "tid": str(clearml_task_id) if clearml_task_id else None,
                        "ts": now_iso,
                    },
                )
                inserted += 1
    finally:
        engine.dispose()
    logger.info("Marked %d Supabase runs as consumed (snapshot=%s).", inserted, dataset_snapshot)
    return inserted


def fetch_approved_supabase_runs(
    database_url: str,
    min_rating: int = 4,
    include_edited: bool = True,
    include_exported: bool = False,
    unconsumed_only: bool = True,
    limit: int = 500,
) -> list[dict[str, Any]]:
    """Query Supabase/PostgreSQL (or SQLite) `generation_runs` for user-approved posters."""
    if unconsumed_only:
        ensure_consumed_runs_table(database_url)

    engine = create_engine(database_url, pool_pre_ping=True)
    conditions: list[str] = []
    params: dict[str, Any] = {"limit": int(limit)}

    if include_edited:
        conditions.append("(g.was_edited = TRUE AND g.edited_layout IS NOT NULL)")
    if min_rating > 0:
        conditions.append("(g.feedback_rating IS NOT NULL AND g.feedback_rating >= :min_rating)")
        params["min_rating"] = int(min_rating)
    if not conditions:
        conditions.append("1 = 1")

    approval_clause = " OR ".join(conditions)
    consumed_join = (
        "LEFT JOIN retraining_consumed_runs c ON CAST(g.id AS TEXT) = c.run_id"
        if unconsumed_only
        else ""
    )
    unconsumed_clause = "AND c.run_id IS NULL" if unconsumed_only else ""

    query = text(
        f"""
        SELECT g.id, g.orientation, g.request_features, g.generated_layout, g.edited_layout,
               g.was_edited, g.exported_formats, g.feedback_rating
        FROM generation_runs g
        {consumed_join}
        WHERE ({approval_clause}) {unconsumed_clause}
        ORDER BY g.updated_at DESC
        LIMIT :limit
        """
    )

    rows: list[dict[str, Any]] = []
    try:
        with engine.connect() as conn:
            result = conn.execute(query, params)
            for r in result.mappings():
                exported = _parse_json_field(r.get("exported_formats"), [])
                rows.append(
                    {
                        "id": str(r["id"]),
                        "orientation": str(r.get("orientation") or "landscape"),
                        "request_features": _parse_json_field(r.get("request_features"), {}),
                        "generated_layout": _parse_json_field(r.get("generated_layout"), {}),
                        "edited_layout": _parse_json_field(r.get("edited_layout"), None),
                        "was_edited": bool(r.get("was_edited", False)),
                        "exported_formats": exported,
                        "feedback_rating": r.get("feedback_rating"),
                    }
                )
    finally:
        engine.dispose()

    logger.info(
        "Fetched %d approved runs from Supabase generation_runs (unconsumed_only=%s).",
        len(rows),
        unconsumed_only,
    )
    return rows


def count_pending_valid_feedback(
    database_url: str,
    min_rating: int = 4,
    include_edited: bool = True,
    limit: int = 500,
) -> dict[str, Any]:
    """Count valid, unconsumed human-approved runs ready for retraining ingestion."""
    runs = fetch_approved_supabase_runs(
        database_url=database_url,
        min_rating=min_rating,
        include_edited=include_edited,
        unconsumed_only=True,
        limit=limit,
    )
    valid_count = 0
    invalid_count = 0
    for run in runs:
        pid = deterministic_poster_id_from_run_id(run["id"])
        e_rows, img_row = _extract_run_elements_and_image(run, poster_id=pid, start_element_id=1)
        if e_rows and img_row is not None:
            valid_count += 1
        else:
            invalid_count += 1
    return {
        "pending_valid_count": valid_count,
        "pending_invalid_skipped": invalid_count,
        "total_candidates_checked": len(runs),
    }


def _extract_run_elements_and_image(
    run: dict[str, Any],
    poster_id: int,
    start_element_id: int,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Convert a single Supabase GenerationRun Konva layout into canonical element & image rows."""
    layout = run.get("edited_layout") or run.get("generated_layout") or {}
    elements = layout.get("elements") or []
    if not isinstance(elements, list) or len(elements) == 0:
        return [], None

    canvas_w = float(layout.get("width") or (1000.0 if run.get("orientation") == "landscape" else 700.0))
    canvas_h = float(layout.get("height") or (700.0 if run.get("orientation") == "landscape" else 1000.0))
    if canvas_w <= 0 or canvas_h <= 0:
        return [], None

    # Build lookup from request_features.blocks for leak-free intrinsic figure aspect ratios & text counts
    req_blocks = (run.get("request_features") or {}).get("blocks") or []
    block_lookup: dict[str, dict[str, Any]] = {}
    for blk in req_blocks:
        if isinstance(blk, dict) and blk.get("block_id"):
            block_lookup[str(blk["block_id"])] = blk

    elem_rows: list[dict[str, Any]] = []
    cur_eid = int(start_element_id)

    for el in elements:
        if not isinstance(el, dict):
            continue
        if el.get("visible") is False:
            continue
        role = str(el.get("semanticRole") or "").strip().lower()
        if not role or role in DECORATIVE_ROLES or role not in SLUG_TO_CAT_ID:
            continue

        raw_x = float(el.get("x", 0.0))
        raw_y = float(el.get("y", 0.0))
        raw_w = float(el.get("width", 0.0))
        raw_h = float(el.get("height", 0.0))
        if raw_w <= 1.0 or raw_h <= 1.0:
            continue

        x0 = float(np.clip(raw_x / canvas_w, 0.0, 1.0 - 1e-4))
        y0 = float(np.clip(raw_y / canvas_h, 0.0, 1.0 - 1e-4))
        x1 = float(np.clip((raw_x + raw_w) / canvas_w, x0 + 1e-4, 1.0))
        y1 = float(np.clip((raw_y + raw_h) / canvas_h, y0 + 1e-4, 1.0))
        w_norm = x1 - x0
        h_norm = y1 - y0
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        area_norm = w_norm * h_norm
        bbox_ar = w_norm / max(h_norm, EPS)

        # Leak-free content metadata
        el_id_str = str(el.get("id") or "")
        src_blk_id = str(el.get("sourceBlockId") or "")
        req_blk = block_lookup.get(el_id_str) or block_lookup.get(src_blk_id) or {}

        word_count = 0.0
        char_count = 0.0
        has_text = False
        intr_aspect = 1.0
        has_aspect = False

        if role in ("figure", "logo"):
            raw_ar = req_blk.get("aspect_ratio")
            if raw_ar is not None and float(raw_ar) > 0:
                intr_aspect = float(np.clip(float(raw_ar), 0.25, 4.0))
                has_aspect = True
        else:
            txt = str(el.get("text") or "").strip()
            if txt:
                words = txt.split()
                word_count = float(len(words))
                char_count = float(len(txt))
                has_text = True
            elif req_blk.get("word_count") is not None and float(req_blk.get("word_count", 0)) > 0:
                word_count = float(req_blk["word_count"])
                char_count = float(req_blk.get("char_count") or word_count * 6.0)
                has_text = True

        horiz_zone = "left" if cx < (1.0 / 3.0) else ("center" if cx < (2.0 / 3.0) else "right")
        vert_zone = "top" if cy < (1.0 / 3.0) else ("middle" if cy < (2.0 / 3.0) else "bottom")
        grid_cell = int(min(3, int(cy * 4.0)) * 4 + min(3, int(cx * 4.0)))

        elem_rows.append(
            {
                "poster_id": int(poster_id),
                "element_id": cur_eid,
                "split": "train",
                "source_split": "supabase_hitl",
                "category_id": int(SLUG_TO_CAT_ID[role]),
                "category_name": SLUG_TO_CAT_NAME[role],
                "category_slug": role,
                "is_unknown": False,
                "canvas_width_px": canvas_w,
                "canvas_height_px": canvas_h,
                "raw_x": raw_x,
                "raw_y": raw_y,
                "raw_w": raw_w,
                "raw_h": raw_h,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "w_norm": w_norm,
                "h_norm": h_norm,
                "cx": cx,
                "cy": cy,
                "area_norm": area_norm,
                "bbox_aspect_ratio": bbox_ar,
                "log_w_norm": float(np.log(w_norm + EPS)),
                "log_h_norm": float(np.log(h_norm + EPS)),
                "log_area_norm": float(np.log(area_norm + EPS)),
                "log_bbox_aspect_ratio": float(np.log(bbox_ar + EPS)),
                "left_margin": x0,
                "right_margin": 1.0 - x1,
                "top_margin": y0,
                "bottom_margin": 1.0 - y1,
                "min_horizontal_margin": min(x0, 1.0 - x1),
                "min_vertical_margin": min(y0, 1.0 - y1),
                "center_dist_to_edge": min(cx, 1.0 - cx, cy, 1.0 - cy),
                "horiz_zone": horiz_zone,
                "vert_zone": vert_zone,
                "grid_4x4_cell": grid_cell,
                "word_count": np.float32(word_count),
                "char_count": np.float32(char_count),
                "has_text_length": bool(has_text),
                "intrinsic_aspect_ratio": np.float32(intr_aspect),
                "has_aspect_ratio": bool(has_aspect),
            }
        )
        cur_eid += 1

    if len(elem_rows) < 2:
        return [], None

    # Compute poster-relative area ranks matching src/features/validation.py
    areas = np.array([r["area_norm"] for r in elem_rows], dtype=float)
    med_area = float(np.median(areas)) + EPS
    order_desc = np.argsort(-areas)
    top3_set = set(order_desc[:3].tolist())
    ranks_pct = pd.Series(areas).rank(pct=True).to_numpy()
    for i, r in enumerate(elem_rows):
        r["ratio_to_poster_median_area"] = float(r["area_norm"] / med_area)
        r["poster_area_rank_pct"] = float(ranks_pct[i])
        r["category_area_rank_pct"] = float(ranks_pct[i])
        r["is_top3_largest"] = bool(i in top3_set)

    image_row = {
        "id": int(poster_id),
        "poster_id": int(poster_id),
        "split": "train",
        "source_split": "supabase_hitl",
        "width": canvas_w,
        "height": canvas_h,
        "canvas_width_px": canvas_w,
        "canvas_height_px": canvas_h,
    }
    return elem_rows, image_row


def ingest_supabase_into_parquets(
    features_dir: Path,
    database_url: str,
    min_rating: int = 4,
    include_edited: bool = True,
    include_exported: bool = False,
    limit: int = 500,
) -> tuple[int, int, list[int], list[tuple[str, int]]]:
    """Fetch approved, unconsumed Supabase posters, compute full canonical features, and merge into train split.

    Does NOT mark runs as consumed yet; caller should invoke `mark_runs_as_consumed(...)`
    only after dataset versioning / retraining succeeds.

    Returns:
        (num_new_posters, num_new_elements, list_of_new_poster_ids, list_of_(run_id, poster_id)_pairs)
    """
    posters_path = features_dir / "posters.parquet"
    elements_path = features_dir / "elements.parquet"
    base_posters = pd.read_parquet(posters_path)
    base_elements = pd.read_parquet(elements_path)

    existing_pids = set(int(x) for x in base_posters["poster_id"].tolist())
    next_eid = int(base_elements["element_id"].max()) + 1 if len(base_elements) > 0 else 1

    runs = fetch_approved_supabase_runs(
        database_url=database_url,
        min_rating=min_rating,
        include_edited=include_edited,
        include_exported=include_exported,
        unconsumed_only=True,
        limit=limit,
    )
    if not runs:
        return 0, 0, [], []

    new_elem_rows: list[dict[str, Any]] = []
    new_img_rows: list[dict[str, Any]] = []
    new_pids: list[int] = []
    consumed_pairs: list[tuple[str, int]] = []

    for run in runs:
        pid = deterministic_poster_id_from_run_id(run["id"])
        if pid in existing_pids or pid in new_pids:
            continue
        e_rows, img_row = _extract_run_elements_and_image(run, poster_id=pid, start_element_id=next_eid)
        if not e_rows or img_row is None:
            continue
        new_elem_rows.extend(e_rows)
        new_img_rows.append(img_row)
        new_pids.append(pid)
        consumed_pairs.append((str(run["id"]), int(pid)))
        next_eid += len(e_rows)

    if not new_elem_rows or not new_img_rows:
        logger.info("No new un-ingested approved Supabase posters found.")
        return 0, 0, [], []

    new_elements_df = pd.DataFrame(new_elem_rows)
    new_images_df = pd.DataFrame(new_img_rows)

    # Fill train-category median ratios using base train split medians (strictly no dev/test leakage)
    train_base_el = base_elements[base_elements["split"] == "train"]
    cat_med_w = train_base_el.groupby("category_slug")["w_norm"].median().to_dict()
    cat_med_h = train_base_el.groupby("category_slug")["h_norm"].median().to_dict()
    cat_med_a = train_base_el.groupby("category_slug")["area_norm"].median().to_dict()
    new_elements_df["ratio_w_to_train_cat_median"] = new_elements_df.apply(
        lambda r: float(r["w_norm"] / (cat_med_w.get(r["category_slug"], 0.25) + EPS)), axis=1
    )
    new_elements_df["ratio_h_to_train_cat_median"] = new_elements_df.apply(
        lambda r: float(r["h_norm"] / (cat_med_h.get(r["category_slug"], 0.10) + EPS)), axis=1
    )
    new_elements_df["ratio_area_to_train_cat_median"] = new_elements_df.apply(
        lambda r: float(r["area_norm"] / (cat_med_a.get(r["category_slug"], 0.03) + EPS)), axis=1
    )

    # Build exact relational summaries, canonical poster features, and document-order identity
    _, rel_stats = build_relations_and_spatial_summaries(new_elements_df)
    new_posters_df = build_posters_table(
        images_by_split={"train": new_images_df},
        elements_df=new_elements_df,
        poster_rel_stats=rel_stats,
    )
    new_elements_df = compute_document_structure_features(new_elements_df, new_posters_df)

    # Align columns & dtypes strictly to existing parquets
    for col in base_posters.columns:
        if col not in new_posters_df.columns:
            new_posters_df[col] = 0.0
    new_posters_df = new_posters_df[base_posters.columns]

    for col in base_elements.columns:
        if col not in new_elements_df.columns:
            new_elements_df[col] = 0.0
    new_elements_df = new_elements_df[base_elements.columns]

    merged_posters = pd.concat([base_posters, new_posters_df], ignore_index=True)
    merged_elements = pd.concat([base_elements, new_elements_df], ignore_index=True)

    merged_posters.to_parquet(posters_path, index=False)
    merged_elements.to_parquet(elements_path, index=False)

    # Update feature_report.json if present
    report_path = features_dir / "feature_report.json"
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["supabase_hitl_ingestion"] = {
                "last_ingested_at": datetime.now(timezone.utc).isoformat(),
                "newly_ingested_posters": len(new_pids),
                "newly_ingested_elements": len(new_elements_df),
                "total_supabase_posters": int((merged_posters["source_split"] == "supabase_hitl").sum()),
            }
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        except Exception as exc:
            logger.warning("Could not update feature_report.json: %s", exc)

    logger.info(
        "Ingested %d approved Supabase posters (%d elements) into %s (train split only).",
        len(new_pids),
        len(new_elements_df),
        features_dir,
    )
    return len(new_pids), len(new_elements_df), new_pids, consumed_pairs


def version_and_push_minidvc_snapshot(
    features_dir: Path,
    base_snapshot: str,
    project_root: Path,
    requested_snapshot: str = "auto",
) -> str:
    """Create a new immutable minidvc snapshot for the updated Parquets and push to Google Drive."""
    manifests_dir = project_root / ".mydvc" / "manifests"
    existing = [p.stem for p in manifests_dir.glob("*.manifest")] if manifests_dir.exists() else []
    new_snap = (
        compute_next_snapshot_name(base_snapshot, existing_snapshots=existing)
        if requested_snapshot.lower() == "auto"
        else requested_snapshot.strip()
    )

    rel_target = str(features_dir.relative_to(project_root)) if features_dir.is_absolute() else str(features_dir)
    logger.info("Creating minidvc snapshot '%s' for %s...", new_snap, rel_target)
    subprocess.run(["minidvc", "snapshot", new_snap, rel_target], cwd=str(project_root), check=True)
    logger.info("Pushing minidvc snapshot '%s' to remote...", new_snap)
    subprocess.run(["minidvc", "push", new_snap], cwd=str(project_root), check=True)
    return new_snap
