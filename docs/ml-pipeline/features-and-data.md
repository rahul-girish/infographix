# Features & Data

Infographix is built on **SciPostLayout v2** (7,855 posters, 192,657 valid elements, 676,383 spatial relations) processed through a modular, leak-free multi-table feature pipeline (`src/features/`) and versioned with `minidvc` (`.mydvc/`).

---

## Canonical Schemas (`src/schemas/`)

- **`src/schemas/coco.py`**: Standard COCO layout schema (`COCOCategory`, `COCOImage`, `COCOAnnotation`, `COCODataset`) with 10 `DEFAULT_POSTER_CATEGORIES` (`title`, `author_info`, `abstract`, `section`, `text`, `figure`, `caption`, `table`, `list`, `unknown`) and bidirectional conversion helpers (`convert_extracted_document_to_coco`, `convert_canvas_to_coco`).
- **`src/schemas/layout_document.py`**: Stage 3 editable poster document schema (`PosterCanvas`, `ElementStyle`, `PosterElement`, `PosterDocument`) with JSON serialization and `to_coco()` export.

---

## Modular v2 Feature Pipeline (`src/features/`, `configs/pipeline.yaml`)

Orchestrated by `run_feature_pipeline_v2()` / `run_pipeline_from_config()` in `src/features/pipeline.py` (superseding the monolithic `feature_pipeline_v1.py`).

### Pipeline Stages

1. **Validation & Element Extraction (`src/features/validation.py`)**
   - Pools source COCO JSON splits (`data/interim/scipostlayout/poster/png`) and performs a deterministic orientation-stratified **70 / 15 / 15** `train` / `dev` / `test` split (`random_state=42`, `src/features/helpers.py`).
   - Clips boundary overshoots within `boundary_tolerance_px: 1.0`; logs invalid rows with explicit `rejection_reason` to `rejected_annotations.parquet`.
   - Computes normalized bounding boxes, margins, spatial ranks, and 4×4 grid cells. Fits category median ratios **strictly on `train`**.
2. **Spatial Relation Graph (`src/features/relations.py`)**
   - Builds sparse pairwise spatial graph (`relations.parquet`, 27 columns) with KNN (`k=3`), overlap/containment edges, directional neighbors (`nearest_below_col`, `nearest_right_row`), and `figure_caption_hypothesis` edges, plus per-poster alignment (`align_tol=0.015`) and overlap statistics.
3. **Poster-Level Table (`src/features/posters.py`)**
   - Builds `posters.parquet` (Groups A & D) without dropping any valid poster: canvas geometry, category inventories & `has_<cat>` flags, p25/p50/p75 quantiles, 32×32 rasterized `union_box_coverage` vs `sum_box_area_fraction`, 4×4 occupancy grids, 16-bin horizontal/vertical profiles, and column/row estimation via `scipy.signal.find_peaks`.
4. **Exporters & Metadata (`src/features/exporters.py`, `src/features/schema.py`)**
   - Writes `posters.parquet`, `elements.parquet`, `relations.parquet`, `rejected_annotations.parquet`, `feature_schema.json`, and `feature_report.json` to `data/processed/features/v2/`.
   - Optionally writes legacy split Parquets (`train/dev/test_features.parquet`) when `export_legacy: true`.

### Running the Feature Pipeline

```bash
PYTHONPATH=. .venv/bin/python scripts/run_feature_pipeline.py \
  --config configs/pipeline.yaml
```

---

## Leak-Free PDF Content Enrichment (`src/features/pdf_content.py`)

To train the neural layout model without target leakage (never inferring text length or image aspect ratios from ground-truth poster bounding boxes), `enrich_elements_with_pdf_content()` extracts genuine content properties offline using PyMuPDF (`pymupdf`) inside a kill-safe multiprocessing pool (4s per-PDF timeout).

It attaches 7 columns (`PDF_CONTENT_COLUMNS`) to `elements.parquet`:

- `word_count`, `char_count`, `has_text_length`
- `intrinsic_aspect_ratio`, `has_aspect_ratio`
- `in_cat_rank_norm`, `section_group_norm`

```bash
PYTHONPATH=. .venv/bin/python scripts/extract_pdf_content_features.py \
  --features-dir data/processed/features/v2
```

---

## Visual Style Features & Runtime Request Schema

- **Visual Features (`src/features/visual_features.py`)**: Group E pixel-level style extractor (ITU-R BT.709 luminance, HSV saturation, Hasler-Süsstrunk colorfulness, border-sampled background RGB/dark flag, gradient edge density, 8×8 local RMS contrast, 32-bin Shannon entropy). Kept strictly isolated from structural layout features.
- **Runtime Request Bridge (`src/features/request_schema.py`)**: Group F runtime schema (`ContentBlockDemand`, `PosterRequest`) mapping user content blocks (which have no bounding boxes yet) into the `posters.parquet` feature vocabulary via `to_summary_dict()`, plus `compute_request_candidate_compatibility()` and `simulate_request_from_heldout_poster()` for held-out retrieval evaluation.

---

## Dataset Versioning with `minidvc` (`.mydvc/`)

Infographix uses [`minidvc`](https://github.com/rahul-girish/minidvc) — a lightweight content-addressed data versioning tool (`.mydvc/objects/<h0:2>/<h2:4>/<sha256>.zst`) backed by Google Drive (configured in `.mydvc/project`).

| Manifest | Target Path | Size | Contents |
| :--- | :--- | :--- | :--- |
| `v0.manifest` | `data/interim/scipostlayout/poster/png/` | 144.4 MB | Raw interim SciPostLayout JSON/TXT splits (`train`, `dev`, `test`). |
| `v1.manifest` | `data/processed/features/v2/` | 108.6 MB | Processed v2 multi-table feature Parquets + metadata. |
| `v2.manifest` | `data/processed/features/v1/` | 108.6 MB | Processed feature snapshot v2. |
| `v3.manifest` | `data/processed/features/v1/` | 109.6 MB | Updated feature snapshot (default base for automated retraining). |

Automated retraining pulls `MINIDVC_SNAPSHOT` (default `v3`), merges approved Supabase HITL runs strictly into `split="train"`, snapshots `vN+1`, and pushes the new manifest back to Google Drive.
