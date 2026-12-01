# Adaptation & Rendering

Alongside the neural generator, Infographix provides a deterministic **Stage 3 Layout Adaptation** engine (`src/adaptation/`) backed by linear programming, plus standalone **HTML, SVG, and PDF** renderers (`src/rendering/`).

---

## Stage 3 Layout Adaptation (`src/adaptation/`)

When `engine="adaptation"` is selected, `LayoutAdapter` (`src/adaptation/layout_adapter.py`) adapts top-k retrieved SciPostLayout templates to fit the user's exact content demands without text clipping or element collisions.

### Pipeline Architecture

```mermaid
flowchart LR
    TPL["Retrieved Template<br/>(elements.parquet)"] --> HIER["1. Template Decomposition<br/>template_regions.py"]
    REQ["User Content Blocks"] --> GEO["2. Geometric Demand<br/>content_geometry.py"]
    HIER --> ASSIGN["3. Slot Assignment<br/>slot_assignment.py"]
    GEO --> ASSIGN
    ASSIGN --> LP["4. HiGHS LP Optimization<br/>layout_constraints.py"]
    LP --> EVAL["5. Candidate Scoring<br/>adaptation_evaluation.py"]
    EVAL --> DOC["PosterDocument"]
```

1. **Hierarchical Template Extraction (`template_regions.py`)**: `extract_hierarchical_template()` converts flat COCO bounding boxes into a structured `HierarchicalTemplate` (Header + `TemplateColumn`s → `TemplateSection`s → `TemplateSlot`s) with figure-caption pairing.
2. **Content Geometry Estimation (`content_geometry.py`)**: `compute_content_demands()` uses `TYPOGRAPHY_PRESETS` to compute width-dependent wrapped text heights, minimum readable font sizes, locked figure aspect ratios, and table grid dimensions (`GeometricDemand`).
3. **Capacity-Aware Slot Assignment (`slot_assignment.py`)**: `assign_content_to_template()` maps header and body demands onto template slots while keeping headings coupled with paragraphs and figures coupled with captions, dynamically splitting or merging regions when user content count differs from the template.
4. **Linear Programming Optimization (`layout_constraints.py`)**: `solve_layout_optimization()` formulates a 1D per-column vertical packing LP solved via **SciPy HiGHS (`scipy.optimize.linprog`)** enforcing:
   - Strict in-canvas bounds
   - Zero vertical overlap between elements
   - Minimum readable text heights
   - Locked intrinsic figure aspect ratios
   - Tight figure-caption vertical coupling
5. **Multi-Candidate Selection (`adaptation_evaluation.py`)**: `evaluate_adapted_layout()` scores every adapted candidate across 9 metrics (placement success, overflow, pairwise overlap area, min-size violations, aspect distortion, relationship preservation, whitespace utilization, template deviation, content preservation) and returns the best `PosterDocument`.

### Benchmarking Stage 3

```bash
PYTHONPATH=. .venv/bin/python scripts/run_stage3_benchmark.py
```

Outputs benchmark metrics to `reports/adaptation/stage3_benchmark_metrics.{csv,json}` and visual comparisons to `reports/figures/stage3/`.

---

## Standalone Renderers (`src/rendering/`)

Every `PosterDocument` (`src/schemas/layout_document.py`) can be exported directly from Python to three formats:

| Module | Function | Output |
| :--- | :--- | :--- |
| `src/rendering/html_renderer.py` | `render_to_html(doc, output_path, interactive_viewer=True)` | Standalone pixel-accurate HTML/CSS poster with SVG figure fallbacks and zebra-striped tables. |
| `src/rendering/svg_renderer.py` | `render_to_svg(doc, output_path)` | Pure vector SVG with `<tspan>` text wrapping and semantic layer groups. |
| `src/rendering/pdf_export.py` | `export_to_pdf(doc, output_path, dpi=150)` | Vector PDF via Matplotlib `Agg` backend (`MPLCONFIGDIR` defaults to `/tmp/matplotlib`). |

!!! note "Web Editor PDF Export"
    In the web application, `POST /api/v1/export/pdf` (`backend/app/services/pdf_export_service.py`) converts the user's edited Konva canvas PNG snapshot to a 150 DPI PDF via Pillow so every manual canvas edit (shapes, arrows, custom fonts, uploaded images) is preserved verbatim.
