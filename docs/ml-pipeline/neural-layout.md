# Neural Layout Model

The neural layout pipeline (`src/neural_layout/`) predicts publication-grade poster bounding boxes, column assignments, reading order, and macro column counts directly from variable-length user content conditioned on a retrieved SciPostLayout template.

---

## Stage A — Anti-Leakage Dataset (`src/neural_layout/dataset.py`)

`PosterLayoutDataset` constructs `(content_items, template_slots, targets)` pairs across 9 `KNOWN_CATEGORIES` with strict anti-leakage guarantees:

- **Target Exclusion**: During template retrieval for any training poster, `target_poster_id` is explicitly excluded so a poster can never condition on itself.
- **No Bounding-Box Leakage**: Text lengths (`word_count`, `char_count`) and image aspect ratios (`intrinsic_aspect_ratio`) come exclusively from offline PyMuPDF extraction (`elements.parquet`) or `pdftotext -bbox-layout` / `pdfimages -list`. Missing metadata is explicitly flagged via `has_text_length=0` / `has_aspect_ratio=0` instead of estimating from ground-truth bounding boxes.
- **Order Decoupling**: Input items are deterministically shuffled so input order is decoupled from reading order.

### Feature Dimensions

| Tensor | Dim | Features |
| :--- | :--- | :--- |
| `UserContentItem` (`CONTENT_FEAT_DIM`) | **18** | 9 category one-hot + `log1p(word_count)`, `log1p(char_count)`, `has_text_length`, `aspect_ratio`, `has_aspect_ratio`, `section_group_norm`, `in_cat_rank_norm`, `priority`, `shuffled_order_idx / total_items` |
| `TemplateSlotItem` (`TEMPLATE_FEAT_DIM`) | **16** | 9 category one-hot + `x0`, `y0`, `w`, `h`, `cx`, `cy`, `area` |

---

## Stage B — Model Architecture (`src/neural_layout/`)

`TemplateConditionedLayoutModel` (`layout_model.py`) combines three Transformer modules:

```mermaid
flowchart TD
    C["Content Items (B, M, 18)"] --> CE["ContentEncoder<br/>Set Transformer + PMA macro_query"]
    T["Template Slots (B, K, 16)"] --> TE["TemplateEncoder<br/>Set Transformer"]
    CE -->|element_embeds + macro_embed| LD["LayoutDecoder<br/>Cross-Attention (Content -> Template)<br/>+ Inter-Element Self-Attention"]
    TE -->|template_embeds| LD
    LD --> H1["bbox_head<br/>(independent or bounded + anchor)"]
    LD --> H2["column_head (B, M, 5)"]
    LD --> H3["order_head (B, M)"]
    LD --> H4["macro_column_head (B, 5)"]
```

- **`ContentEncoder` (`content_encoder.py`)**: `SetAttentionBlock` stack (Multi-Head Attention + GELU FFN) plus a learned `macro_query` Pooling by Multihead Attention (PMA) producing `(element_embeds [B, M, d], macro_embed [B, d])`.
- **`TemplateEncoder` (`template_encoder.py`)**: Set Transformer encoding retrieved conditioning template slots into `[B, K, d]`.
- **`LayoutDecoder` (`layout_decoder.py`)**: Alternating cross-attention (content queries attending to template keys/values), inter-element self-attention, and FFN feeding four heads:
  1. **`bbox_head`**: Supports `"independent"` (sigmoid `[x0, y0, w, h]`) and `"bounded"` (canvas-bounded $x_0 = \sigma(r_x)(1 - w)$, $y_0 = \sigma(r_y)(1 - h)$) plus optional `use_anchor_conditioning` (category-biased soft attention over template slots + zero-initialized residual delta logits).
  2. **`column_head`**: 5-class column assignment logits per element.
  3. **`order_head`**: Continuous reading-order score per element.
  4. **`macro_column_head`**: Global poster column-count logits (1–5).

Default full config: `d_model=128`, `num_heads=4`, `encoder_layers=3`, `decoder_layers=3`, `ffn_dim=256`. Automated cloud retraining (`retraining/retrain.py`) uses a lightweight CPU-friendly variant: `d_model=96`, `num_heads=4`, `encoder_layers=2`, `decoder_layers=2`, `ffn_dim=192`, `bbox_parameterization="bounded"`, `use_anchor_conditioning=True`, `include_order_index=False`.

---

## Multi-Task Loss Objective (`src/neural_layout/losses.py`)

`MultiTaskLayoutLoss` (with optional within-category Hungarian matching via `scipy.optimize.linear_sum_assignment`) optimizes 9 terms:

1. `L_box` — SmoothL1 bounding-box regression
2. `L_size` — Log-width / log-height SmoothL1
3. `L_giou` — Generalized IoU loss
4. `L_bound` — Hard canvas-boundary overflow penalty
5. `L_overlap` — Scale-invariant pairwise IoU penalty (exempting explicit ground-truth overlaps such as figure-in-section)
6. `L_col` — Per-element column cross-entropy
7. `L_aspect` — Masked intrinsic aspect-ratio preservation (only where `has_aspect_ratio=1`)
8. `L_order` — Pairwise reading-order ranking loss
9. `L_macro` — Global macro column-count cross-entropy

---

## Post-Processing Refiner (`src/neural_layout/postprocess.py`)

`NeuralLayoutRefiner` (`refine_single`) converts raw neural predictions into clean, print-ready poster geometry:
- Snaps elements onto a **0-overlap** column grid guided by predicted macro column count, per-element column logits, and reading-order scores.
- Packs header banners (titles, authors, affiliations) at the top of the canvas.
- Preserves intrinsic figure aspect ratios and canvas margins, achieving `0.0` overlap and `0.0` canvas overflow in production.

---

## Training, Evaluation & Visualization

- **Trainer (`trainer.py`)**: `LayoutTrainer` supports AdamW/Adam, cosine-warmup LR scheduling, CUDA AMP, gradient clipping, early stopping, checkpointing (`models/checkpoints/neural_layout/{best_model.pt, latest_checkpoint.pt}`), and **ClearML Cloud** experiment tracking.
- **Evaluator (`evaluator.py`)**: `LayoutEvaluator` computes direct and within-category Hungarian IoU, GIoU, center/WH L1, boundary violation rate, unintended overlap rate/area, column/macro accuracy, reading-order Kendall's Tau, aspect fidelity, collapse diagnostics, and dual baseline comparisons (Ground Truth vs. Neural vs. Retrieved Template).
- **Visualizations (`visualize.py`)**: `render_tri_layout_comparison`, `render_five_panel_comparison`, and `render_training_curves`.

### Local CPU & Colab GPU Commands

```bash
# Quick local CPU validation run reported to ClearML Cloud
PYTHONPATH=. .venv/bin/python -u scripts/train_neural_layout_local.py \
  --epochs 3 --train-samples 16 --val-samples 8

# Inspect Stage A anti-leakage training samples
PYTHONPATH=. .venv/bin/python scripts/inspect_training_samples.py
```

For GPU training, use the turnkey notebook `notebooks/04_neural_layout_model.ipynb` (generated via `scripts/generate_colab_notebook.py`) with `CLEARML_API_ACCESS_KEY` and `CLEARML_API_SECRET_KEY` stored in Colab Secrets.
