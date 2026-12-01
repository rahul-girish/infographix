# Retrieval & Clustering

Before generating or adapting a layout, Infographix retrieves structurally compatible SciPostLayout templates using `LayoutRetriever` (`src/models/layout_retrieval.py`). Macro-level layout archetypes and spatial grouping are also benchmarked in `src/clustering/`.

---

## Template Retrieval Engine (`src/models/layout_retrieval.py`)

`LayoutRetriever` is a constraint-aware, group-normalized nearest-neighbor retriever fitted **strictly on `train` split posters** (verified by `train_only_verified` in Phase 3 quality gates).

### Feature Groups & Normalization
Each feature group is preprocessed independently with `SimpleImputer(strategy="median")` + `RobustScaler`, then scaled by $1 / \sqrt{d}$ so larger groups do not dominate distance calculations:

| Group | Default Weight | Captures |
| :--- | :--- | :--- |
| `canvas` | `2.5` | Aspect ratio, orientation, canvas dimensions |
| `inventory` | `3.0` | Category counts and `has_<cat>` presence flags |
| `capacity` | `2.5` | Element count quantiles and content density |
| `structure` | `2.0` | Column/row counts and spatial distribution summaries |

Optional `cluster_labels` attach macro `archetype_cluster` IDs to each indexed poster.

### Retrieval & MMR Diversity Reranking (`retrieve_for_request`)

```mermaid
flowchart LR
    REQ["PosterRequest<br/>to_summary_dict()"] --> DIST["Group-Weighted<br/>Euclidean Distance"]
    DIST --> FILT["Hard Orientation Filter<br/>(with fallback)"]
    FILT --> TOP30["Top-30 Shortlist<br/>0.55 * compat + 0.45 * exp(-0.4 * d)"]
    TOP30 --> MMR["MMR Reranking (lambda=0.78)<br/>4x4 Grid Cosine + Column Penalty (+0.15)"]
    MMR --> OUT["Top-k Diverse Templates"]
```

1. Computes weighted Euclidean distance between the user's `PosterRequest` summary and all `train` posters.
2. Applies a hard orientation filter (`landscape` vs `portrait`, falling back gracefully if no candidates match).
3. Scores the top-30 shortlist using a blended relevance objective:
   $$\text{score} = 0.55 \cdot \text{compatibility\_score} + 0.45 \cdot \exp(-0.4 \cdot d)$$
4. Reranks with **Maximal Marginal Relevance (MMR, $\lambda = 0.78$)** using 4×4 occupancy grid cosine similarity plus a `+0.15` column-count redundancy penalty so returned candidates span distinct structural layouts.

### Registering & Evaluating the Retriever

```bash
# Fit strictly on train, evaluate on held-out test, and register in ClearML
PYTHONPATH=. .venv/bin/python -m src.registry.register_v2_models \
  --version 2.1.0 --stage candidate --dataset "SciPostLayout v2.0.0"
```

`evaluate_retrieval_comprehensive()` evaluates retrieval quality on held-out posters via `simulate_request_from_heldout_poster()`.

---

## Clustering & Benchmarks (`src/clustering/`)

### `PosterLayoutDBSCAN` & `SpatialBlockDBSCAN` (`src/clustering/dbscan_clustering.py`)
- **`PosterLayoutDBSCAN`**: Macro-level layout archetype clustering using `PCA(n_components=15)` + `DBSCAN` with `find_elbow_eps()` (k-distance quantile heuristic), inductive 1-NN out-of-sample `predict()` to nearest core points within `eps`, and `evaluate_clusters()`.
- **`SpatialBlockDBSCAN`**: Micro-level anisotropic 2D spatial clustering (`cluster_boxes()`) and nearest-neighbor `pair_figures_with_captions()`.

### Benchmark Suite (`src/clustering/comparison.py`)
`run_benchmarks()` compares:
- **K-Means** (`k=3`, `k=5`)
- **DBSCAN** (Raw 92 features, PCA-15, PCA-25)
- **Agglomerative** (`k=3`, Ward linkage)

Results are written to `reports/comparisons/clustering_comparison.{csv,json,md}`. The standalone ClearML registration script `src/registry/register_clearml_production_model.py` trains DBSCAN (PCA-15, `eps=4.8`, `min_samples=15`) and registers `poster_layout_clusterer`.
