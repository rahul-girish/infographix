# Frontend Web App

The Infographix web studio (`frontend/`) is a modern React + TypeScript application that lets researchers author structured poster content, invoke AI layout generation, refine layouts on an interactive 2D Konva canvas, submit feedback ratings, and export print-ready PNG or PDF posters.

---

## Technology Stack (`frontend/package.json`)

| Package | Version | Role |
| :--- | :--- | :--- |
| React / React DOM | `^19.3` | UI framework |
| TypeScript | `~6.0` | Static typing |
| Vite | `^8.3` | Dev server & production bundler |
| Tailwind CSS (`@tailwindcss/vite`) | `^4.3` | Utility-first styling |
| `konva` / `react-konva` | `^10.9` / `^19.3` | Interactive 2D HTML5 canvas editor |
| `zustand` | `^5.1` | Lightweight client state management |
| `react-router-dom` | `^7.18` | Client-side routing |
| `axios` | `^1.21` | HTTP client with 90s timeout & error normalization |
| `lucide-react` | `^0.475` | Iconography |

---

## Routing & User Flow (`frontend/src/App.tsx`)

| Route | Component | Purpose |
| :--- | :--- | :--- |
| `/` | `CreatePosterPage` | Author poster metadata & content blocks, upload figures, view recent runs, download training data export, and trigger `POST /api/v1/generate`. |
| `/editor` & `/editor/:runId` | `EditorPage` | Interactive Konva canvas workspace with auto-saving HITL edits, undo/redo, layers & properties drawers, regeneration modal, star feedback rating, and PNG/PDF export. |
| `*` | Redirect → `/` | Catch-all fallback. |

---

## Key Pages & Components

### `CreatePosterPage` (`frontend/src/pages/CreatePosterPage.tsx`)
- **Poster Presets & Canvas Config** (`frontend/src/constants/posterPresets.ts`): Select standard poster sizes (landscape/portrait) or custom dimensions, preferred column count (`1..4`), and accent color.
- **Dynamic Content Blocks**: Add, reorder, and edit `section`, `text`, `figure`, `table`, and `list` blocks.
- **Figure Upload (`frontend/src/services/assets.ts`)**: `assetsService.readImageWithMetadata()` validates image MIME types and enforces a **10 MB** size cap, automatically extracting natural width/height and intrinsic `aspectRatio` for leak-free layout prediction.
- **Recent Runs & Dataset Export**: Lists persisted runs (`GET /api/v1/runs`) to reopen directly in `/editor/:runId` and links to `/api/v1/runs/export/training-data`.

### `EditorPage` & Canvas Components (`frontend/src/pages/EditorPage.tsx`, `frontend/src/components/editor/`)
- **`PosterCanvas.tsx`**: Renders `text`, `image` (`contain`/`cover` cropping), `rect`, `circle`, `line`, and `arrow` elements on a `react-konva` `Stage` with:
  - Interactive `Transformer` resize and rotation handles
  - Alignment snap guides and optional grid overlay
  - Double-click inline `<textarea>` text editing
  - Registered `stageExporter` callback for high-resolution PNG export and server-side PDF conversion
- **`EditorPanels.tsx`**:
  - `EditorSidebar`: Add new shapes/text/images and inspect/reorder/toggle visibility/lock in the Layers panel.
  - `EditorProperties`: Edit typography, alignment, fill/stroke colors, locking, visibility, multi-element grouping, and canvas theme/size.
- **`RegenerateModal.tsx`**: Calls `draftStore.syncFromDocument()` to pull any new or edited canvas elements back into the structured draft, then calls `POST /api/v1/generate` to synthesize a fresh layout without losing edits.
- **HITL Auto-Save**: Canvas mutations trigger an **800 ms debounced** `PATCH /api/v1/runs/:runId` persisting `editedLayout` (which marks `was_edited = True` in Supabase for downstream retraining).

---

## State Management & API Layer

### Stores (`frontend/src/stores/`)
- **`useDraftStore` (`draftStore.ts`)**: Holds the authored poster metadata and `ContentBlockInput[]`. Persisted to `localStorage` under key `infographix_poster_draft_v1` with quota-safe image stripping. Provides `syncFromDocument()` and `toGenerateRequest()`.
- **`useEditorStore` (`editorStore.ts`)**: Holds the active `run`, `document`, single/multi-selection & grouping state, **50-step `undoStack`/`redoStack`**, zoom/fit/grid/snap toggles, and `stageExporter`.

### Services (`frontend/src/services/`)
- **`apiClient.ts`**: Axios instance configured with `baseURL = import.meta.env.VITE_API_BASE_URL || "/api"` and a `90000 ms` timeout, normalizing FastAPI `detail` error responses.
- **`posters.ts` (`postersService`)**:
  - `generate()` → `POST /v1/generate`
  - `getRun(runId)` → `GET /v1/runs/:runId`
  - `listRuns()` → `GET /v1/runs`
  - `updateRun(runId, payload)` → `PATCH /v1/runs/:runId`
  - `exportPdf(payload)` → `POST /v1/export/pdf`
  - `getTrainingExportUrl()` → `/v1/runs/export/training-data`

---

## Development & Build Commands

```bash
cd frontend
npm install

# Start Vite dev server (proxies /api -> http://localhost:10000 by default)
npm run dev

# Type-check and build production bundle (outputs to frontend/dist/)
npm run build

# Lint with ESLint
npm run lint

# Preview production build locally
npm run preview
```

!!! tip "Matching Backend Port"
    `frontend/vite.config.ts` proxies `/api` to `http://localhost:10000`, while `./run_backend.sh` runs on port `8000`. Set `VITE_API_BASE_URL=http://localhost:8000/api` in `frontend/.env` when developing locally against port `8000`.
