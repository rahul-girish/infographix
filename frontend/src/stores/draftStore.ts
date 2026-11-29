import { create } from "zustand";
import { matchPresetId, POSTER_SIZE_PRESETS } from "../constants/posterPresets";
import type {
  ContentBlockInput,
  EngineType,
  Orientation,
  PosterDocument,
  PosterGenerateRequest,
} from "../types";

const STORAGE_KEY = "infographix_poster_draft_v1";

export const STARTER_BLOCKS: ContentBlockInput[] = [
  {
    id: "intro",
    type: "section",
    heading: "1. Introduction",
    text: "State the research motivation, problem gap, and core contribution concisely for conference attendees.",
  },
  {
    id: "methods",
    type: "section",
    heading: "2. Methodology",
    text: "Describe your model architecture, dataset pipeline, and optimization strategy in clear steps.",
  },
  {
    id: "fig_main",
    type: "figure",
    heading: "Architecture / Primary Result",
    aspectRatio: 1.45,
    caption: "Figure 1: System pipeline and layout quality comparison.",
  },
  {
    id: "results",
    type: "section",
    heading: "3. Key Findings & Conclusion",
    text: "Summarize quantitative improvements, failure modes, and main takeaways.",
  },
];

export interface PosterDraftData {
  title: string;
  authors: string;
  affiliations: string;
  presetId: string;
  canvasWidth: number;
  canvasHeight: number;
  orientation: Orientation;
  preferredColumns: number | null;
  accentColor: string;
  background: string;
  engine: EngineType;
  blocks: ContentBlockInput[];
}

const DEFAULT_DRAFT: PosterDraftData = {
  title: "Constraint-Aware Layout Synthesis for Scientific Posters",
  authors: "Elena Rostova, Marcus Vance",
  affiliations: "Infographix Research Lab",
  presetId: "a0-landscape",
  canvasWidth: 1400,
  canvasHeight: 990,
  orientation: "landscape",
  preferredColumns: null,
  accentColor: "#3458e8",
  background: "#ffffff",
  engine: "neural",
  blocks: STARTER_BLOCKS,
};

function loadDraftFromStorage(): PosterDraftData {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return structuredClone(DEFAULT_DRAFT);
    const parsed = JSON.parse(raw) as Partial<PosterDraftData>;
    const width = Math.min(4000, Math.max(400, Number(parsed.canvasWidth) || DEFAULT_DRAFT.canvasWidth));
    const height = Math.min(4000, Math.max(400, Number(parsed.canvasHeight) || DEFAULT_DRAFT.canvasHeight));
    const orientation: Orientation = width >= height ? "landscape" : "portrait";
    return {
      title: typeof parsed.title === "string" ? parsed.title : DEFAULT_DRAFT.title,
      authors: typeof parsed.authors === "string" ? parsed.authors : DEFAULT_DRAFT.authors,
      affiliations:
        typeof parsed.affiliations === "string" ? parsed.affiliations : DEFAULT_DRAFT.affiliations,
      presetId: typeof parsed.presetId === "string" ? parsed.presetId : matchPresetId(width, height),
      canvasWidth: width,
      canvasHeight: height,
      orientation,
      preferredColumns:
        parsed.preferredColumns === null || typeof parsed.preferredColumns === "number"
          ? parsed.preferredColumns
          : null,
      accentColor:
        typeof parsed.accentColor === "string" ? parsed.accentColor : DEFAULT_DRAFT.accentColor,
      background:
        typeof parsed.background === "string" ? parsed.background : DEFAULT_DRAFT.background,
      engine: parsed.engine === "adaptation" || parsed.engine === "neural" ? parsed.engine : "neural",
      blocks: Array.isArray(parsed.blocks) ? parsed.blocks : structuredClone(STARTER_BLOCKS),
    };
  } catch {
    return structuredClone(DEFAULT_DRAFT);
  }
}

function persistDraft(data: PosterDraftData): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(data));
  } catch {
    // Fallback if inline base64 images exceed localStorage quota: persist text & layout metadata
    try {
      const slim: PosterDraftData = {
        ...data,
        blocks: data.blocks.map((b) =>
          b.imageDataUrl && b.imageDataUrl.length > 50_000 ? { ...b, imageDataUrl: undefined } : b
        ),
      };
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(slim));
    } catch {
      /* storage unavailable */
    }
  }
}

function extractDraftData(state: DraftStoreState): PosterDraftData {
  return {
    title: state.title,
    authors: state.authors,
    affiliations: state.affiliations,
    presetId: state.presetId,
    canvasWidth: state.canvasWidth,
    canvasHeight: state.canvasHeight,
    orientation: state.orientation,
    preferredColumns: state.preferredColumns,
    accentColor: state.accentColor,
    background: state.background,
    engine: state.engine,
    blocks: state.blocks,
  };
}

interface DraftStoreState extends PosterDraftData {
  setField: (patch: Partial<PosterDraftData>) => void;
  selectPreset: (presetId: string) => void;
  setCustomSize: (width: number, height: number) => void;
  setBlocks: (blocks: ContentBlockInput[]) => void;
  updateBlock: (id: string, patch: Partial<ContentBlockInput>) => void;
  addBlock: (type: ContentBlockInput["type"]) => void;
  moveBlock: (index: number, delta: -1 | 1) => void;
  removeBlock: (id: string) => void;
  resetToStarter: () => void;
  clearDraft: () => void;
  syncFromDocument: (doc: PosterDocument) => number;
  toGenerateRequest: () => PosterGenerateRequest;
}

const initial = loadDraftFromStorage();

export const useDraftStore = create<DraftStoreState>((set, get) => ({
  ...initial,

  setField: (patch) =>
    set((state) => {
      const next = { ...extractDraftData(state), ...patch };
      persistDraft(next);
      return next;
    }),

  selectPreset: (presetId) => {
    const preset = POSTER_SIZE_PRESETS.find((p) => p.id === presetId);
    if (!preset) {
      get().setField({ presetId: "custom" });
      return;
    }
    get().setField({
      presetId: preset.id,
      canvasWidth: preset.width,
      canvasHeight: preset.height,
      orientation: preset.orientation,
    });
  },

  setCustomSize: (width, height) => {
    const w = Math.min(4000, Math.max(400, Math.round(width) || 1000));
    const h = Math.min(4000, Math.max(400, Math.round(height) || 700));
    get().setField({
      canvasWidth: w,
      canvasHeight: h,
      orientation: w >= h ? "landscape" : "portrait",
      presetId: matchPresetId(w, h),
    });
  },

  setBlocks: (blocks) => get().setField({ blocks }),

  updateBlock: (id, patch) => {
    const blocks = get().blocks.map((b) => (b.id === id ? { ...b, ...patch } : b));
    get().setField({ blocks });
  },

  addBlock: (type) => {
    const id = `${type}_${crypto.randomUUID().slice(0, 6)}`;
    let newBlock: ContentBlockInput;
    if (type === "figure") {
      newBlock = {
        id,
        type: "figure",
        heading: "Figure",
        aspectRatio: 1.33,
        caption: "Figure caption",
      };
    } else if (type === "table") {
      newBlock = {
        id,
        type: "table",
        heading: "Quantitative Results Table",
        tableRows: 4,
        tableCols: 3,
        caption: "Table 1: Benchmark metrics.",
      };
    } else {
      newBlock = {
        id,
        type,
        heading: type === "list" ? "Key Highlights" : "New Section",
        text: "",
      };
    }
    get().setField({ blocks: [...get().blocks, newBlock] });
  },

  moveBlock: (index, delta) => {
    const blocks = [...get().blocks];
    const target = index + delta;
    if (target < 0 || target >= blocks.length) return;
    [blocks[index], blocks[target]] = [blocks[target], blocks[index]];
    get().setField({ blocks });
  },

  removeBlock: (id) => {
    get().setField({ blocks: get().blocks.filter((b) => b.id !== id) });
  },

  resetToStarter: () => {
    const fresh = structuredClone(DEFAULT_DRAFT);
    persistDraft(fresh);
    set(fresh);
  },

  clearDraft: () => {
    const cleared: PosterDraftData = {
      ...extractDraftData(get()),
      title: "",
      authors: "",
      affiliations: "",
      blocks: [
        {
          id: `section_${crypto.randomUUID().slice(0, 6)}`,
          type: "section",
          heading: "1. Overview",
          text: "",
        },
      ],
    };
    persistDraft(cleared);
    set(cleared);
  },

  syncFromDocument: (doc) => {
    const state = get();
    let addedCount = 0;
    const nextBlocks = state.blocks.map((b) => ({ ...b }));
    const blockById = new Map(nextBlocks.map((b) => [b.id, b]));

    let nextTitle = doc.title?.trim() || state.title;
    let nextAuthors = state.authors;
    let nextAffiliations = state.affiliations;

    const ignoredRoles = new Set(["header_background", "figure_label", "table_label"]);

    for (const el of doc.elements) {
      if (!el.visible) continue;
      if (el.semanticRole && ignoredRoles.has(el.semanticRole)) continue;

      if (el.id === "b_title" || el.semanticRole === "title") {
        if (el.text?.trim()) nextTitle = el.text.trim();
        continue;
      }

      if (el.id === "b_auth" || el.semanticRole === "author_info") {
        if (el.text?.trim()) {
          const parts = el.text.split(" — ");
          nextAuthors = parts[0]?.trim() || nextAuthors;
          if (parts.length > 1) {
            nextAffiliations = parts.slice(1).join(" — ").trim();
          }
        }
        continue;
      }

      const sourceId = el.sourceBlockId;
      if (sourceId && blockById.has(sourceId)) {
        const blk = blockById.get(sourceId)!;
        if (el.semanticRole === "section" && el.text !== undefined) {
          blk.heading = el.text;
        } else if (
          (el.semanticRole === "text" || el.semanticRole === "list") &&
          el.text !== undefined
        ) {
          blk.text = el.text;
        } else if (el.semanticRole === "caption" && el.text !== undefined) {
          blk.caption = el.text;
        } else if (el.type === "image" && el.src && el.src !== "[inline-image-omitted]") {
          blk.imageDataUrl = el.src;
          if (el.width > 0 && el.height > 0) {
            blk.aspectRatio = Math.round((el.width / el.height) * 100) / 100;
          }
        }
        continue;
      }

      // User-added elements on the canvas (no sourceBlockId): sync into draft blocks so they persist & regenerate!
      if (!sourceId && (el.type === "text" || el.type === "image")) {
        const existingCustom = blockById.get(el.id);
        if (el.type === "text") {
          const txt = (el.text || "").trim();
          if (!txt) continue;
          const isHeadingLike = el.fontWeight === "bold" && txt.length < 80;
          if (existingCustom) {
            if (isHeadingLike) existingCustom.heading = txt;
            else existingCustom.text = txt;
          } else {
            const added: ContentBlockInput = {
              id: el.id,
              type: "section",
              heading: isHeadingLike ? txt : el.name || "Added Text",
              text: isHeadingLike ? "" : txt,
            };
            nextBlocks.push(added);
            blockById.set(added.id, added);
            addedCount += 1;
          }
        } else if (el.type === "image" && el.src && el.src !== "[inline-image-omitted]") {
          const ratio =
            el.width > 0 && el.height > 0
              ? Math.min(4, Math.max(0.25, Math.round((el.width / el.height) * 100) / 100))
              : 1.33;
          if (existingCustom) {
            existingCustom.imageDataUrl = el.src;
            existingCustom.aspectRatio = ratio;
          } else {
            const added: ContentBlockInput = {
              id: el.id,
              type: "figure",
              heading: el.name || "Added Figure",
              imageDataUrl: el.src,
              aspectRatio: ratio,
            };
            nextBlocks.push(added);
            blockById.set(added.id, added);
            addedCount += 1;
          }
        }
      }
    }

    const w = doc.width || state.canvasWidth;
    const h = doc.height || state.canvasHeight;
    const next: PosterDraftData = {
      ...extractDraftData(state),
      title: nextTitle,
      authors: nextAuthors,
      affiliations: nextAffiliations,
      canvasWidth: w,
      canvasHeight: h,
      orientation: w >= h ? "landscape" : "portrait",
      presetId: matchPresetId(w, h),
      accentColor: doc.accentColor || state.accentColor,
      background: doc.background || state.background,
      blocks: nextBlocks,
    };
    persistDraft(next);
    set(next);
    return addedCount;
  },

  toGenerateRequest: () => {
    const s = get();
    return {
      title: s.title.trim(),
      authors: s.authors.trim(),
      affiliations: s.affiliations.trim(),
      orientation: s.canvasWidth >= s.canvasHeight ? "landscape" : "portrait",
      canvasWidth: s.canvasWidth,
      canvasHeight: s.canvasHeight,
      preferredColumns: s.preferredColumns,
      accentColor: s.accentColor,
      background: s.background,
      engine: s.engine,
      blocks: s.blocks,
    };
  },
}));
