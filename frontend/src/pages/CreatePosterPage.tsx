import { useEffect, useState, type ChangeEvent, type FormEvent } from "react";
import { useNavigate } from "react-router-dom";
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  Database,
  Download,
  FileImage,
  FileText,
  List,
  Loader2,
  Maximize2,
  Palette,
  Plus,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Table2,
  Trash2,
  X,
} from "lucide-react";
import { POSTER_SIZE_PRESETS } from "../constants/posterPresets";
import { assetsService } from "../services/assets";
import { postersService } from "../services/posters";
import { useDraftStore } from "../stores/draftStore";
import { useEditorStore } from "../stores/editorStore";
import type {
  GenerationRunSummary,
  GovernedModelSummary,
  PublicGovernanceStatus,
  RunGovernanceProvenance,
} from "../types";

const ACCENT_COLORS = [
  { name: "Indigo", hex: "#3458e8" },
  { name: "Violet", hex: "#7048db" },
  { name: "Teal", hex: "#087f9b" },
  { name: "Emerald", hex: "#14866d" },
  { name: "Crimson", hex: "#be123c" },
  { name: "Slate", hex: "#334155" },
];

function countWords(text?: string): number {
  if (!text || !text.trim()) return 0;
  return text.trim().split(/\s+/).length;
}

export default function CreatePosterPage() {
  const navigate = useNavigate();
  const setRun = useEditorStore((state) => state.setRun);

  const title = useDraftStore((s) => s.title);
  const authors = useDraftStore((s) => s.authors);
  const affiliations = useDraftStore((s) => s.affiliations);
  const presetId = useDraftStore((s) => s.presetId);
  const canvasWidth = useDraftStore((s) => s.canvasWidth);
  const canvasHeight = useDraftStore((s) => s.canvasHeight);
  const orientation = useDraftStore((s) => s.orientation);
  const preferredColumns = useDraftStore((s) => s.preferredColumns);
  const accentColor = useDraftStore((s) => s.accentColor);
  const blocks = useDraftStore((s) => s.blocks);

  const setField = useDraftStore((s) => s.setField);
  const selectPreset = useDraftStore((s) => s.selectPreset);
  const setCustomSize = useDraftStore((s) => s.setCustomSize);
  const updateBlock = useDraftStore((s) => s.updateBlock);
  const addBlock = useDraftStore((s) => s.addBlock);
  const moveBlock = useDraftStore((s) => s.moveBlock);
  const removeBlock = useDraftStore((s) => s.removeBlock);
  const resetToStarter = useDraftStore((s) => s.resetToStarter);
  const clearDraft = useDraftStore((s) => s.clearDraft);
  const toGenerateRequest = useDraftStore((s) => s.toGenerateRequest);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [recentRuns, setRecentRuns] = useState<GenerationRunSummary[]>([]);
  const [govStatus, setGovStatus] = useState<PublicGovernanceStatus | null>(null);

  useEffect(() => {
    void postersService
      .listRuns(8)
      .then(setRecentRuns)
      .catch(() => {
        /* ignore if backend isn't reachable yet */
      });
    void postersService
      .getHealth()
      .then((health) => setGovStatus(health.governance ?? null))
      .catch(() => {
        /* ignore if backend isn't reachable yet */
      });
  }, []);

  async function handleFigureImage(blockId: string, event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      const { dataUrl, aspectRatio } = await assetsService.readImageWithMetadata(file);
      updateBlock(blockId, {
        imageDataUrl: dataUrl,
        aspectRatio,
        heading: file.name.replace(/\.[^.]+$/, ""),
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load image.");
    } finally {
      event.target.value = "";
    }
  }

  async function handleGenerate(event: FormEvent) {
    event.preventDefault();
    if (!title.trim()) {
      setError("Please enter a poster title.");
      return;
    }
    setError("");
    setSubmitting(true);
    try {
      const run = await postersService.generate(toGenerateRequest());
      setRun(run);
      navigate(`/editor/${run.id}`);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Layout generation failed. Check that the backend server is running."
      );
    } finally {
      setSubmitting(false);
    }
  }

  const totalWords =
    countWords(title) +
    blocks.reduce((sum, blk) => sum + countWords(blk.heading) + countWords(blk.text), 0);

  return (
    <div className="workspace-page">
      <header className="workspace-header">
        <div className="brand-lockup">
          <span className="brand-mark">
            <Sparkles size={18} />
          </span>
          <div>
            <strong>Infographix</strong>
            <small>AI Scientific Poster Layout Studio</small>
          </div>
        </div>
        <div className="workspace-header-actions">
          {govStatus && (
            <span
              className={`gov-status-pill gov-${govStatus.overall_status}`}
              title={`MLOps Governance (${govStatus.clearml_mode} registry) • ${govStatus.active_policies_count} active policies`}
            >
              {govStatus.overall_status === "degraded" ? (
                <AlertTriangle size={13} />
              ) : (
                <ShieldCheck size={13} />
              )}
              {govStatus.overall_status === "compliant"
                ? "Governance: Compliant"
                : govStatus.overall_status === "degraded"
                  ? "Governance: Drift Guard Active"
                  : `Governance: ${govStatus.active_policies_count} Policies Active`}
            </span>
          )}
          <span className="draft-saved-pill" title="Your inputs are saved automatically in this browser">
            <CheckCircle2 size={13} /> Draft auto-saved
          </span>
          <a
            className="secondary-button"
            href={postersService.getTrainingExportUrl("jsonl")}
            download="infographix_training_runs.jsonl"
          >
            <Download size={14} /> Export Training Data
          </a>
        </div>
      </header>

      <main className="create-main">
        <form className="create-form-column" onSubmit={(e) => void handleGenerate(e)}>
          <div className="flow-heading compact-heading">
            <span className="section-kicker">AI POSTER LAYOUT GENERATOR</span>
            <h1>Compose your poster</h1>
            <p>
              Enter your content, choose a poster size preset, and let the layout engine arrange
              your sections and figures with zero overlap. Everything persists automatically when
              you return from the editor.
            </p>
          </div>

          <section className="config-block">
            <div className="config-block-heading">
              <span className="config-icon">
                <FileText size={18} />
              </span>
              <div>
                <h2>Poster details</h2>
                <p>Header title, authors, and institutional affiliations.</p>
              </div>
            </div>

            <div className="create-field-stack">
              <label className="create-label">
                <span>Poster title *</span>
                <input
                  required
                  value={title}
                  onChange={(e) => setField({ title: e.target.value })}
                  placeholder="Enter your scientific poster title"
                />
              </label>

              <div className="create-two-col">
                <label className="create-label">
                  <span>Authors</span>
                  <input
                    value={authors}
                    onChange={(e) => setField({ authors: e.target.value })}
                    placeholder="Jane Doe, John Smith"
                  />
                </label>
                <label className="create-label">
                  <span>Affiliations</span>
                  <input
                    value={affiliations}
                    onChange={(e) => setField({ affiliations: e.target.value })}
                    placeholder="University / Research Lab"
                  />
                </label>
              </div>
            </div>
          </section>

          <section className="config-block">
            <div className="config-block-heading">
              <span className="config-icon">
                <Maximize2 size={18} />
              </span>
              <div>
                <h2>Poster size &amp; presets</h2>
                <p>
                  Active canvas: <strong>{canvasWidth} × {canvasHeight} px</strong> ({orientation},{" "}
                  {(canvasWidth / Math.max(1, canvasHeight)).toFixed(2)}:1)
                </p>
              </div>
            </div>

            <div className="size-preset-grid">
              {POSTER_SIZE_PRESETS.map((preset) => {
                const isSelected = presetId === preset.id;
                const maxDim = Math.max(preset.width, preset.height);
                const previewW = Math.round((preset.width / maxDim) * 34);
                const previewH = Math.round((preset.height / maxDim) * 34);
                return (
                  <button
                    key={preset.id}
                    type="button"
                    className={`size-preset-card ${isSelected ? "active" : ""}`}
                    onClick={() => selectPreset(preset.id)}
                  >
                    <span
                      className="size-preset-thumb"
                      style={{ width: `${previewW}px`, height: `${previewH}px` }}
                    />
                    <span className="size-preset-copy">
                      <strong>{preset.label}</strong>
                      <small>{preset.subtitle}</small>
                    </span>
                  </button>
                );
              })}

              <button
                type="button"
                className={`size-preset-card ${presetId === "custom" ? "active" : ""}`}
                onClick={() => selectPreset("custom")}
              >
                <span className="size-preset-thumb custom-thumb">W×H</span>
                <span className="size-preset-copy">
                  <strong>Custom Size</strong>
                  <small>1 – 3999 px</small>
                </span>
              </button>
            </div>

            <div className="custom-size-bar">
              <label className="create-label">
                <span>Width (px)</span>
                <input
                  type="number"
                  min={1}
                  max={3999}
                  step={1}
                  value={canvasWidth}
                  onChange={(e) => {
                    const val = parseInt(e.target.value, 10);
                    if (!Number.isNaN(val) && val > 0 && val < 4000) {
                      setCustomSize(val, canvasHeight);
                    }
                  }}
                />
              </label>
              <label className="create-label">
                <span>Height (px)</span>
                <input
                  type="number"
                  min={1}
                  max={3999}
                  step={1}
                  value={canvasHeight}
                  onChange={(e) => {
                    const val = parseInt(e.target.value, 10);
                    if (!Number.isNaN(val) && val > 0 && val < 4000) {
                      setCustomSize(canvasWidth, val);
                    }
                  }}
                />
              </label>
              <button
                type="button"
                className="secondary-button swap-dim-btn"
                title="Swap width and height"
                onClick={() => setCustomSize(canvasHeight, canvasWidth)}
              >
                Swap W / H
              </button>
            </div>
          </section>

          <section className="config-block">
            <div className="config-block-heading">
              <span className="config-icon">
                <Palette size={18} />
              </span>
              <div>
                <h2>Layout &amp; style</h2>
                <p>Choose column count and header accent color.</p>
              </div>
            </div>

            <div className="create-two-col">
              <div className="create-label">
                <span>Preferred columns</span>
                <div className="pill-toggle-row">
                  {[null, 2, 3, 4].map((col) => (
                    <button
                      key={String(col)}
                      type="button"
                      className={preferredColumns === col ? "pill-toggle active" : "pill-toggle"}
                      onClick={() => setField({ preferredColumns: col })}
                    >
                      {col === null ? "Auto" : `${col} Cols`}
                    </button>
                  ))}
                </div>
              </div>

              <div className="create-label">
                <span>Accent color</span>
                <div className="color-options" style={{ marginTop: 4 }}>
                  {ACCENT_COLORS.map((color) => (
                    <button
                      key={color.hex}
                      type="button"
                      title={color.name}
                      aria-label={`Accent ${color.name}`}
                      className={`color-swatch ${accentColor === color.hex ? "active" : ""}`}
                      style={{ backgroundColor: color.hex }}
                      onClick={() => setField({ accentColor: color.hex })}
                    />
                  ))}
                </div>
              </div>
            </div>
          </section>

          <section className="config-block">
            <div className="config-block-heading">
              <span className="config-icon">
                <Sparkles size={18} />
              </span>
              <div style={{ flex: 1 }}>
                <h2>
                  Content blocks ({blocks.length})
                  <span className="word-count-summary">{totalWords} words total</span>
                </h2>
                <p>Add sections, bullet lists, figures, or tables. Word counts and aspect ratios guide box sizing.</p>
              </div>
            </div>

            <div className="review-sections">
              {blocks.map((block, index) => (
                <div key={block.id} className="review-section">
                  <div className="section-order">
                    <span>{index + 1}</span>
                    <button
                      type="button"
                      title="Move up"
                      disabled={index === 0}
                      onClick={() => moveBlock(index, -1)}
                    >
                      <ArrowUp size={13} />
                    </button>
                    <button
                      type="button"
                      title="Move down"
                      disabled={index === blocks.length - 1}
                      onClick={() => moveBlock(index, 1)}
                    >
                      <ArrowDown size={13} />
                    </button>
                  </div>

                  <div className="section-fields">
                    <div className="block-type-row">
                      <span className="block-type-pill">{block.type.toUpperCase()}</span>
                      <input
                        className="section-title-input"
                        value={block.heading || ""}
                        onChange={(e) => updateBlock(block.id, { heading: e.target.value })}
                        placeholder={
                          block.type === "figure"
                            ? "Figure title / label"
                            : block.type === "table"
                            ? "Table title"
                            : "Section heading"
                        }
                      />
                      {(block.type === "section" || block.type === "text" || block.type === "list") && (
                        <span className="block-word-pill">{countWords(block.text)}w</span>
                      )}
                    </div>

                    {(block.type === "section" ||
                      block.type === "text" ||
                      block.type === "list") && (
                      <textarea
                        rows={3}
                        value={block.text || ""}
                        onChange={(e) => updateBlock(block.id, { text: e.target.value })}
                        placeholder="Enter section text (word count directly drives layout sizing)..."
                      />
                    )}

                    {block.type === "figure" && (
                      <div className="figure-block-body">
                        {block.imageDataUrl && (
                          <div className="figure-thumb-preview">
                            <img src={block.imageDataUrl} alt={block.heading || "Figure preview"} />
                            <button
                              type="button"
                              title="Remove image"
                              onClick={() => updateBlock(block.id, { imageDataUrl: undefined })}
                            >
                              <X size={12} />
                            </button>
                          </div>
                        )}
                        <div className="figure-input-grid">
                          <label className="secondary-button">
                            <FileImage size={14} />{" "}
                            {block.imageDataUrl ? "Change image" : "Attach image (optional)"}
                            <input
                              className="visually-hidden"
                              type="file"
                              accept="image/*"
                              onChange={(e) => void handleFigureImage(block.id, e)}
                            />
                          </label>
                          <label className="inline-mini-field">
                            <span>Aspect ratio</span>
                            <input
                              type="number"
                              step="0.05"
                              min="0.3"
                              max="4"
                              value={block.aspectRatio ?? 1.33}
                              onChange={(e) =>
                                updateBlock(block.id, {
                                  aspectRatio: Number(e.target.value) || 1.33,
                                })
                              }
                            />
                          </label>
                          <input
                            className="caption-input"
                            value={block.caption || ""}
                            onChange={(e) => updateBlock(block.id, { caption: e.target.value })}
                            placeholder="Figure caption (optional)"
                          />
                        </div>
                      </div>
                    )}

                    {block.type === "table" && (
                      <div className="figure-input-grid">
                        <label className="inline-mini-field">
                          <span>Rows</span>
                          <input
                            type="number"
                            min="1"
                            max="20"
                            value={block.tableRows ?? 4}
                            onChange={(e) =>
                              updateBlock(block.id, { tableRows: Number(e.target.value) || 4 })
                            }
                          />
                        </label>
                        <label className="inline-mini-field">
                          <span>Cols</span>
                          <input
                            type="number"
                            min="1"
                            max="12"
                            value={block.tableCols ?? 3}
                            onChange={(e) =>
                              updateBlock(block.id, { tableCols: Number(e.target.value) || 3 })
                            }
                          />
                        </label>
                        <input
                          className="caption-input"
                          value={block.caption || ""}
                          onChange={(e) => updateBlock(block.id, { caption: e.target.value })}
                          placeholder="Table caption (optional)"
                        />
                      </div>
                    )}
                  </div>

                  <div className="section-actions">
                    <button
                      type="button"
                      className="remove-section"
                      title="Remove block"
                      onClick={() => removeBlock(block.id)}
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                </div>
              ))}
            </div>

            <div className="add-block-bar">
              <button
                type="button"
                className="add-section-button"
                onClick={() => addBlock("section")}
              >
                <Plus size={14} /> Add text section
              </button>
              <button
                type="button"
                className="add-section-button"
                onClick={() => addBlock("list")}
              >
                <List size={14} /> Add bullet list
              </button>
              <button
                type="button"
                className="add-section-button"
                onClick={() => addBlock("figure")}
              >
                <FileImage size={14} /> Add figure
              </button>
              <button
                type="button"
                className="add-section-button"
                onClick={() => addBlock("table")}
              >
                <Table2 size={14} /> Add table
              </button>
            </div>
          </section>

          {error && (
            <div className="form-alert error-alert" role="alert">
              {error}
            </div>
          )}

          <div className="flow-actions">
            <div className="flow-left-actions">
              <button type="button" className="text-button" onClick={resetToStarter}>
                <RotateCcw size={13} /> Reset sample
              </button>
              <button type="button" className="text-button" onClick={clearDraft}>
                Clear all
              </button>
            </div>
            <button type="submit" className="primary-button" disabled={submitting}>
              {submitting ? (
                <>
                  <Loader2 size={16} className="spin" /> Running layout model…
                </>
              ) : (
                <>
                  <Sparkles size={16} /> Generate &amp; Open Editor
                </>
              )}
            </button>
          </div>
        </form>

        <aside className="runs-sidebar">
          {govStatus && (
            <div className="runs-card gov-sidebar-card">
              <div className="runs-card-header">
                <ShieldCheck size={16} />
                <div>
                  <strong>Model Governance</strong>
                  <small>Policy gates • Dataset lineage • Drift guard</small>
                </div>
              </div>

              <div className="gov-summary-chips">
                <span>{govStatus.active_policies_count} policies</span>
                <span>{govStatus.governed_datasets_count} datasets</span>
                <span>{govStatus.clearml_mode === "clearml" ? "ClearML Live" : "Mock Registry"}</span>
              </div>

              <div className="gov-models-list">
                {(
                  [
                    { family: "poster_layout_retriever", label: "Layout Retriever" },
                    { family: "poster_layout_generator", label: "Neural Generator" },
                  ] as const
                ).map(({ family, label }) => {
                  const activeModel: GovernedModelSummary | null | undefined =
                    govStatus.production_models[family] ??
                    govStatus.non_production_candidates?.[family];
                  return (
                    <div key={family} className="gov-model-row">
                      <div className="gov-model-top">
                        <strong>{label}</strong>
                        {activeModel ? (
                          <span
                            className={`gov-stage-badge stage-${activeModel.lifecycle_status} comp-${activeModel.compliance_status}`}
                          >
                            {activeModel.lifecycle_status}
                          </span>
                        ) : (
                          <span className="gov-stage-badge stage-unregistered">unregistered</span>
                        )}
                      </div>
                      {activeModel ? (
                        <div className="gov-model-meta">
                          <span>v{activeModel.semantic_version}</span>
                          <span>{activeModel.compliance_status}</span>
                          {activeModel.drift_status !== "unknown" && (
                            <span>drift: {activeModel.drift_status}</span>
                          )}
                          {activeModel.dataset_version && (
                            <span title="Governed dataset lineage">{activeModel.dataset_version}</span>
                          )}
                        </div>
                      ) : (
                        <small className="gov-model-empty">Awaiting governance registration</small>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          <div className="runs-card">
            <div className="runs-card-header">
              <Database size={16} />
              <div>
                <strong>Recent Supabase Runs</strong>
                <small>Logged inputs + generated/edited layouts</small>
              </div>
            </div>
            {recentRuns.length === 0 ? (
              <p className="runs-empty">
                No runs recorded yet. Generate a poster to log your first MLOps training sample.
              </p>
            ) : (
              <div className="runs-list">
                {recentRuns.map((run) => {
                  const runGov = run.generationMetrics?.governance as
                    | RunGovernanceProvenance
                    | undefined;
                  return (
                    <button
                      key={run.id}
                      type="button"
                      className="run-row"
                      onClick={() => navigate(`/editor/${run.id}`)}
                    >
                      <strong>{run.title}</strong>
                      <div className="run-meta">
                        <span>{run.engine}</span>
                        {run.retrievedTemplateId && <span>tmpl #{run.retrievedTemplateId}</span>}
                        {runGov?.fallback_triggered ? (
                          <span className="gov-fallback-badge" title={runGov.fallback_reason || ""}>
                            drift fallback
                          </span>
                        ) : (
                          runGov?.governed && (
                            <span className="gov-run-badge">
                              {runGov.compliance_status === "compliant" ? "governed" : runGov.lifecycle_status}
                            </span>
                          )
                        )}
                        {run.wasEdited && <span className="edited-badge">edited</span>}
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </aside>
      </main>
    </div>
  );
}
