import { useState } from "react";
import {
  Cpu,
  FileImage,
  FlaskConical,
  Loader2,
  Plus,
  RefreshCw,
  Table2,
  Trash2,
  X,
} from "lucide-react";
import { POSTER_SIZE_PRESETS } from "../../constants/posterPresets";
import { postersService } from "../../services/posters";
import { useDraftStore } from "../../stores/draftStore";
import type { GenerationRun } from "../../types";

interface RegenerateModalProps {
  open: boolean;
  syncedAddedCount: number;
  onClose: () => void;
  onRegenerated: (run: GenerationRun) => void;
}

export function RegenerateModal({
  open,
  syncedAddedCount,
  onClose,
  onRegenerated,
}: RegenerateModalProps) {
  const title = useDraftStore((s) => s.title);
  const authors = useDraftStore((s) => s.authors);
  const affiliations = useDraftStore((s) => s.affiliations);
  const presetId = useDraftStore((s) => s.presetId);
  const canvasWidth = useDraftStore((s) => s.canvasWidth);
  const canvasHeight = useDraftStore((s) => s.canvasHeight);
  const preferredColumns = useDraftStore((s) => s.preferredColumns);
  const engine = useDraftStore((s) => s.engine);
  const blocks = useDraftStore((s) => s.blocks);
  const setField = useDraftStore((s) => s.setField);
  const selectPreset = useDraftStore((s) => s.selectPreset);
  const setCustomSize = useDraftStore((s) => s.setCustomSize);
  const updateBlock = useDraftStore((s) => s.updateBlock);
  const addBlock = useDraftStore((s) => s.addBlock);
  const removeBlock = useDraftStore((s) => s.removeBlock);
  const toGenerateRequest = useDraftStore((s) => s.toGenerateRequest);

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  if (!open) return null;

  async function handleSubmit() {
    if (!title.trim()) {
      setError("Please enter a poster title.");
      return;
    }
    setError("");
    setSubmitting(true);
    try {
      const run = await postersService.generate(toGenerateRequest());
      onRegenerated(run);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not regenerate poster layout.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="modal-backdrop" onMouseDown={onClose}>
      <div
        className="regenerate-modal"
        role="dialog"
        aria-modal="true"
        aria-label="Modify & Regenerate Layout"
        onMouseDown={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <div>
            <h2>Modify &amp; Regenerate Layout</h2>
            <p>
              Tweak your poster content, engine, or size and ask the AI model for a fresh layout.
              {syncedAddedCount > 0 && (
                <span className="sync-pill">
                  +{syncedAddedCount} added canvas element{syncedAddedCount > 1 ? "s" : ""} synced
                </span>
              )}
            </p>
          </div>
          <button className="icon-close-btn" onClick={onClose} aria-label="Close">
            <X size={18} />
          </button>
        </div>

        <div className="modal-body">
          <div className="modal-grid">
            <label className="create-label">
              <span>Poster title</span>
              <input
                value={title}
                onChange={(e) => setField({ title: e.target.value })}
                placeholder="Poster title"
              />
            </label>
            <div className="create-two-col">
              <label className="create-label">
                <span>Authors</span>
                <input
                  value={authors}
                  onChange={(e) => setField({ authors: e.target.value })}
                  placeholder="Authors"
                />
              </label>
              <label className="create-label">
                <span>Affiliations</span>
                <input
                  value={affiliations}
                  onChange={(e) => setField({ affiliations: e.target.value })}
                  placeholder="Affiliations"
                />
              </label>
            </div>

            <div className="create-two-col">
              <div className="create-label">
                <span>Model engine</span>
                <div className="pill-toggle-row">
                  <button
                    type="button"
                    className={engine === "neural" ? "pill-toggle active" : "pill-toggle"}
                    onClick={() => setField({ engine: "neural" })}
                  >
                    <Cpu size={13} /> Neural + Refiner
                  </button>
                  <button
                    type="button"
                    className={engine === "adaptation" ? "pill-toggle active" : "pill-toggle"}
                    onClick={() => setField({ engine: "adaptation" })}
                  >
                    <FlaskConical size={13} /> Retrieval + HiGHS
                  </button>
                </div>
              </div>

              <div className="create-label">
                <span>Columns</span>
                <div className="pill-toggle-row">
                  {[null, 2, 3, 4].map((col) => (
                    <button
                      key={String(col)}
                      type="button"
                      className={preferredColumns === col ? "pill-toggle active" : "pill-toggle"}
                      onClick={() => setField({ preferredColumns: col })}
                    >
                      {col === null ? "Auto" : `${col}`}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div className="create-two-col">
              <label className="create-label">
                <span>Poster size preset</span>
                <select
                  className="modal-select"
                  value={presetId}
                  onChange={(e) => selectPreset(e.target.value)}
                >
                  {POSTER_SIZE_PRESETS.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label} ({p.width}×{p.height})
                    </option>
                  ))}
                  <option value="custom">Custom size…</option>
                </select>
              </label>

              <div className="create-two-col">
                <label className="create-label">
                  <span>Width (px)</span>
                  <input
                    type="number"
                    min={400}
                    max={4000}
                    value={canvasWidth}
                    onChange={(e) => setCustomSize(Number(e.target.value), canvasHeight)}
                  />
                </label>
                <label className="create-label">
                  <span>Height (px)</span>
                  <input
                    type="number"
                    min={400}
                    max={4000}
                    value={canvasHeight}
                    onChange={(e) => setCustomSize(canvasWidth, Number(e.target.value))}
                  />
                </label>
              </div>
            </div>

            <div className="modal-blocks-header">
              <span>Content blocks ({blocks.length})</span>
              <div className="modal-add-btns">
                <button type="button" onClick={() => addBlock("section")}>
                  <Plus size={12} /> Section
                </button>
                <button type="button" onClick={() => addBlock("figure")}>
                  <FileImage size={12} /> Figure
                </button>
                <button type="button" onClick={() => addBlock("table")}>
                  <Table2 size={12} /> Table
                </button>
              </div>
            </div>

            <div className="modal-blocks-list">
              {blocks.map((blk) => (
                <div key={blk.id} className="modal-block-card">
                  <div className="block-type-row">
                    <span className="block-type-pill">{blk.type.toUpperCase()}</span>
                    <input
                      className="section-title-input"
                      value={blk.heading || ""}
                      onChange={(e) => updateBlock(blk.id, { heading: e.target.value })}
                      placeholder="Heading / label"
                    />
                    <button
                      type="button"
                      className="modal-block-del"
                      title="Remove block"
                      onClick={() => removeBlock(blk.id)}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                  {(blk.type === "section" || blk.type === "text" || blk.type === "list") && (
                    <textarea
                      rows={2}
                      value={blk.text || ""}
                      onChange={(e) => updateBlock(blk.id, { text: e.target.value })}
                      placeholder="Section content…"
                    />
                  )}
                  {(blk.type === "figure" || blk.type === "table") && (
                    <input
                      className="caption-input"
                      value={blk.caption || ""}
                      onChange={(e) => updateBlock(blk.id, { caption: e.target.value })}
                      placeholder="Caption (optional)"
                    />
                  )}
                </div>
              ))}
            </div>
          </div>

          {error && (
            <div className="form-alert error-alert" role="alert" style={{ marginTop: 12 }}>
              {error}
            </div>
          )}
        </div>

        <div className="modal-footer">
          <button type="button" className="secondary-button" onClick={onClose} disabled={submitting}>
            Cancel
          </button>
          <button
            type="button"
            className="primary-button"
            onClick={() => void handleSubmit()}
            disabled={submitting}
          >
            {submitting ? (
              <>
                <Loader2 size={15} className="spin" /> Regenerating…
              </>
            ) : (
              <>
                <RefreshCw size={15} /> Regenerate Layout
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
