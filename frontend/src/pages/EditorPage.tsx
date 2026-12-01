import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  Download,
  FileDown,
  Grid2X2,
  Layers,
  Loader2,
  Minus,
  Plus,
  Redo2,
  RefreshCw,
  Save,
  ShieldCheck,
  Sliders,
  Star,
  Undo2,
  X,
} from "lucide-react";
import { EditorProperties, EditorSidebar } from "../components/editor/EditorPanels";
import PosterCanvas from "../components/editor/PosterCanvas";
import { RegenerateModal } from "../components/editor/RegenerateModal";
import { postersService } from "../services/posters";
import { useDraftStore } from "../stores/draftStore";
import { useEditorStore } from "../stores/editorStore";
import type { GenerationRun, PosterElement, RunGovernanceProvenance } from "../types";

type MobileDrawerTab = null | "add" | "layers" | "inspect";

export default function EditorPage() {
  const { runId = "" } = useParams();
  const navigate = useNavigate();

  const run = useEditorStore((state) => state.run);
  const document = useEditorStore((state) => state.document);
  const selectedId = useEditorStore((state) => state.selectedId);
  const zoom = useEditorStore((state) => state.zoom);
  const undoStack = useEditorStore((state) => state.undoStack);
  const redoStack = useEditorStore((state) => state.redoStack);
  const showGrid = useEditorStore((state) => state.showGrid);
  const snapToGrid = useEditorStore((state) => state.snapToGrid);
  const stageExporter = useEditorStore((state) => state.stageExporter);
  const setRun = useEditorStore((state) => state.setRun);
  const setRunMeta = useEditorStore((state) => state.setRunMeta);
  const setZoom = useEditorStore((state) => state.setZoom);
  const undo = useEditorStore((state) => state.undo);
  const redo = useEditorStore((state) => state.redo);

  const syncFromDocument = useDraftStore((state) => state.syncFromDocument);

  const [loading, setLoading] = useState(() =>
    Boolean(runId && (useEditorStore.getState().run?.id !== runId || !useEditorStore.getState().document))
  );
  const [error, setError] = useState("");
  const [saveLabel, setSaveLabel] = useState("Synced");
  const [exportingPdf, setExportingPdf] = useState(false);
  const [regenOpen, setRegenOpen] = useState(false);
  const [syncedAddedCount, setSyncedAddedCount] = useState(0);
  const [mobileDrawer, setMobileDrawer] = useState<MobileDrawerTab>(null);

  const canvasViewportRef = useRef<HTMLDivElement>(null);
  const copyBuffer = useRef<PosterElement | null>(null);
  const loadedRunId = useRef(
    runId && useEditorStore.getState().run?.id === runId && useEditorStore.getState().document
      ? runId
      : ""
  );
  const didFitForRun = useRef("");
  const lastSavedDocument = useRef("");

  useEffect(() => {
    if (!runId) return;
    const state = useEditorStore.getState();
    if (state.run?.id === runId && state.document) {
      loadedRunId.current = runId;
      lastSavedDocument.current = JSON.stringify(state.document);
      return;
    }
    let active = true;
    void postersService
      .getRun(runId)
      .then((fetched) => {
        if (!active) return;
        setRun(fetched);
        loadedRunId.current = runId;
        lastSavedDocument.current = JSON.stringify(fetched.poster);
        setLoading(false);
      })
      .catch((loadError: unknown) => {
        if (!active) return;
        setError(loadError instanceof Error ? loadError.message : "Could not load poster run.");
        setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [runId, setRun]);

  const saveEdits = useCallback(async () => {
    if (!document || !runId || loadedRunId.current !== runId) return;
    try {
      setSaveLabel("Saving…");
      const updated = await postersService.updateRun(runId, { editedLayout: document });
      setRunMeta(updated);
      lastSavedDocument.current = JSON.stringify(document);
      setSaveLabel("Saved");
    } catch (saveError) {
      setSaveLabel("Save failed");
      setError(saveError instanceof Error ? saveError.message : "Could not save edits.");
    }
  }, [document, runId, setRunMeta]);

  useEffect(() => {
    if (loading || !document || !runId || loadedRunId.current !== runId) return;
    if (JSON.stringify(document) === lastSavedDocument.current) return;
    setSaveLabel("Unsaved");
    const timeout = window.setTimeout(() => {
      void saveEdits();
    }, 800);
    return () => window.clearTimeout(timeout);
  }, [document, loading, runId, saveEdits]);

  useEffect(() => {
    function handleKeys(event: KeyboardEvent) {
      const target = event.target as HTMLElement;
      const editing =
        ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName) || target.isContentEditable;
      if (editing) return;
      const command = event.ctrlKey || event.metaKey;
      if (command && event.key.toLowerCase() === "z") {
        event.preventDefault();
        if (event.shiftKey) useEditorStore.getState().redo();
        else useEditorStore.getState().undo();
      } else if (command && event.key.toLowerCase() === "y") {
        event.preventDefault();
        useEditorStore.getState().redo();
      } else if (command && event.key.toLowerCase() === "d" && selectedId) {
        event.preventDefault();
        useEditorStore.getState().duplicateElement(selectedId);
      } else if (command && event.key.toLowerCase() === "c" && selectedId && document) {
        const element = document.elements.find((item) => item.id === selectedId);
        if (element) copyBuffer.current = structuredClone(element);
      } else if (command && event.key.toLowerCase() === "v" && copyBuffer.current) {
        event.preventDefault();
        const element = copyBuffer.current;
        useEditorStore.getState().addElement({
          ...element,
          id: crypto.randomUUID(),
          sourceBlockId: undefined,
          name: `${element.name} copy`,
          x: element.x + 18,
          y: element.y + 18,
          locked: false,
        });
      } else if ((event.key === "Delete" || event.key === "Backspace") && selectedId) {
        useEditorStore.getState().removeElement(selectedId);
      } else if (
        selectedId &&
        document &&
        ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(event.key)
      ) {
        const element = document.elements.find((item) => item.id === selectedId);
        if (!element || element.locked) return;
        event.preventDefault();
        const step = event.shiftKey ? 10 : 1;
        const dx = event.key === "ArrowLeft" ? -step : event.key === "ArrowRight" ? step : 0;
        const dy = event.key === "ArrowUp" ? -step : event.key === "ArrowDown" ? step : 0;
        useEditorStore.getState().updateElement(selectedId, {
          x: element.x + dx,
          y: element.y + dy,
        });
      }
    }
    window.addEventListener("keydown", handleKeys);
    return () => window.removeEventListener("keydown", handleKeys);
  }, [document, selectedId]);

  const fitToScreen = useCallback(() => {
    if (!document || !canvasViewportRef.current) return;
    const { clientWidth, clientHeight } = canvasViewportRef.current;
    const pad = window.innerWidth <= 900 ? 24 : 56;
    const fitZoom = Math.min(
      1.1,
      Math.max(0.2, (clientWidth - pad) / document.width),
      Math.max(0.2, (clientHeight - pad) / document.height)
    );
    setZoom(fitZoom);
  }, [document, setZoom]);

  useEffect(() => {
    if (loading || !document || didFitForRun.current === (runId || "local")) return;
    const frame = window.requestAnimationFrame(() => {
      fitToScreen();
      didFitForRun.current = runId || "local";
    });
    return () => window.cancelAnimationFrame(frame);
  }, [document, fitToScreen, loading, runId]);

  function handleBackToInputs() {
    if (document) {
      syncFromDocument(document);
    }
    navigate("/");
  }

  function handleOpenRegenerate() {
    if (document) {
      const added = syncFromDocument(document);
      setSyncedAddedCount(added);
    } else {
      setSyncedAddedCount(0);
    }
    setMobileDrawer(null);
    setRegenOpen(true);
  }

  function handleRegenerated(newRun: GenerationRun) {
    setRun(newRun);
    loadedRunId.current = newRun.id;
    lastSavedDocument.current = JSON.stringify(newRun.poster);
    didFitForRun.current = "";
    setSaveLabel("Synced");
    navigate(`/editor/${newRun.id}`, { replace: true });
  }

  function getSafeSlug() {
    return (
      (document?.title || "infographix")
        .replace(/[^a-z0-9]+/gi, "-")
        .replace(/^-|-$/g, "")
        .toLowerCase() || "infographix"
    );
  }

  async function handleDownloadPng() {
    if (!document || !stageExporter) return;
    const dataUrl = stageExporter();
    if (!dataUrl) {
      setError("Canvas is not ready for export yet.");
      return;
    }
    postersService.downloadDataUrl(dataUrl, `${getSafeSlug()}-poster.png`);
    if (runId) {
      void postersService.updateRun(runId, { exportedFormat: "png" }).catch(() => {});
    }
  }

  async function handleDownloadPdf() {
    if (!document || !stageExporter) return;
    const dataUrl = stageExporter();
    if (!dataUrl) {
      setError("Canvas is not ready for export yet.");
      return;
    }
    setExportingPdf(true);
    try {
      const pdfBlob = await postersService.exportPdf({
        title: document.title,
        width: document.width,
        height: document.height,
        imageDataUrl: dataUrl,
        runId: runId || undefined,
      });
      postersService.downloadBlob(pdfBlob, `${getSafeSlug()}-poster.pdf`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not export PDF.");
    } finally {
      setExportingPdf(false);
    }
  }

  async function handleRate(rating: number) {
    if (!runId) return;
    try {
      const updated = await postersService.updateRun(runId, { feedbackRating: rating });
      setRunMeta(updated);
    } catch {
      /* non-fatal */
    }
  }

  const toggleMobileDrawer = (tab: Exclude<MobileDrawerTab, null>) => {
    setMobileDrawer((prev) => (prev === tab ? null : tab));
  };

  return (
    <div className="editor-page">
      <header className="editor-topbar">
        <button
          className="editor-back"
          onClick={handleBackToInputs}
          title="Back to poster inputs (syncs edits & added elements)"
          aria-label="Back to poster input"
        >
          <ArrowLeft size={16} />
        </button>

        <div className="editor-document-name">
          <span className="editor-brand-mark">i</span>
          <input
            aria-label="Poster title"
            value={document?.title || run?.title || "Poster"}
            onChange={(event) =>
              useEditorStore.getState().updatePoster({ title: event.target.value })
            }
          />
        </div>

        <span className={`save-state ${saveLabel === "Save failed" ? "save-error" : ""}`}>
          <span />
          {saveLabel}
        </span>

        {run && (() => {
          const runGov = run.generationMetrics?.governance as RunGovernanceProvenance | undefined;
          const isFallback = Boolean(runGov?.fallback_triggered);
          const isGoverned = Boolean(runGov?.governed);
          const tooltipParts = [
            `Engine: ${run.engine} (${run.modelName} v${run.modelVersion})`,
            isGoverned
              ? `Governance: ${runGov?.lifecycle_status} • ${runGov?.compliance_status} (drift: ${runGov?.drift_status || "unknown"})`
              : "Governance: policy guard active",
            runGov?.dataset_version ? `Dataset: ${runGov.dataset_version}` : "",
            runGov?.fallback_reason || "",
          ].filter(Boolean);
          return (
            <span
              className={`editor-gov-pill ${isFallback ? "is-fallback" : isGoverned ? "is-governed" : ""}`}
              title={tooltipParts.join(" | ")}
            >
              {isFallback ? <AlertTriangle size={12} /> : <ShieldCheck size={12} />}
              <span>
                {run.engine} v{run.modelVersion}
                {isFallback
                  ? " • Drift Fallback"
                  : isGoverned
                    ? ` • ${runGov?.compliance_status === "compliant" ? "Compliant" : runGov?.lifecycle_status}`
                    : ""}
              </span>
            </span>
          );
        })()}

        <div className="editor-top-actions">
          <button
            className="icon-tool-btn"
            title="Undo (Ctrl+Z)"
            onClick={undo}
            disabled={!undoStack.length}
          >
            <Undo2 size={16} />
          </button>
          <button
            className="icon-tool-btn"
            title="Redo (Ctrl+Y)"
            onClick={redo}
            disabled={!redoStack.length}
          >
            <Redo2 size={16} />
          </button>
          <button
            className="preview-button regen-button"
            onClick={handleOpenRegenerate}
            title="Modify content or size and regenerate layout"
          >
            <RefreshCw size={14} /> <span className="btn-label">Regenerate</span>
          </button>
          {runId && (
            <button
              className="preview-button desktop-only-btn"
              onClick={() => void saveEdits()}
              title="Save edits"
            >
              <Save size={14} /> <span className="btn-label">Save</span>
            </button>
          )}
          <button
            className="preview-button"
            onClick={() => void handleDownloadPng()}
            title="Download PNG"
          >
            <Download size={14} /> <span className="btn-label">PNG</span>
          </button>
          <button
            className="editor-save-button"
            onClick={() => void handleDownloadPdf()}
            disabled={exportingPdf}
            title="Download PDF"
          >
            {exportingPdf ? <Loader2 size={14} className="spin" /> : <FileDown size={14} />}{" "}
            <span className="btn-label">PDF</span>
          </button>
        </div>
      </header>

      <div className="editor-toolbar">
        <div className="toolbar-left">
          <button
            className={showGrid ? "toolbar-option active" : "toolbar-option"}
            onClick={() => useEditorStore.getState().toggleGrid()}
          >
            <Grid2X2 size={14} /> <span>Grid</span>
          </button>
          <button
            className={snapToGrid ? "toolbar-option active" : "toolbar-option"}
            onClick={() => useEditorStore.getState().toggleSnap()}
          >
            <span className="snap-icon">⌗</span> <span>Snap</span>
          </button>
          {document && (
            <span className="canvas-dim-badge">
              {document.width}×{document.height}
            </span>
          )}
          {runId && (
            <div className="rating-strip desktop-only-flex" title="Rate layout quality">
              <span className="toolbar-separator" />
              <span>Rate:</span>
              {[1, 2, 3, 4, 5].map((star) => (
                <button
                  key={star}
                  type="button"
                  className={(run?.feedbackRating || 0) >= star ? "star-btn active" : "star-btn"}
                  onClick={() => void handleRate(star)}
                >
                  <Star size={14} />
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="toolbar-zoom">
          <button title="Zoom out" onClick={() => setZoom(zoom - 0.15)}>
            <Minus size={14} />
          </button>
          <span>{Math.round(zoom * 100)}%</span>
          <button title="Zoom in" onClick={() => setZoom(zoom + 0.15)}>
            <Plus size={14} />
          </button>
          <button className="fit-button" onClick={fitToScreen}>
            Fit
          </button>
        </div>
      </div>

      {error && (
        <div className="editor-error" role="alert">
          {error}
          <button onClick={() => setError("")}>Dismiss</button>
        </div>
      )}

      <div className="editor-workspace">
        <div className="desktop-panel-slot">
          <EditorSidebar onError={setError} />
        </div>

        <main className="editor-canvas-area">
          <div className="canvas-viewport" ref={canvasViewportRef}>
            {loading ? (
              <div className="loading-state">Loading poster…</div>
            ) : document ? (
              <PosterCanvas />
            ) : (
              <div className="loading-state">
                No poster loaded.{" "}
                <button className="inline-link" onClick={handleBackToInputs}>
                  Create a poster
                </button>
              </div>
            )}
          </div>
          <div className="canvas-footer desktop-only-flex">
            <span>
              <span className="canvas-ready-dot" /> <Check size={13} /> {saveLabel}
            </span>
            <span>Double-click text to edit · Drag handles to wrap · Ctrl+Scroll to zoom</span>
          </div>
        </main>

        <div className="desktop-panel-slot">
          <EditorProperties onError={setError} />
        </div>
      </div>

      {/* Mobile Bottom Sheet Drawer */}
      {mobileDrawer && (
        <div className="mobile-sheet-backdrop" onClick={() => setMobileDrawer(null)}>
          <div className="mobile-sheet" onClick={(e) => e.stopPropagation()}>
            <div className="mobile-sheet-header">
              <span className="mobile-sheet-handle" />
              <div className="mobile-sheet-title-row">
                <strong>
                  {mobileDrawer === "add"
                    ? "Add Elements"
                    : mobileDrawer === "layers"
                    ? "Layers"
                    : selectedId
                    ? "Edit Selected Element"
                    : "Canvas Settings"}
                </strong>
                <button
                  type="button"
                  className="icon-close-btn"
                  onClick={() => setMobileDrawer(null)}
                  aria-label="Close panel"
                >
                  <X size={16} />
                </button>
              </div>
            </div>
            <div className="mobile-sheet-body">
              {mobileDrawer === "add" && (
                <EditorSidebar
                  key="mobile-add"
                  initialTab="elements"
                  onError={setError}
                  onElementAdded={() => setMobileDrawer("inspect")}
                />
              )}
              {mobileDrawer === "layers" && (
                <EditorSidebar key="mobile-layers" initialTab="layers" onError={setError} />
              )}
              {mobileDrawer === "inspect" && <EditorProperties onError={setError} />}
            </div>
          </div>
        </div>
      )}

      {/* Mobile Bottom Navigation Bar */}
      <nav className="mobile-bottom-nav" aria-label="Editor tools">
        <button
          type="button"
          className={mobileDrawer === "add" ? "mobile-nav-btn active" : "mobile-nav-btn"}
          onClick={() => toggleMobileDrawer("add")}
        >
          <Plus size={18} />
          <span>Add</span>
        </button>
        <button
          type="button"
          className={mobileDrawer === "layers" ? "mobile-nav-btn active" : "mobile-nav-btn"}
          onClick={() => toggleMobileDrawer("layers")}
        >
          <Layers size={18} />
          <span>Layers</span>
        </button>
        <button
          type="button"
          className={mobileDrawer === "inspect" ? "mobile-nav-btn active" : "mobile-nav-btn"}
          onClick={() => toggleMobileDrawer("inspect")}
        >
          <Sliders size={18} />
          <span>Inspect</span>
          {selectedId && <i className="nav-selection-dot" />}
        </button>
        <button type="button" className="mobile-nav-btn" onClick={handleOpenRegenerate}>
          <RefreshCw size={18} />
          <span>Regen</span>
        </button>
      </nav>

      <RegenerateModal
        open={regenOpen}
        syncedAddedCount={syncedAddedCount}
        onClose={() => setRegenOpen(false)}
        onRegenerated={handleRegenerated}
      />
    </div>
  );
}
