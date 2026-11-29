import { useRef, useState, type ChangeEvent } from "react";
import {
  AlignCenter,
  AlignHorizontalJustifyCenter,
  AlignHorizontalJustifyEnd,
  AlignHorizontalJustifyStart,
  AlignLeft,
  AlignRight,
  AlignVerticalJustifyCenter,
  AlignVerticalJustifyEnd,
  AlignVerticalJustifyStart,
  ArrowDown,
  ArrowUp,
  Bold,
  Circle,
  Copy,
  Eye,
  EyeOff,
  FolderOpen,
  FolderPlus,
  ImagePlus,
  Italic,
  Layers,
  Lock,
  LockKeyholeOpen,
  Minus,
  Plus,
  RectangleHorizontal,
  Sliders,
  Trash2,
  Type,
  Underline,
} from "lucide-react";
import { matchPresetId, POSTER_SIZE_PRESETS } from "../../constants/posterPresets";
import { assetsService } from "../../services/assets";
import { useEditorStore } from "../../stores/editorStore";
import type { PosterElement } from "../../types";

function newText(
  name: string,
  text: string,
  fontSize: number,
  weight: "normal" | "bold" = "normal",
  canvasWidth = 1000
): PosterElement {
  return {
    id: crypto.randomUUID(),
    type: "text",
    name,
    text,
    x: Math.round(canvasWidth * 0.08),
    y: 180,
    width: Math.max(240, Math.round(canvasWidth * 0.34)),
    height: Math.round(fontSize * 3),
    rotation: 0,
    layer: 0,
    visible: true,
    locked: false,
    fill: "#1e293b",
    fontFamily: "Arial",
    fontSize,
    fontWeight: weight,
    align: "left",
    lineHeight: 1.35,
  };
}

const ACCENT_PRESETS = [
  ["Indigo", "#3458e8"],
  ["Violet", "#7048db"],
  ["Teal", "#087f9b"],
  ["Emerald", "#14866d"],
  ["Crimson", "#be123c"],
  ["Slate", "#334155"],
];

export function EditorSidebar({
  onError,
  initialTab = "elements",
  onElementAdded,
}: {
  onError: (message: string) => void;
  initialTab?: "elements" | "layers";
  onElementAdded?: () => void;
}) {
  const imageInput = useRef<HTMLInputElement>(null);
  const [activeTab, setActiveTab] = useState<"elements" | "layers">(initialTab);
  const addElement = useEditorStore((state) => state.addElement);
  const updatePoster = useEditorStore((state) => state.updatePoster);
  const document = useEditorStore((state) => state.document);
  const selectedId = useEditorStore((state) => state.selectedId);

  function handleAdd(el: PosterElement) {
    addElement(el);
    onElementAdded?.();
  }

  async function addImage(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    try {
      const { dataUrl, width, height } = await assetsService.readImageWithMetadata(file);
      const scale = Math.min(300 / width, 240 / height, 1);
      handleAdd({
        id: crypto.randomUUID(),
        type: "image",
        name: file.name,
        src: dataUrl,
        x: 100,
        y: 180,
        width: width * scale,
        height: height * scale,
        rotation: 0,
        layer: 0,
        visible: true,
        locked: false,
        opacity: 1,
        imageFit: "contain",
      });
    } catch (error) {
      onError(error instanceof Error ? error.message : "Could not add this image.");
    } finally {
      event.target.value = "";
    }
  }

  return (
    <aside className="editor-sidebar">
      <div className="sidebar-tab-bar" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "elements"}
          className={activeTab === "elements" ? "sidebar-tab active" : "sidebar-tab"}
          onClick={() => setActiveTab("elements")}
        >
          <Plus size={14} /> Add
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "layers"}
          className={activeTab === "layers" ? "sidebar-tab active" : "sidebar-tab"}
          onClick={() => setActiveTab("layers")}
        >
          <Layers size={14} /> Layers
          <span className="tab-count">{document?.elements.length || 0}</span>
        </button>
      </div>

      <div className="sidebar-scroll">
        {activeTab === "elements" ? (
          <>
            <div className="editor-sidebar-section">
              <span className="sidebar-label">ADD ELEMENT</span>
              <div className="editor-tool-grid">
                <button
                  onClick={() =>
                    handleAdd(
                      newText(
                        "Text",
                        "Double-click to edit this text block. Drag side handles to wrap.",
                        14,
                        "normal",
                        document?.width || 1000
                      )
                    )
                  }
                >
                  <Type size={18} /> Text
                </button>
                <button
                  onClick={() =>
                    handleAdd(
                      newText("Heading", "SECTION HEADING", 18, "bold", document?.width || 1000)
                    )
                  }
                >
                  <Bold size={17} /> Heading
                </button>
                <button onClick={() => imageInput.current?.click()}>
                  <ImagePlus size={18} /> Image
                </button>
                <button
                  onClick={() =>
                    handleAdd({
                      id: crypto.randomUUID(),
                      type: "rect",
                      name: "Card",
                      x: 120,
                      y: 160,
                      width: 200,
                      height: 120,
                      rotation: 0,
                      layer: 0,
                      visible: true,
                      locked: false,
                      fill: "#eef2ff",
                      stroke: "#3458e8",
                      strokeWidth: 2,
                      opacity: 1,
                    })
                  }
                >
                  <RectangleHorizontal size={18} /> Box
                </button>
                <button
                  onClick={() =>
                    handleAdd({
                      id: crypto.randomUUID(),
                      type: "circle",
                      name: "Circle",
                      x: 150,
                      y: 180,
                      width: 110,
                      height: 110,
                      rotation: 0,
                      layer: 0,
                      visible: true,
                      locked: false,
                      fill: "#ede9fe",
                      stroke: "#7048db",
                      strokeWidth: 2,
                      opacity: 1,
                    })
                  }
                >
                  <Circle size={18} /> Circle
                </button>
                <button
                  onClick={() =>
                    handleAdd({
                      id: crypto.randomUUID(),
                      type: "line",
                      name: "Line",
                      x: 100,
                      y: 200,
                      width: 180,
                      height: 0,
                      rotation: 0,
                      layer: 0,
                      visible: true,
                      locked: false,
                      fill: "#3458e8",
                      stroke: "#3458e8",
                      strokeWidth: 4,
                      points: [0, 0, 180, 0],
                    })
                  }
                >
                  <Minus size={18} /> Line
                </button>
                <button
                  onClick={() =>
                    handleAdd({
                      id: crypto.randomUUID(),
                      type: "arrow",
                      name: "Arrow",
                      x: 100,
                      y: 230,
                      width: 180,
                      height: 0,
                      rotation: 0,
                      layer: 0,
                      visible: true,
                      locked: false,
                      fill: "#3458e8",
                      stroke: "#3458e8",
                      strokeWidth: 4,
                      points: [0, 0, 180, 0],
                    })
                  }
                >
                  <ArrowUp size={18} /> Arrow
                </button>
              </div>
              <input
                ref={imageInput}
                className="visually-hidden"
                type="file"
                accept="image/*"
                onChange={(event) => void addImage(event)}
              />
            </div>

            <div className="editor-sidebar-section">
              <span className="sidebar-label">HEADER ACCENT</span>
              <div className="accent-swatch-grid">
                {ACCENT_PRESETS.map(([name, color]) => (
                  <button
                    key={color}
                    type="button"
                    title={name}
                    className={
                      document?.accentColor === color
                        ? "accent-chip active"
                        : "accent-chip"
                    }
                    onClick={() => {
                      updatePoster({ accentColor: color });
                      const header = document?.elements.find(
                        (element) => element.name === "Header background"
                      );
                      if (header) {
                        useEditorStore.getState().updateElement(header.id, { fill: color });
                      }
                    }}
                  >
                    <span style={{ background: color }} />
                    <span>{name}</span>
                  </button>
                ))}
              </div>
            </div>
          </>
        ) : (
          <div className="editor-sidebar-section">
            <span className="sidebar-label">
              LAYERS <small>{document?.elements.length || 0}</small>
            </span>
            <div className="layers-list">
              {[...(document?.elements || [])]
                .sort((a, b) => b.layer - a.layer)
                .map((element) => (
                  <div
                    key={element.id}
                    className={`layer-row ${selectedId === element.id ? "selected" : ""}`}
                  >
                    <button
                      className="layer-name"
                      onClick={(event) =>
                        useEditorStore.getState().select(element.id, event.shiftKey)
                      }
                    >
                      <span className={`layer-type-badge type-${element.type}`}>
                        {element.type[0].toUpperCase()}
                      </span>
                      <span className="layer-name-text">{element.name}</span>
                    </button>
                    <button
                      title={element.visible ? "Hide layer" : "Show layer"}
                      onClick={() =>
                        useEditorStore
                          .getState()
                          .setElementVisibility(element.id, !element.visible)
                      }
                    >
                      {element.visible ? <Eye size={14} /> : <EyeOff size={14} />}
                    </button>
                    <button
                      title={element.locked ? "Unlock layer" : "Lock layer"}
                      onClick={() =>
                        useEditorStore
                          .getState()
                          .setElementLock(element.id, !element.locked)
                      }
                    >
                      {element.locked ? <Lock size={14} /> : <LockKeyholeOpen size={14} />}
                    </button>
                  </div>
                ))}
            </div>
          </div>
        )}
      </div>
    </aside>
  );
}

export function EditorProperties({ onError }: { onError: (message: string) => void }) {
  const document = useEditorStore((state) => state.document);
  const selectedId = useEditorStore((state) => state.selectedId);
  const selectedIds = useEditorStore((state) => state.selectedIds);
  const updateElement = useEditorStore((state) => state.updateElement);
  const removeElement = useEditorStore((state) => state.removeElement);
  const duplicateElement = useEditorStore((state) => state.duplicateElement);
  const reorderElement = useEditorStore((state) => state.reorderElement);
  const groupSelected = useEditorStore((state) => state.groupSelected);
  const ungroupSelected = useEditorStore((state) => state.ungroupSelected);
  const setElementLock = useEditorStore((state) => state.setElementLock);
  const element = document?.elements.find((item) => item.id === selectedId);
  const change = (update: Partial<PosterElement>) => {
    if (element) updateElement(element.id, update);
  };
  const numberField = (
    label: string,
    key: "x" | "y" | "width" | "height" | "rotation",
    min = 0
  ) => (
    <label className="property-field">
      <span>{label}</span>
      <input
        type="number"
        value={Math.round(element?.[key] ?? 0)}
        min={min}
        onChange={(event) => change({ [key]: Number(event.target.value) })}
      />
    </label>
  );
  const imageInput = useRef<HTMLInputElement>(null);

  async function replaceImage(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file || !element) return;
    try {
      const dataUrl = await assetsService.readImage(file);
      change({ src: dataUrl, name: file.name, assetId: crypto.randomUUID() });
    } catch (error) {
      onError(error instanceof Error ? error.message : "Could not replace the image.");
    } finally {
      event.target.value = "";
    }
  }

  if (selectedIds.length > 1) {
    const grouped = Boolean(
      document?.elements.find((item) => item.id === selectedIds[0])?.groupId
    );
    return (
      <aside className="editor-properties">
        <div className="editor-panel-title">
          <strong>Group selection</strong>
          <small>{selectedIds.length} elements selected</small>
        </div>
        <div className="group-selection-panel">
          <span className="group-selection-icon">
            <FolderPlus size={19} />
          </span>
          <strong>{grouped ? "These elements are grouped" : "Multiple elements"}</strong>
          <p>Shift-click canvas elements to add or remove them from this selection.</p>
          {grouped ? (
            <button className="secondary-button full-width" onClick={ungroupSelected}>
              <FolderOpen size={15} /> Ungroup elements
            </button>
          ) : (
            <button className="primary-button full-width" onClick={groupSelected}>
              <FolderPlus size={15} /> Group elements
            </button>
          )}
        </div>
      </aside>
    );
  }

  if (element?.locked) {
    return (
      <aside className="editor-properties">
        <div className="editor-panel-title">
          <strong>Locked element</strong>
          <small>{element.name}</small>
        </div>
        <div className="group-selection-panel">
          <span className="group-selection-icon">
            <Lock size={19} />
          </span>
          <strong>This layer is locked</strong>
          <p>Unlock it to move or edit its properties.</p>
          <button
            className="secondary-button full-width"
            onClick={() => setElementLock(element.id, false)}
          >
            <LockKeyholeOpen size={15} /> Unlock layer
          </button>
        </div>
      </aside>
    );
  }

  if (!element) {
    return (
      <aside className="editor-properties">
        <div className="editor-panel-title">
          <strong>Canvas Settings</strong>
          <small>Tap any element to inspect</small>
        </div>
        <div className="properties-scroll">
          <div className="canvas-settings">
            <span className="sidebar-label">APPEARANCE</span>
            <label className="property-field">
              <span>Background</span>
              <input
                type="color"
                value={document?.background || "#ffffff"}
                onChange={(event) =>
                  useEditorStore.getState().updatePoster({ background: event.target.value })
                }
              />
            </label>
            <label className="property-field stacked-field" style={{ marginTop: 12 }}>
              <span>Poster title</span>
              <input
                style={{ width: "100%" }}
                value={document?.title || ""}
                onChange={(event) =>
                  useEditorStore.getState().updatePoster({ title: event.target.value })
                }
              />
            </label>
          </div>

          {document && (
            <div className="canvas-settings" style={{ borderTop: "1px solid #eff1f5" }}>
              <span className="sidebar-label">DIMENSIONS</span>
              <label className="property-field stacked-field">
                <span>Size preset</span>
                <select
                  style={{ width: "100%" }}
                  value={matchPresetId(document.width, document.height)}
                  onChange={(event) => {
                    const preset = POSTER_SIZE_PRESETS.find((p) => p.id === event.target.value);
                    if (preset) {
                      useEditorStore.getState().updatePoster({
                        width: preset.width,
                        height: preset.height,
                        orientation: preset.orientation,
                      });
                    }
                  }}
                >
                  {POSTER_SIZE_PRESETS.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label} ({p.width}×{p.height})
                    </option>
                  ))}
                  <option value="custom">Custom ({document.width}×{document.height})</option>
                </select>
              </label>
              <div className="property-grid" style={{ marginTop: 12 }}>
                <label className="property-field">
                  <span>Width (px)</span>
                  <input
                    type="number"
                    min={1}
                    max={3999}
                    step={1}
                    value={document.width}
                    onChange={(event) => {
                      const w = parseInt(event.target.value, 10);
                      if (!Number.isNaN(w) && w > 0 && w < 4000) {
                        useEditorStore.getState().updatePoster({
                          width: w,
                          orientation: w >= document.height ? "landscape" : "portrait",
                        });
                      }
                    }}
                  />
                </label>
                <label className="property-field">
                  <span>Height (px)</span>
                  <input
                    type="number"
                    min={1}
                    max={3999}
                    step={1}
                    value={document.height}
                    onChange={(event) => {
                      const h = parseInt(event.target.value, 10);
                      if (!Number.isNaN(h) && h > 0 && h < 4000) {
                        useEditorStore.getState().updatePoster({
                          height: h,
                          orientation: document.width >= h ? "landscape" : "portrait",
                        });
                      }
                    }}
                  />
                </label>
              </div>
            </div>
          )}

          <div className="properties-empty compact-empty">
            <span>
              <Sliders size={18} />
            </span>
            <strong>Tip</strong>
            <p>
              Double-click any text box to edit inline, or drag its side handles to reflow wrapped
              lines.
            </p>
          </div>
        </div>
      </aside>
    );
  }

  return (
    <aside className="editor-properties">
      <div className="editor-panel-title property-title">
        <div style={{ minWidth: 0 }}>
          <strong className="truncate-text">{element.name}</strong>
          <small>{element.type.toUpperCase()} ELEMENT</small>
        </div>
        <div className="quick-action-strip">
          <button title="Duplicate (Ctrl+D)" onClick={() => duplicateElement(element.id)}>
            <Copy size={14} />
          </button>
          <button title="Bring forward" onClick={() => reorderElement(element.id, "up")}>
            <ArrowUp size={14} />
          </button>
          <button title="Send backward" onClick={() => reorderElement(element.id, "down")}>
            <ArrowDown size={14} />
          </button>
          <button title="Lock layer" onClick={() => setElementLock(element.id, true)}>
            <Lock size={14} />
          </button>
          <button
            className="danger-icon-btn"
            title="Delete element"
            onClick={() => removeElement(element.id)}
          >
            <Trash2 size={14} />
          </button>
        </div>
      </div>

      <div className="properties-scroll">
        {element.type === "text" && (
          <div className="property-group">
            <label className="property-field stacked-field">
              <span>Text content</span>
              <textarea
                rows={4}
                value={element.text || ""}
                onChange={(event) => change({ text: event.target.value })}
              />
            </label>
            <label className="property-field stacked-field">
              <span>Font family</span>
              <select
                style={{ width: "100%" }}
                value={element.fontFamily || "Arial"}
                onChange={(event) => change({ fontFamily: event.target.value })}
              >
                <option>Arial</option>
                <option>Inter</option>
                <option>Georgia</option>
                <option>Verdana</option>
                <option>Times New Roman</option>
              </select>
            </label>
            <div className="property-inline">
              <label className="property-field">
                <span>Size</span>
                <input
                  type="number"
                  min={8}
                  max={120}
                  value={Math.round(element.fontSize || 16)}
                  onChange={(event) => change({ fontSize: Number(event.target.value) })}
                />
              </label>
              <label className="property-field">
                <span>Color</span>
                <input
                  type="color"
                  value={element.fill || "#172033"}
                  onChange={(event) => change({ fill: event.target.value })}
                />
              </label>
            </div>
            <div className="property-format-row">
              <button
                className={element.fontWeight === "bold" ? "format-active" : ""}
                title="Bold"
                onClick={() =>
                  change({ fontWeight: element.fontWeight === "bold" ? "normal" : "bold" })
                }
              >
                <Bold size={16} />
              </button>
              <button
                className={element.fontStyle === "italic" ? "format-active" : ""}
                title="Italic"
                onClick={() =>
                  change({
                    fontStyle: element.fontStyle === "italic" ? "normal" : "italic",
                  })
                }
              >
                <Italic size={16} />
              </button>
              <button
                className={element.underline ? "format-active" : ""}
                title="Underline"
                onClick={() => change({ underline: !element.underline })}
              >
                <Underline size={16} />
              </button>
              <span className="format-divider" />
              <button
                className={element.align === "left" || !element.align ? "format-active" : ""}
                title="Align left"
                onClick={() => change({ align: "left" })}
              >
                <AlignLeft size={16} />
              </button>
              <button
                className={element.align === "center" ? "format-active" : ""}
                title="Align center"
                onClick={() => change({ align: "center" })}
              >
                <AlignCenter size={16} />
              </button>
              <button
                className={element.align === "right" ? "format-active" : ""}
                title="Align right"
                onClick={() => change({ align: "right" })}
              >
                <AlignRight size={16} />
              </button>
            </div>
            <label className="property-field stacked-field">
              <span>
                Line spacing <b>{element.lineHeight || 1.25}</b>
              </span>
              <input
                type="range"
                min="0.9"
                max="2"
                step="0.05"
                value={element.lineHeight || 1.25}
                onChange={(event) => change({ lineHeight: Number(event.target.value) })}
              />
            </label>
          </div>
        )}

        {element.type === "image" && (
          <div className="property-group">
            <button
              className="secondary-button full-width"
              onClick={() => imageInput.current?.click()}
            >
              <ImagePlus size={16} /> Replace image
            </button>
            <input
              ref={imageInput}
              className="visually-hidden"
              type="file"
              accept="image/*"
              onChange={(event) => void replaceImage(event)}
            />
            <label className="property-field stacked-field">
              <span>Image fitting</span>
              <select
                style={{ width: "100%" }}
                value={element.imageFit || "contain"}
                onChange={(event) =>
                  change({ imageFit: event.target.value as "contain" | "cover" })
                }
              >
                <option value="contain">Fit whole image</option>
                <option value="cover">Crop to fill</option>
              </select>
            </label>
            <label className="property-field stacked-field">
              <span>
                Opacity <b>{Math.round((element.opacity ?? 1) * 100)}%</b>
              </span>
              <input
                type="range"
                min="0.1"
                max="1"
                step="0.05"
                value={element.opacity ?? 1}
                onChange={(event) => change({ opacity: Number(event.target.value) })}
              />
            </label>
          </div>
        )}

        {(element.type === "rect" || element.type === "circle") && (
          <div className="property-group">
            <label className="property-field">
              <span>Fill</span>
              <input
                type="color"
                value={element.fill || "#3458e8"}
                onChange={(event) => change({ fill: event.target.value })}
              />
            </label>
            <label className="property-field">
              <span>Border</span>
              <input
                type="color"
                value={element.stroke || "#3458e8"}
                onChange={(event) => change({ stroke: event.target.value })}
              />
            </label>
            <label className="property-field stacked-field">
              <span>
                Border width <b>{element.strokeWidth || 0}px</b>
              </span>
              <input
                type="range"
                min="0"
                max="16"
                value={element.strokeWidth || 0}
                onChange={(event) => change({ strokeWidth: Number(event.target.value) })}
              />
            </label>
            <label className="property-field stacked-field">
              <span>
                Opacity <b>{Math.round((element.opacity ?? 1) * 100)}%</b>
              </span>
              <input
                type="range"
                min="0.1"
                max="1"
                step="0.05"
                value={element.opacity ?? 1}
                onChange={(event) => change({ opacity: Number(event.target.value) })}
              />
            </label>
          </div>
        )}

        {(element.type === "line" || element.type === "arrow") && (
          <div className="property-group">
            <label className="property-field">
              <span>Color</span>
              <input
                type="color"
                value={element.stroke || element.fill || "#3458e8"}
                onChange={(event) =>
                  change({ stroke: event.target.value, fill: event.target.value })
                }
              />
            </label>
            <label className="property-field">
              <span>Width</span>
              <input
                type="number"
                min={1}
                max={40}
                value={element.strokeWidth || 4}
                onChange={(event) => change({ strokeWidth: Number(event.target.value) })}
              />
            </label>
          </div>
        )}

        <div className="property-group">
          <span className="sidebar-label">ALIGN TO CANVAS</span>
          <div className="property-format-row">
            <button title="Align left edge" onClick={() => change({ x: 24 })}>
              <AlignHorizontalJustifyStart size={15} />
            </button>
            <button
              title="Center horizontally"
              onClick={() =>
                change({ x: Math.round(((document?.width || 1000) - element.width) / 2) })
              }
            >
              <AlignHorizontalJustifyCenter size={15} />
            </button>
            <button
              title="Align right edge"
              onClick={() =>
                change({ x: Math.round((document?.width || 1000) - element.width - 24) })
              }
            >
              <AlignHorizontalJustifyEnd size={15} />
            </button>
            <span className="format-divider" />
            <button title="Align top edge" onClick={() => change({ y: 24 })}>
              <AlignVerticalJustifyStart size={15} />
            </button>
            <button
              title="Center vertically"
              onClick={() =>
                change({ y: Math.round(((document?.height || 700) - element.height) / 2) })
              }
            >
              <AlignVerticalJustifyCenter size={15} />
            </button>
            <button
              title="Align bottom edge"
              onClick={() =>
                change({ y: Math.round((document?.height || 700) - element.height - 24) })
              }
            >
              <AlignVerticalJustifyEnd size={15} />
            </button>
          </div>
        </div>

        <div className="property-group">
          <span className="sidebar-label">POSITION &amp; SIZE</span>
          <div className="property-grid">
            {numberField("X", "x")}
            {numberField("Y", "y")}
            {numberField("Width", "width", 12)}
            {numberField("Height", "height", 12)}
            {numberField("Rotation", "rotation", -360)}
          </div>
        </div>
      </div>
    </aside>
  );
}
