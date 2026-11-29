import { useEffect, useRef, useState } from "react";
import {
  Arrow,
  Circle,
  Image as KonvaImage,
  Layer,
  Line,
  Rect,
  Stage,
  Text,
  Transformer,
} from "react-konva";
import type Konva from "konva";
import type { PosterElement } from "../../types";
import { useEditorStore } from "../../stores/editorStore";

function CanvasImage({
  element,
  onSelect,
  onChange,
  onDragMove,
  onDragStart,
  onDragEnd,
  readOnly,
}: {
  element: PosterElement;
  onSelect: (additive: boolean) => void;
  onChange: (update: Partial<PosterElement>) => void;
  onDragMove: (event: Konva.KonvaEventObject<DragEvent>, element: PosterElement) => void;
  onDragStart: (event: Konva.KonvaEventObject<DragEvent>) => void;
  onDragEnd: (event: Konva.KonvaEventObject<DragEvent>, element: PosterElement) => void;
  readOnly: boolean;
}) {
  const [image, setImage] = useState<HTMLImageElement>();
  const validSrc =
    element.src && element.src !== "[inline-image-omitted]" ? element.src : undefined;
  useEffect(() => {
    if (!validSrc) return;
    const loadedImage = new window.Image();
    loadedImage.onload = () => setImage(loadedImage);
    loadedImage.onerror = () => setImage(undefined);
    loadedImage.src = validSrc;
  }, [validSrc]);
  const activeImage = validSrc ? image : undefined;

  const imageRatio = activeImage ? activeImage.naturalWidth / activeImage.naturalHeight : 1;
  const frameRatio = element.width / Math.max(1, element.height);
  const crop =
    activeImage && element.imageFit === "cover"
      ? imageRatio > frameRatio
        ? {
            x: (activeImage.naturalWidth - activeImage.naturalHeight * frameRatio) / 2,
            y: 0,
            width: activeImage.naturalHeight * frameRatio,
            height: activeImage.naturalHeight,
          }
        : {
            x: 0,
            y: (activeImage.naturalHeight - activeImage.naturalWidth / frameRatio) / 2,
            width: activeImage.naturalWidth,
            height: activeImage.naturalWidth / frameRatio,
          }
      : undefined;

  return (
    <KonvaImage
      id={element.id}
      image={activeImage}
      crop={crop}
      x={element.x}
      y={element.y}
      width={element.width}
      height={element.height}
      rotation={element.rotation}
      opacity={element.opacity ?? 1}
      draggable={!element.locked && !readOnly}
      onClick={(event) => onSelect(event.evt.shiftKey)}
      onTap={(event) => onSelect(event.evt.shiftKey)}
      onDragStart={onDragStart}
      onDragMove={(event) => onDragMove(event, element)}
      onDragEnd={(event) => onDragEnd(event, element)}
      onTransformEnd={(event) => {
        const node = event.target;
        onChange({
          x: node.x(),
          y: node.y(),
          width: Math.max(20, node.width() * node.scaleX()),
          height: Math.max(20, node.height() * node.scaleY()),
          rotation: node.rotation(),
        });
        node.scaleX(1);
        node.scaleY(1);
      }}
    />
  );
}

export default function PosterCanvas({ readOnly = false }: { readOnly?: boolean }) {
  const document = useEditorStore((state) => state.document);
  const selectedId = useEditorStore((state) => state.selectedId);
  const selectedIds = useEditorStore((state) => state.selectedIds);
  const zoom = useEditorStore((state) => state.zoom);
  const showGrid = useEditorStore((state) => state.showGrid);
  const snapToGrid = useEditorStore((state) => state.snapToGrid);
  const select = useEditorStore((state) => state.select);
  const updateElement = useEditorStore((state) => state.updateElement);
  const setStageExporter = useEditorStore((state) => state.setStageExporter);
  const setZoom = useEditorStore((state) => state.setZoom);

  const stageRef = useRef<Konva.Stage>(null);
  const overlayLayerRef = useRef<Konva.Layer>(null);
  const transformerRef = useRef<Konva.Transformer>(null);
  const lastDragPosition = useRef<{ x: number; y: number } | null>(null);
  const inlineTextareaRef = useRef<HTMLTextAreaElement>(null);

  const [guides, setGuides] = useState<{ x?: number; y?: number }>({});
  const [editingTextId, setEditingTextId] = useState<string | null>(null);
  const [editingTextValue, setEditingTextValue] = useState("");

  useEffect(() => {
    setStageExporter(() => {
      const stage = stageRef.current;
      if (!stage) return null;
      const overlay = overlayLayerRef.current;
      overlay?.hide();
      stage.batchDraw();
      const pixelRatio = Math.max(2, 2 / Math.max(0.1, zoom));
      const dataUrl = stage.toDataURL({ mimeType: "image/png", pixelRatio });
      overlay?.show();
      stage.batchDraw();
      return dataUrl;
    });
    return () => setStageExporter(null);
  }, [setStageExporter, zoom]);

  useEffect(() => {
    const transformer = transformerRef.current;
    const stage = stageRef.current;
    if (!transformer || !stage) return;
    const selectedNodes =
      !readOnly && !editingTextId
        ? selectedIds
            .map((id) => ({ id, element: document?.elements.find((element) => element.id === id) }))
            .filter((entry) => entry.element && !entry.element.locked && entry.element.visible)
            .map((entry) => stage.findOne(`#${entry.id}`))
            .filter((node): node is Konva.Node => Boolean(node))
        : [];
    transformer.nodes(selectedNodes);
    transformer.getLayer()?.batchDraw();
  }, [selectedId, selectedIds, document, readOnly, editingTextId]);

  useEffect(() => {
    if (editingTextId && inlineTextareaRef.current) {
      inlineTextareaRef.current.focus();
      inlineTextareaRef.current.select();
    }
  }, [editingTextId]);

  if (!document) return null;

  const width = document.width * zoom;
  const height = document.height * zoom;
  const visibleElements = [...document.elements]
    .filter((element) => element.visible)
    .sort((a, b) => a.layer - b.layer);

  const editingElement = editingTextId
    ? document.elements.find((el) => el.id === editingTextId && el.type === "text")
    : null;

  const singleSelectedElement =
    selectedIds.length === 1
      ? document.elements.find((element) => element.id === selectedId)
      : null;

  const snapPosition = (value: number) => (snapToGrid ? Math.round(value / 10) * 10 : value);

  const commitInlineEdit = () => {
    if (!editingElement) {
      setEditingTextId(null);
      return;
    }
    if (editingTextValue !== (editingElement.text || "")) {
      updateElement(editingElement.id, { text: editingTextValue });
    }
    setEditingTextId(null);
  };

  const handleDragMove = (event: Konva.KonvaEventObject<DragEvent>, element: PosterElement) => {
    if (snapToGrid) {
      event.target.position({
        x: snapPosition(event.target.x()),
        y: snapPosition(event.target.y()),
      });
    }
    const previous = lastDragPosition.current;
    if (previous && element.groupId) {
      const deltaX = event.target.x() - previous.x;
      const deltaY = event.target.y() - previous.y;
      for (const peer of document.elements) {
        if (peer.groupId !== element.groupId || peer.id === element.id || peer.locked) continue;
        const node = stageRef.current?.findOne(`#${peer.id}`);
        if (node) node.position({ x: node.x() + deltaX, y: node.y() + deltaY });
      }
    }
    lastDragPosition.current = { x: event.target.x(), y: event.target.y() };
    const centerX = event.target.x() + element.width / 2;
    const centerY = event.target.y() + element.height / 2;
    const peers = visibleElements.filter((peer) => peer.id !== element.id);
    const xCandidates = [
      document.width / 2,
      ...peers.flatMap((peer) => [peer.x + peer.width / 2, peer.x, peer.x + peer.width]),
    ];
    const yCandidates = [
      document.height / 2,
      ...peers.flatMap((peer) => [peer.y + peer.height / 2, peer.y, peer.y + peer.height]),
    ];
    const x = xCandidates.find((candidate) => Math.abs(candidate - centerX) < 5);
    const y = yCandidates.find((candidate) => Math.abs(candidate - centerY) < 5);
    setGuides({ ...(x === undefined ? {} : { x }), ...(y === undefined ? {} : { y }) });
  };

  const handleDragStart = (event: Konva.KonvaEventObject<DragEvent>) => {
    lastDragPosition.current = { x: event.target.x(), y: event.target.y() };
  };

  const handleDragEnd = (event: Konva.KonvaEventObject<DragEvent>, element: PosterElement) => {
    if (element.groupId) {
      useEditorStore
        .getState()
        .moveGroup(element.id, event.target.x() - element.x, event.target.y() - element.y);
    } else {
      updateElement(element.id, { x: event.target.x(), y: event.target.y() });
    }
    lastDragPosition.current = null;
    setGuides({});
  };

  return (
    <div
      className="poster-stage-shell"
      style={{ position: "relative" }}
      onWheel={(event) => {
        if (event.ctrlKey || event.metaKey) {
          event.preventDefault();
          const delta = event.deltaY < 0 ? 0.08 : -0.08;
          setZoom(zoom + delta);
        }
      }}
    >
      <Stage
        ref={stageRef}
        width={width}
        height={height}
        onMouseDown={(event) => {
          if (editingTextId) {
            commitInlineEdit();
          }
          if (
            event.target === event.target.getStage() ||
            event.target.name() === "poster-background"
          ) {
            select(null);
          }
        }}
        onTouchStart={(event) => {
          if (editingTextId) {
            commitInlineEdit();
          }
          if (
            event.target === event.target.getStage() ||
            event.target.name() === "poster-background"
          ) {
            select(null);
          }
        }}
      >
        <Layer scaleX={zoom} scaleY={zoom}>
          <Rect
            name="poster-background"
            x={0}
            y={0}
            width={document.width}
            height={document.height}
            fill={document.background}
            listening={false}
          />
          {visibleElements.map((element) => {
            const selectable = !readOnly && !element.locked;
            const onSelect = (additive = false) => select(element.id, additive);
            const common = {
              id: element.id,
              x: element.x,
              y: element.y,
              width: element.width,
              height: element.height,
              rotation: element.rotation,
              opacity: element.opacity ?? 1,
              draggable: selectable,
              onClick: (event: Konva.KonvaEventObject<MouseEvent>) => onSelect(event.evt.shiftKey),
              onTap: (event: Konva.KonvaEventObject<TouchEvent>) => onSelect(event.evt.shiftKey),
              onDragStart: handleDragStart,
              onDragMove: (event: Konva.KonvaEventObject<DragEvent>) =>
                handleDragMove(event, element),
              onDragEnd: (event: Konva.KonvaEventObject<DragEvent>) =>
                handleDragEnd(event, element),
              onTransformEnd: (event: Konva.KonvaEventObject<Event>) => {
                const node = event.target;
                updateElement(element.id, {
                  x: node.x(),
                  y: node.y(),
                  width: Math.max(12, node.width() * node.scaleX()),
                  height: Math.max(12, node.height() * node.scaleY()),
                  rotation: node.rotation(),
                  ...(["line", "arrow"].includes(element.type)
                    ? {
                        points: (element.points || [0, 0, element.width, element.height]).map(
                          (point, index) =>
                            point * (index % 2 === 0 ? node.scaleX() : node.scaleY())
                        ),
                      }
                    : {}),
                });
                node.scaleX(1);
                node.scaleY(1);
              },
            };

            if (element.type === "text") {
              const isEditingThis = editingTextId === element.id;
              const safeWidth = Math.max(48, Number(element.width) || 200);
              return (
                <Text
                  key={element.id}
                  id={element.id}
                  x={element.x}
                  y={element.y}
                  width={safeWidth}
                  rotation={element.rotation}
                  opacity={isEditingThis ? 0 : (element.opacity ?? 1)}
                  draggable={selectable && !isEditingThis}
                  text={element.text || ""}
                  fontFamily={element.fontFamily || "Arial"}
                  fontSize={element.fontSize || 16}
                  fontStyle={`${element.fontWeight === "bold" ? "bold" : "normal"}${
                    element.fontStyle === "italic" ? " italic" : ""
                  }`}
                  textDecoration={element.underline ? "underline" : ""}
                  align={element.align || "left"}
                  lineHeight={element.lineHeight || 1.25}
                  fill={element.fill || "#172033"}
                  wrap="word"
                  padding={2}
                  onClick={(event) => onSelect(event.evt.shiftKey)}
                  onTap={(event) => onSelect(event.evt.shiftKey)}
                  onDblClick={() => {
                    if (!selectable) return;
                    select(element.id, false);
                    setEditingTextId(element.id);
                    setEditingTextValue(element.text || "");
                  }}
                  onDblTap={() => {
                    if (!selectable) return;
                    select(element.id, false);
                    setEditingTextId(element.id);
                    setEditingTextValue(element.text || "");
                  }}
                  onDragStart={handleDragStart}
                  onDragMove={(event) => handleDragMove(event, element)}
                  onDragEnd={(event) => handleDragEnd(event, element)}
                  onTransform={(event) => {
                    const node = event.target as Konva.Text;
                    const nextW = Math.max(48, node.width() * node.scaleX());
                    node.setAttrs({
                      width: nextW,
                      scaleX: 1,
                      scaleY: 1,
                    });
                  }}
                  onTransformEnd={(event) => {
                    const node = event.target as Konva.Text;
                    const nextW = Math.max(48, node.width() * node.scaleX());
                    node.scaleX(1);
                    node.scaleY(1);
                    node.width(nextW);
                    const measuredH = Math.max(20, node.height());
                    updateElement(element.id, {
                      x: node.x(),
                      y: node.y(),
                      width: Math.round(nextW * 10) / 10,
                      height: Math.round(measuredH * 10) / 10,
                      rotation: node.rotation(),
                    });
                  }}
                />
              );
            }

            if (element.type === "image") {
              return (
                <CanvasImage
                  key={element.id}
                  element={element}
                  onSelect={onSelect}
                  onChange={(update) => updateElement(element.id, update)}
                  onDragMove={handleDragMove}
                  onDragStart={handleDragStart}
                  onDragEnd={handleDragEnd}
                  readOnly={readOnly}
                />
              );
            }

            if (element.type === "circle") {
              return (
                <Circle
                  key={element.id}
                  {...common}
                  radius={Math.min(element.width, element.height) / 2}
                  fill={element.fill || "#3458e8"}
                  stroke={element.stroke}
                  strokeWidth={element.strokeWidth || 0}
                />
              );
            }

            if (element.type === "line" || element.type === "arrow") {
              const points = element.points || [0, 0, element.width, element.height];
              const Shape = element.type === "arrow" ? Arrow : Line;
              return (
                <Shape
                  key={element.id}
                  {...common}
                  points={points}
                  stroke={element.stroke || element.fill || "#3458e8"}
                  strokeWidth={element.strokeWidth || 4}
                  lineCap="round"
                  lineJoin="round"
                  hitStrokeWidth={16}
                  {...(element.type === "arrow" ? { pointerLength: 14, pointerWidth: 14 } : {})}
                />
              );
            }

            return (
              <Rect
                key={element.id}
                {...common}
                fill={element.fill || "#3458e8"}
                stroke={element.stroke}
                strokeWidth={element.strokeWidth || 0}
                cornerRadius={element.name.includes("background") ? 8 : 2}
              />
            );
          })}
        </Layer>

        <Layer ref={overlayLayerRef} scaleX={zoom} scaleY={zoom}>
          {showGrid &&
            Array.from({ length: Math.floor(document.width / 25) }, (_, index) => (
              <Line
                key={`v-${index}`}
                points={[(index + 1) * 25, 0, (index + 1) * 25, document.height]}
                stroke="#dbe2ef"
                strokeWidth={0.7}
                listening={false}
              />
            ))}
          {showGrid &&
            Array.from({ length: Math.floor(document.height / 25) }, (_, index) => (
              <Line
                key={`h-${index}`}
                points={[0, (index + 1) * 25, document.width, (index + 1) * 25]}
                stroke="#dbe2ef"
                strokeWidth={0.7}
                listening={false}
              />
            ))}
          {guides.x !== undefined && (
            <Line
              points={[guides.x, 0, guides.x, document.height]}
              stroke="#f05280"
              strokeWidth={1}
              dash={[7, 5]}
              listening={false}
            />
          )}
          {guides.y !== undefined && (
            <Line
              points={[0, guides.y, document.width, guides.y]}
              stroke="#f05280"
              strokeWidth={1}
              dash={[7, 5]}
              listening={false}
            />
          )}
          {!readOnly && (
            <Transformer
              ref={transformerRef}
              enabledAnchors={
                singleSelectedElement?.type === "text"
                  ? ["middle-left", "middle-right", "top-left", "top-right", "bottom-left", "bottom-right"]
                  : undefined
              }
              boundBoxFunc={(oldBox, newBox) => {
                if (newBox.width < 32 || newBox.height < 16) return oldBox;
                return newBox;
              }}
              rotateEnabled={Boolean(
                selectedIds.length &&
                  selectedIds.some(
                    (id) => !document.elements.find((element) => element.id === id)?.locked
                  )
              )}
              keepRatio={Boolean(
                selectedIds.length === 1 &&
                  ["image", "circle"].includes(singleSelectedElement?.type || "")
              )}
              borderStroke="#4563ec"
              anchorStroke="#4563ec"
              anchorFill="#ffffff"
              anchorSize={8}
            />
          )}
        </Layer>
      </Stage>

      {editingElement && (
        <textarea
          ref={inlineTextareaRef}
          className="inline-canvas-textarea"
          value={editingTextValue}
          onChange={(event) => setEditingTextValue(event.target.value)}
          onBlur={commitInlineEdit}
          onKeyDown={(event) => {
            if (event.key === "Escape") {
              event.preventDefault();
              commitInlineEdit();
            }
          }}
          style={{
            position: "absolute",
            left: `${editingElement.x * zoom}px`,
            top: `${editingElement.y * zoom}px`,
            width: `${Math.max(48, editingElement.width) * zoom}px`,
            minHeight: `${Math.max(32, editingElement.height) * zoom}px`,
            fontSize: `${(editingElement.fontSize || 16) * zoom}px`,
            fontFamily: editingElement.fontFamily || "Arial",
            fontWeight: editingElement.fontWeight === "bold" ? 700 : 400,
            fontStyle: editingElement.fontStyle === "italic" ? "italic" : "normal",
            lineHeight: editingElement.lineHeight || 1.25,
            textAlign: editingElement.align || "left",
            color: editingElement.fill || "#172033",
            background:
              editingElement.semanticRole === "title" ||
              editingElement.semanticRole === "author_info"
                ? `${document.accentColor}dd`
                : "rgba(255, 255, 255, 0.96)",
            transform: editingElement.rotation ? `rotate(${editingElement.rotation}deg)` : undefined,
            transformOrigin: "top left",
          }}
        />
      )}
    </div>
  );
}
