import { useEffect, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent, RefObject, SetStateAction } from "react";
import { DEFAULT_MOLECULE_ROTATION, MOLECULE_ROTATION_SENSITIVITY } from "../workbenchDomain";
import type { MoleculeProjection, MoleculeRotation } from "../workbenchDomain";
import { clampMoleculeScenePan } from "./moleculeSceneProjection";
import { applyMoleculeScreenRotation } from "./moleculeViewerMath";

type Point = { x: number; y: number };
type Camera = { rotation: MoleculeRotation; zoom: number; pan: Point };
type Gesture = {
  pointerId: number; mode: "rotate" | "pan"; start: Point; last: Point;
  origin: Point; pan: Point; moved: boolean; free: boolean;
};
type Options = {
  svgRef: RefObject<SVGSVGElement | null>;
  active: boolean; width: number; height: number;
  projection: MoleculeProjection; dragMode: "rotate" | "pan";
  onProjectionChange: (projection: MoleculeProjection) => void;
  onGestureStart: () => void;
};

// SVG may be letterboxed, CSS-scaled or include a density legend. Its CTM is
// the authoritative mapping; the element's bounding rectangle is not.
export function moleculePointerPosition(svg: SVGSVGElement, clientX: number, clientY: number): Point | null {
  const matrix = svg.getScreenCTM();
  if (!matrix) return null;
  try {
    const point = new DOMPoint(clientX, clientY).matrixTransform(matrix.inverse());
    return Number.isFinite(point.x) && Number.isFinite(point.y) ? { x: point.x, y: point.y } : null;
  } catch { return null; }
}

export function moleculeWheelPixels(delta: number, mode: number, pageHeight: number) {
  return delta * (mode === 1 ? 16 : mode === 2 ? pageHeight : 1);
}

function projectionRotation(projection: MoleculeProjection, current: MoleculeRotation) {
  if (projection === "free") return current;
  if (projection === "xy") return { x: 0, y: 0, z: 0 };
  if (projection === "xz") return { x: -Math.PI / 2, y: 0, z: 0 };
  if (projection === "yz") return { x: 0, y: -Math.PI / 2, z: -Math.PI / 2 };
  return DEFAULT_MOLECULE_ROTATION;
}

/** One authoritative pending camera, committed at most once per display frame.
 * Input deltas are never dropped, even when React has not rendered yet. */
export function useMoleculeCamera(options: Options) {
  const latest = useRef(options);
  latest.current = options;
  const [camera, setCamera] = useState<Camera>({ rotation: DEFAULT_MOLECULE_ROTATION, zoom: 1, pan: { x: 0, y: 0 } });
  const pending = useRef(camera);
  const frame = useRef<number | null>(null);
  const gesture = useRef<Gesture | null>(null);
  const dragDidMoveRef = useRef(false);
  const [isDragging, setIsDragging] = useState(false);

  function flush() {
    if (frame.current !== null) cancelAnimationFrame(frame.current);
    frame.current = null;
    setCamera(pending.current);
  }
  function update(next: Camera) {
    pending.current = next;
    if (frame.current === null) frame.current = requestAnimationFrame(flush);
  }
  function setRotation(value: SetStateAction<MoleculeRotation>) {
    update({ ...pending.current, rotation: typeof value === "function" ? value(pending.current.rotation) : value });
  }
  function setSceneZoom(value: SetStateAction<number>) {
    const current = pending.current;
    const zoom = Math.min(1.8, Math.max(0.65, typeof value === "function" ? value(current.zoom) : value));
    update({ ...current, zoom, pan: clampMoleculeScenePan(current.pan, latest.current.width, latest.current.height, zoom) });
  }
  function setScenePan(value: SetStateAction<Point>) {
    const current = pending.current;
    const pan = typeof value === "function" ? value(current.pan) : value;
    const next = clampMoleculeScenePan(pan, latest.current.width, latest.current.height, current.zoom);
    if (next.x !== current.pan.x || next.y !== current.pan.y) update({ ...current, pan: next });
  }
  function stopGesture() {
    const previous = gesture.current;
    gesture.current = null;
    if (previous) {
      const svg = latest.current.svgRef.current;
      if (svg?.hasPointerCapture(previous.pointerId)) {
        try { svg.releasePointerCapture(previous.pointerId); } catch { /* Already canceled by the browser. */ }
      }
      setIsDragging(false);
    }
    flush();
  }
  function start(event: ReactPointerEvent<SVGSVGElement>) {
    const opts = latest.current;
    if (!opts.active || gesture.current || ![0, 1, 2].includes(event.button) || event.isPrimary === false) return;
    const origin = moleculePointerPosition(event.currentTarget, event.clientX, event.clientY);
    if (!origin) return;
    opts.onGestureStart();
    dragDidMoveRef.current = false;
    const mode = event.button === 1 || event.button === 2 || opts.dragMode === "pan" ? "pan" : "rotate";
    if (event.button !== 0) event.preventDefault();
    gesture.current = {
      pointerId: event.pointerId, mode, start: { x: event.clientX, y: event.clientY },
      last: { x: event.clientX, y: event.clientY }, origin, pan: pending.current.pan,
      moved: false, free: opts.projection === "free"
    };
  }
  function move(event: PointerEvent) {
    const drag = gesture.current;
    const opts = latest.current;
    const svg = opts.svgRef.current;
    if (!drag || drag.pointerId !== event.pointerId || !svg) return;
    if (!event.buttons) { stopGesture(); return; }
    if (!drag.moved && Math.hypot(event.clientX - drag.start.x, event.clientY - drag.start.y) < 3) return;
    event.preventDefault();
    if (!drag.moved) {
      drag.moved = true;
      dragDidMoveRef.current = true;
      setIsDragging(true);
      // Capture on the stable SVG, never an atom that can be replaced/reordered.
      try { svg.setPointerCapture(event.pointerId); } catch { /* Window listeners retain the gesture. */ }
    }
    const current = pending.current;
    if (drag.mode === "pan") {
      const point = moleculePointerPosition(svg, event.clientX, event.clientY);
      if (point) update({ ...current, pan: clampMoleculeScenePan({
        x: drag.pan.x + point.x - drag.origin.x,
        y: drag.pan.y + point.y - drag.origin.y
      }, opts.width, opts.height, current.zoom) });
    } else {
      const dx = (event.clientX - drag.last.x) * MOLECULE_ROTATION_SENSITIVITY;
      const dy = (event.clientY - drag.last.y) * MOLECULE_ROTATION_SENSITIVITY;
      const rotation = drag.free ? current.rotation : projectionRotation(opts.projection, current.rotation);
      if (!drag.free) { drag.free = true; opts.onProjectionChange("free"); }
      update({ ...current, rotation: event.shiftKey
        ? applyMoleculeScreenRotation(rotation, 0, 0, dx)
        : applyMoleculeScreenRotation(rotation, dx, dy) });
    }
    drag.last = { x: event.clientX, y: event.clientY };
  }

  useEffect(() => {
    const svg = options.svgRef.current;
    if (!options.active) { stopGesture(); return; }
    if (!svg) return;
    const wheel = (event: WheelEvent) => {
      if (!Number.isFinite(event.deltaY) || !event.deltaY) return;
      const opts = latest.current;
      const point = moleculePointerPosition(svg, event.clientX, event.clientY);
      if (!point) return;
      event.preventDefault();
      opts.onGestureStart();
      const current = pending.current;
      const delta = moleculeWheelPixels(event.deltaY, event.deltaMode, svg.clientHeight);
      const zoom = Math.min(1.8, Math.max(0.65, current.zoom * Math.exp(-delta * 0.001)));
      if (zoom === current.zoom) return;
      const ratio = zoom / current.zoom;
      const focal = { x: point.x - opts.width / 2, y: point.y - opts.height / 2 };
      update({ ...current, zoom, pan: clampMoleculeScenePan({
        x: focal.x - (focal.x - current.pan.x) * ratio,
        y: focal.y - (focal.y - current.pan.y) * ratio
      }, opts.width, opts.height, zoom) });
    };
    const end = (event: PointerEvent) => {
      if (gesture.current?.pointerId !== event.pointerId) return;
      stopGesture();
    };
    const cancel = () => stopGesture();
    const hidden = () => { if (document.hidden) cancel(); };
    svg.addEventListener("wheel", wheel, { passive: false });
    svg.addEventListener("lostpointercapture", end);
    window.addEventListener("pointermove", move, { passive: false });
    window.addEventListener("pointerup", end, true);
    window.addEventListener("pointercancel", end, true);
    window.addEventListener("blur", cancel);
    document.addEventListener("visibilitychange", hidden);
    return () => {
      svg.removeEventListener("wheel", wheel);
      svg.removeEventListener("lostpointercapture", end);
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", end, true);
      window.removeEventListener("pointercancel", end, true);
      window.removeEventListener("blur", cancel);
      document.removeEventListener("visibilitychange", hidden);
      const previous = gesture.current;
      gesture.current = null;
      if (previous && svg.hasPointerCapture(previous.pointerId)) {
        try { svg.releasePointerCapture(previous.pointerId); } catch { /* Removed surface. */ }
      }
      if (frame.current !== null) cancelAnimationFrame(frame.current);
      frame.current = null;
    };
  }, [options.active, options.svgRef]);

  return {
    rotation: camera.rotation, sceneZoom: camera.zoom, scenePan: camera.pan,
    setRotation, setSceneZoom, setScenePan, isDragging, dragDidMoveRef,
    startMoleculeCanvasDrag: start, stopGesture, currentCamera: pending
  };
}
