import { Children, isValidElement, ReactNode, RefObject, useLayoutEffect, useRef, useState } from "react";
import type { MoleculeProjectedAtom } from "../workbenchDomain";
import { MoleculeAtomSurface, renderMoleculeBondSegments } from "./moleculeRenderPrimitives";

// Both renderers consume the same SVG primitives. Canvas retains their paint commands
// and caches atom surfaces, so a mode needs one clock rather than one per coordinate.
export const MOLECULE_CANVAS_ATOM_THRESHOLD = 400;
type Shape = { tag: string; props: Record<string, any> };
type Paint = { fill: string | null; stroke: string | null; width: number | null; opacity: number | null; filter: string; dash: number[]; blend: GlobalCompositeOperation };
type Command = Shape & { paint: Paint };
type Vector = { dx: number; dy: number };
type AtomItem = { kind: "atom"; point: MoleculeProjectedAtom; fill: string; stroke: string; classes: string; vector?: Vector; sprite?: HTMLCanvasElement; pad?: number; commands: Command[] };
type BondItem = { kind: "bond"; bond: any; from: MoleculeProjectedAtom; to: MoleculeProjectedAtom; commands: Command[]; fromVector?: Vector; toVector?: Vector };
type Item = AtomItem | BondItem;
type Props = {
  width: number; height: number; items: any[]; depthRange: any; depthCueStrength: number;
  representation: any; background: string; showBondOrders: boolean; bondDrawingMode: any; bondThicknessScale: number;
  atomAppearance: (point: MoleculeProjectedAtom) => { fill: string; stroke: string; classes: string };
  animation: boolean; animateBonds: boolean; duration: string; vectorsByRow: Map<number, Vector>;
  modeVectors: ReactNode;
  onAtomSelect: (event: any, point: MoleculeProjectedAtom) => void;
  onBondSelect?: (from: number, to: number) => void; dragDidMoveRef: { current: boolean };
  onUnavailable: () => void;
  vectorLayerRef: RefObject<SVGGElement | null>; zoom: number;
};

export function moleculeAnimationPhase(seconds: number, duration: number) {
  const t = ((seconds / duration) % 1 + 1) % 1;
  return t < 1 / 3 ? t * 3 : t < 2 / 3 ? 3 - t * 6 : t * 3 - 3;
}

function shapes(nodes: ReactNode): Shape[] {
  const result: Shape[] = [];
  Children.forEach(nodes, node => {
    if (!isValidElement(node)) return;
    const props = node.props as Record<string, any>;
    if (typeof node.type === "string" && ["line", "circle", "ellipse"].includes(node.type)) result.push({ tag: node.type, props });
    else if (props.children) result.push(...shapes(props.children));
  });
  return result;
}

function paintCommand(context: CanvasRenderingContext2D, command: Command, dx = 0, dy = 0, dx2 = dx, dy2 = dy) {
  const p = command.props, style = command.paint;
  context.globalAlpha = Number(p.style?.opacity ?? style.opacity ?? p.opacity ?? 1);
  context.filter = style.filter;
  context.globalCompositeOperation = style.blend;
  context.lineWidth = style.width ?? Number(p.strokeWidth ?? 1);
  context.lineCap = "round";
  context.setLineDash(style.dash);
  context.beginPath();
  if (command.tag === "line") {
    context.moveTo(Number(p.x1) + dx, Number(p.y1) + dy);
    context.lineTo(Number(p.x2) + dx2, Number(p.y2) + dy2);
  } else {
    context.ellipse(Number(p.cx) + dx, Number(p.cy) + dy, Number(p.r ?? p.rx), Number(p.r ?? p.ry), 0, 0, Math.PI * 2);
  }
  const fill = style.fill ?? p.fill ?? "black", stroke = style.stroke ?? p.stroke ?? "none";
  if (command.tag !== "line" && fill !== "none") { context.fillStyle = fill; context.fill(); }
  if (stroke !== "none") { context.strokeStyle = stroke; context.stroke(); }
}

export function MoleculeCanvasLayer(props: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const hostRef = useRef<SVGForeignObjectElement>(null);
  const handlers = useRef<{ hit: (event: { clientX: number; clientY: number }) => Item | null; hover: (item: Item | null) => void; items: Item[] } | null>(null);
  const latest = useRef(props); latest.current = props;
  const keyboardIndex = useRef(-1);
  const renderedFramesRef = useRef(0);
  const spriteCache = useRef(new Map<string, { canvas: HTMLCanvasElement; pad: number }>());
  const [resizeVersion, setResizeVersion] = useState(0);
  const padding = Math.ceil(props.items.reduce((extent, item) => {
    if (item.kind !== "atom") return extent;
    const vector = props.vectorsByRow?.get(item.point.atom.row);
    const reachX = Math.abs(vector?.dx ?? 0) + item.point.radius + 56, reachY = Math.abs(vector?.dy ?? 0) + item.point.radius + 56;
    return Math.max(extent, reachX, reachY, -item.point.x + reachX, item.point.x - props.width + reachX, -item.point.y + reachY, item.point.y - props.height + reachY);
  }, props.modeVectors ? 192 : 64));
  const paddedWidth = props.width + padding * 2, paddedHeight = props.height + padding * 2;

  useLayoutEffect(() => {
    const svg = hostRef.current?.ownerSVGElement;
    if (!svg) return;
    let previous = svg.getBoundingClientRect().width;
    const observer = new ResizeObserver(() => {
      const width = svg.getBoundingClientRect().width;
      if (Math.abs(width - previous) > .5) { previous = width; setResizeVersion(version => version + 1); }
    });
    observer.observe(svg); return () => observer.disconnect();
  }, []);

  useLayoutEffect(() => {
    const canvas = canvasRef.current, host = hostRef.current, svg = host?.ownerSVGElement;
    if (!canvas || !host || !svg) return;
    const context = canvas.getContext("2d", { alpha: true });
    if (!context) { latest.current.onUnavailable(); return; }
    // Rasterize at the displayed pixel size, including camera zoom and device DPI.
    // A narrow split pane must not pay for a full-width offscreen bitmap.
    const ratio = Math.max(.1, Math.min((window.devicePixelRatio || 1) * canvas.getBoundingClientRect().width / paddedWidth, 2));
    if (paddedWidth * paddedHeight * ratio * ratio > 16_000_000 || Math.max(paddedWidth, paddedHeight) * ratio > 16000) { latest.current.onUnavailable(); return; }
    const pixelWidth = Math.ceil(paddedWidth * ratio), pixelHeight = Math.ceil(paddedHeight * ratio);
    // Reassigning even an unchanged dimension clears and reallocates the bitmap.
    if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
    if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
    const probe = document.createElementNS("http://www.w3.org/2000/svg", "g");
    probe.style.visibility = "hidden"; probe.style.pointerEvents = "none"; svg.appendChild(probe);
    const paints = new Map<string, Paint>();
    const compile = (nodes: ReactNode, parentClasses = "") => shapes(nodes).map(shape => {
      const key = `${parentClasses}|${shape.tag}|${shape.props.className ?? ""}`;
      let paint = paints.get(key);
      if (!paint) {
        probe.setAttribute("class", parentClasses);
        const sample = document.createElementNS("http://www.w3.org/2000/svg", shape.tag);
        sample.setAttribute("class", shape.props.className ?? "");
        sample.setAttribute("fill", "rgb(1, 2, 3)"); sample.setAttribute("stroke", "rgb(1, 2, 3)");
        sample.setAttribute("stroke-width", "123.456"); sample.setAttribute("opacity", "0.123456");
        probe.appendChild(sample);
        const css = getComputedStyle(sample);
        paint = {
          fill: css.fill === "rgb(1, 2, 3)" ? null : css.fill,
          stroke: css.stroke === "rgb(1, 2, 3)" ? null : css.stroke,
          width: Math.abs(parseFloat(css.strokeWidth) - 123.456) < .001 ? null : parseFloat(css.strokeWidth),
          opacity: Math.abs(Number(css.opacity) - .123456) < .00001 ? null : Number(css.opacity),
          filter: css.filter.replace(/(-?[\d.]+)px/g, (_, value) => `${Number(value) * ratio}px`), dash: css.strokeDasharray === "none" ? [] : css.strokeDasharray.split(/[ ,]+/).map(parseFloat),
          blend: css.mixBlendMode === "screen" ? "screen" : "source-over"
        };
        paints.set(key, paint); sample.remove();
      }
      return { ...shape, paint };
    });
    const sprites = spriteCache.current;
    // Bound raster memory independently of molecule size (including high DPI).
    const pixelBudget = 8_000_000;
    let cachedPixels = Array.from(sprites.values()).reduce((sum, sprite) => sum + sprite.canvas.width * sprite.canvas.height, 0);
    let scenePixels = 0;
    const sceneSprites = new Set<HTMLCanvasElement>();
    const items: Item[] = props.items.map(item => {
      if (item.kind === "atom") {
        const point = item.point as MoleculeProjectedAtom, appearance = props.atomAppearance(point);
        // Subpixel raster precision and 32 lighting levels only affect the cache;
        // coordinates, selection, property colors and exported vectors stay exact.
        const large = props.items.length >= MOLECULE_CANVAS_ATOM_THRESHOLD;
        const radius = large ? Math.round(point.radius * 8) / 8 : point.radius;
        const depthFraction = (point.depth - props.depthRange.min) / props.depthRange.span;
        const lighting = large ? Math.round(depthFraction * 32) / 32 : depthFraction;
        const depth = lighting * props.depthRange.span + props.depthRange.min;
        const key = `${ratio}|${props.representation}|${props.background}|${props.depthCueStrength}|${appearance.fill}|${appearance.stroke}|${appearance.classes}|${radius}|${lighting}|${point.displayScale ?? "auto"}`;
        let sprite = sprites.get(key);
        if (sprite) {
          const pixels = sprite.canvas.width * sprite.canvas.height;
          if (sceneSprites.has(sprite.canvas) || scenePixels + pixels <= pixelBudget) {
            // A cache hit already contains the shared SVG primitives, lighting and
            // outline. Avoid rebuilding that React tree for every atom on a drag.
            sprites.delete(key); sprites.set(key, sprite);
            if (!sceneSprites.has(sprite.canvas)) { sceneSprites.add(sprite.canvas); scenePixels += pixels; }
            return { kind: "atom", point, ...appearance, commands: [], vector: props.vectorsByRow?.get(point.atom.row), sprite: sprite.canvas, pad: sprite.pad };
          }
          sprite = undefined;
        }
        const local = { ...point, x: 0, y: 0, radius, depth };
        const commands = compile(MoleculeAtomSurface({ point: local, ...appearance, projectedDepthRange: props.depthRange, depthCueStrength: props.depthCueStrength, representation: props.representation }), appearance.classes);
        const filterPadding = commands.reduce((padding, command) => {
          const lengths = [...command.paint.filter.matchAll(/(-?[\d.]+)px/g)].map(match => Number(match[1]));
          const extent = lengths.length >= 3 ? Math.max(Math.abs(lengths[0]), Math.abs(lengths[1])) + lengths[2] * 3 : (lengths[0] ?? 0) * 3;
          return Math.max(padding, extent / ratio);
        }, 0);
        const pad = Math.ceil(radius + filterPadding + 3), pixels = Math.ceil(pad * 2 * ratio) ** 2;
        if (!sprite && scenePixels + pixels <= pixelBudget) {
          while (cachedPixels + pixels > pixelBudget && sprites.size) {
            const oldestKey = sprites.keys().next().value!;
            const oldest = sprites.get(oldestKey)!;
            cachedPixels -= oldest.canvas.width * oldest.canvas.height; sprites.delete(oldestKey);
          }
          const surface = document.createElement("canvas");
          surface.width = surface.height = Math.ceil(pad * 2 * ratio);
          const painter = surface.getContext("2d");
          if (painter) {
            painter.setTransform(ratio, 0, 0, ratio, pad * ratio, pad * ratio);
            commands.forEach(command => paintCommand(painter, command));
            sprite = { canvas: surface, pad }; sprites.set(key, sprite); cachedPixels += pixels;
          }
        }
        if (sprite && !sceneSprites.has(sprite.canvas)) {
          sceneSprites.add(sprite.canvas); scenePixels += sprite.canvas.width * sprite.canvas.height;
        }
        return { kind: "atom", point, ...appearance, commands, vector: props.vectorsByRow?.get(point.atom.row), sprite: sprite?.canvas, pad: sprite?.pad };
      }
      const fromVector = props.vectorsByRow?.get(item.bond.from.row), toVector = props.vectorsByRow?.get(item.bond.to.row);
      const animation = props.animateBonds && (fromVector || toVector) ? { fromDx: fromVector?.dx ?? 0, fromDy: fromVector?.dy ?? 0, toDx: toVector?.dx ?? 0, toDy: toVector?.dy ?? 0, duration: props.duration } : null;
      const commands = compile(renderMoleculeBondSegments(item.bond, item.from, item.to, props.showBondOrders, props.bondDrawingMode, props.representation, props.depthRange, props.depthCueStrength, animation, props.bondThicknessScale));
      return { ...item, commands, fromVector, toVector };
    });
    const vectors = compile(props.modeVectors);
    // Displacement arrows do not oscillate; rasterize this overlay once.
    const vectorSurface = vectors.length ? document.createElement("canvas") : null;
    let vectorHost: SVGForeignObjectElement | null = null;
    if (vectorSurface) {
      vectorSurface.width = canvas.width; vectorSurface.height = canvas.height;
      const painter = vectorSurface.getContext("2d")!;
      painter.setTransform(ratio, 0, 0, ratio, padding * ratio, padding * ratio);
      vectors.forEach(command => paintCommand(painter, command));
      vectorHost = document.createElementNS("http://www.w3.org/2000/svg", "foreignObject");
      vectorHost.setAttribute("x", String(-padding)); vectorHost.setAttribute("y", String(-padding));
      vectorHost.setAttribute("width", String(paddedWidth)); vectorHost.setAttribute("height", String(paddedHeight));
      vectorHost.style.pointerEvents = "none";
      vectorSurface.style.width = "100%"; vectorSurface.style.height = "100%"; vectorSurface.style.display = "block";
      vectorHost.appendChild(vectorSurface); props.vectorLayerRef.current?.appendChild(vectorHost);
    }
    const atomCount = items.reduce((count, item) => count + (item.kind === "atom" ? 1 : 0), 0);
    probe.remove();
    let frame = 0, visible = true, hover: Item | null = null, phase = 0, disposed = false, lastPaint = -Infinity;
    const draw = (timestamp = performance.now()) => {
      frame = 0;
      if (disposed || !visible || document.hidden) return;
      if (props.animation && timestamp - lastPaint < 1000 / 60 - .5) { frame = requestAnimationFrame(draw); return; }
      lastPaint = timestamp;
      phase = props.animation ? moleculeAnimationPhase(svg.getCurrentTime(), parseFloat(props.duration) || 1.8) : 0;
      context.setTransform(ratio, 0, 0, ratio, padding * ratio, padding * ratio); context.clearRect(-padding, -padding, paddedWidth, paddedHeight);
      context.filter = "none"; context.globalCompositeOperation = "source-over"; context.globalAlpha = 1;
      for (const item of items) {
        if (item.kind === "atom") {
          const x = item.point.x + (item.vector?.dx ?? 0) * phase, y = item.point.y + (item.vector?.dy ?? 0) * phase;
          if (item.sprite) {
            context.filter = "none"; context.globalAlpha = 1; context.globalCompositeOperation = "source-over";
            context.drawImage(item.sprite, x - item.pad!, y - item.pad!, item.pad! * 2, item.pad! * 2);
          } else item.commands.forEach(command => paintCommand(context, command, x, y));
          if (hover === item) {
            context.filter = "none"; context.globalAlpha = 1; context.setLineDash([]); context.lineWidth = 2.8;
            context.strokeStyle = "#f59e0b"; context.beginPath(); context.arc(x, y, item.point.radius, 0, Math.PI * 2); context.stroke();
          }
        } else {
          const p = props.animateBonds ? phase : 0;
          item.commands.forEach(command => paintCommand(context, command, (item.fromVector?.dx ?? 0) * p, (item.fromVector?.dy ?? 0) * p, (item.toVector?.dx ?? 0) * p, (item.toVector?.dy ?? 0) * p));
        }
      }
      canvas.dataset.renderedAtoms = String(atomCount);
      canvas.dataset.renderedFrames = String(++renderedFramesRef.current);
      if (props.animation) frame = requestAnimationFrame(draw);
    };
    const requestDraw = () => { if (!frame && visible && !document.hidden) frame = requestAnimationFrame(draw); };
    const hit = (event: { clientX: number; clientY: number }): Item | null => {
      const matrix = (host.parentElement as unknown as SVGGraphicsElement).getScreenCTM();
      if (!matrix) return null;
      const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
      for (let i = items.length - 1; i >= 0; i--) {
        const item = items[i];
        if (item.kind === "atom") {
          if (Math.hypot(p.x - item.point.x - (item.vector?.dx ?? 0) * phase, p.y - item.point.y - (item.vector?.dy ?? 0) * phase) <= item.point.radius + 2) return item;
        } else if (latest.current.onBondSelect) {
          const a = props.animateBonds ? phase : 0;
          const x1 = item.from.x + (item.fromVector?.dx ?? 0) * a, y1 = item.from.y + (item.fromVector?.dy ?? 0) * a;
          const x2 = item.to.x + (item.toVector?.dx ?? 0) * a, y2 = item.to.y + (item.toVector?.dy ?? 0) * a;
          const t = Math.max(0, Math.min(1, ((p.x - x1) * (x2 - x1) + (p.y - y1) * (y2 - y1)) / ((x2 - x1) ** 2 + (y2 - y1) ** 2 || 1)));
          if (Math.hypot(p.x - x1 - t * (x2 - x1), p.y - y1 - t * (y2 - y1)) <= 5) return item;
        }
      }
      return null;
    };
    handlers.current = { hit, items, hover: item => { if (hover !== item) { hover = item; requestDraw(); } } };
    // Listen on the shared SVG while leaving the bitmap transparent to pointer
    // events. Existing dipole/contact/ring elements keep their own hover targets.
    const pointerMove = (event: PointerEvent) => {
      if (event.buttons) return;
      const item = hit(event); handlers.current?.hover(item);
      canvas.title = item?.kind === "atom" ? `${item.point.atom.row - 1}-${item.point.atom.symbol}` : item?.kind === "bond" ? `${item.bond.from.row - 1}-${item.bond.from.symbol} / ${item.bond.to.row - 1}-${item.bond.to.symbol}` : "";
    };
    const pointerLeave = () => { handlers.current?.hover(null); canvas.title = ""; };
    const pointerDown = (event: PointerEvent) => {
      if (event.button !== 2 && hit(event)?.kind === "atom") { canvas.focus({ preventScroll: true }); }
    };
    const click = (event: MouseEvent) => {
      if (latest.current.dragDidMoveRef.current) return;
      const item = hit(event);
      if (item?.kind === "atom") { event.stopPropagation(); latest.current.onAtomSelect(event, item.point); }
      else if (item?.kind === "bond") { event.stopPropagation(); latest.current.onBondSelect?.(item.bond.from.row, item.bond.to.row); }
    };
    svg.addEventListener("pointermove", pointerMove, true); svg.addEventListener("pointerleave", pointerLeave);
    svg.addEventListener("pointerdown", pointerDown, true); svg.addEventListener("click", click, true);
    const updateVisibility = () => {
      canvas.dataset.animationVisibility = !props.animation ? "paused" : visible && !document.hidden ? "visible" : "suspended";
      if ((!visible || document.hidden) && frame) { cancelAnimationFrame(frame); frame = 0; }
      else requestDraw();
    };
    const observer = new IntersectionObserver(entries => { visible = entries[0]?.isIntersecting ?? true; updateVisibility(); });
    observer.observe(svg); document.addEventListener("visibilitychange", updateVisibility);
    draw();
    return () => {
      disposed = true; cancelAnimationFrame(frame); observer.disconnect(); document.removeEventListener("visibilitychange", updateVisibility); handlers.current = null; vectorHost?.remove();
      svg.removeEventListener("pointermove", pointerMove, true); svg.removeEventListener("pointerleave", pointerLeave);
      svg.removeEventListener("pointerdown", pointerDown, true); svg.removeEventListener("click", click, true);
    };
  }, [props.items, props.width, props.height, props.depthRange, props.depthCueStrength, props.representation, props.background, props.atomAppearance, props.showBondOrders, props.bondDrawingMode, props.bondThicknessScale, props.animation, props.animateBonds, props.duration, props.vectorsByRow, props.modeVectors, props.zoom, resizeVersion, padding]);

  return <foreignObject ref={hostRef} className="molecule-canvas-layer" x={-padding} y={-padding} width={paddedWidth} height={paddedHeight} style={{ pointerEvents: "none" }}>
    <canvas ref={canvasRef} style={{ width: "100%", height: "100%", display: "block" }} tabIndex={0}
      onContextMenu={event => event.preventDefault()}
      aria-label={`Molecular structure, ${props.items.filter(item => item.kind === "atom").length} atoms. Left and right arrows select atoms; Enter inspects or measures.`}
      onKeyDown={event => {
        const atoms = handlers.current?.items.filter((item): item is AtomItem => item.kind === "atom").sort((a, b) => a.point.atom.row - b.point.atom.row) ?? [];
        if (!atoms.length) return;
        if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) {
          event.preventDefault(); keyboardIndex.current = event.key === "Home" ? 0 : event.key === "End" ? atoms.length - 1 : keyboardIndex.current < 0 ? (event.key === "ArrowRight" ? 0 : atoms.length - 1) : (keyboardIndex.current + (event.key === "ArrowRight" ? 1 : -1) + atoms.length) % atoms.length;
          handlers.current?.hover(atoms[keyboardIndex.current]);
          event.currentTarget.setAttribute("aria-label", `Atom ${atoms[keyboardIndex.current].point.atom.row - 1}-${atoms[keyboardIndex.current].point.atom.symbol}; Enter to inspect or measure`);
        } else if ((event.key === "Enter" || event.key === " ") && keyboardIndex.current >= 0) { event.preventDefault(); props.onAtomSelect(event, atoms[Math.min(keyboardIndex.current, atoms.length - 1)].point); }
      }} />
  </foreignObject>;
}
