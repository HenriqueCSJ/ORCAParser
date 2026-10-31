import { useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { GeometryBond, MoleculeBondDrawingMode, MoleculeProjectedAtom, MoleculeRepresentationMode } from "../workbenchDomain";
import { moleculeAtomDepthHighlightOpacity, moleculeAtomDepthShadeOpacity, type MoleculeDepthRange } from "./moleculeRenderPrimitives";
import { moleculeBondClass, moleculeBondSegmentOffsets, moleculeBondWidth } from "./moleculeViewerModel";
import { volumeLayerPadding, volumeRasterRatio, volumeScenePoint, type VolumePoint, type VolumeWorldToScene } from "./volumeRenderingModel";
import { retainMoleculeInstances, type MoleculeInstanceSlot } from "./moleculeVolumeResources";

export type VolumeMeshSurface = {
  id: string;
  positions: Float32Array;
  normals?: Float32Array;
  indices?: Uint32Array | Uint16Array;
  /** Linear RGB values, one triplet per vertex. */
  colors?: Float32Array;
  color: string;
  opacity: number;
  wireframe?: boolean;
  visible?: boolean;
};

export type VolumeLayerHandle = {
  canvas: HTMLCanvasElement;
  /** Raster extent in the shared SVG's untransformed camera coordinates. */
  bounds: { x: number; y: number; width: number; height: number };
  render: () => void;
  captureDataUrl: (scale?: number) => string;
};

export type MoleculeVolumeLayerProps = {
  width: number;
  height: number;
  projectedAtoms: MoleculeProjectedAtom[];
  sortedBonds: { bond: GeometryBond; from: MoleculeProjectedAtom; to: MoleculeProjectedAtom }[];
  atomAppearance: (point: MoleculeProjectedAtom) => { fill: string; stroke: string; classes: string };
  representation: MoleculeRepresentationMode;
  depthRange: MoleculeDepthRange;
  depthCueStrength?: number;
  showBondOrders?: boolean;
  bondDrawingMode?: MoleculeBondDrawingMode;
  bondThicknessScale?: number;
  background?: string;
  zoom?: number;
  surfaces: readonly VolumeMeshSurface[];
  worldToScene: VolumeWorldToScene;
  gridCorners?: readonly VolumePoint[];
  showGrid?: boolean;
  /** World-space half-plane: retain points for which normal·position + constant >= 0. */
  clipPlane?: { normal: [number, number, number]; constant: number } | null;
  onAtomSelect?: (event: any, point: MoleculeProjectedAtom) => void;
  onBondSelect?: (from: number, to: number) => void;
  dragDidMoveRef?: { current: boolean };
  onUnavailable: (message: string) => void;
  onReady?: (handle: VolumeLayerHandle | null) => void;
};

type SurfaceEntry = { source: VolumeMeshSurface; mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhongMaterial> };
type Runtime = {
  renderer: THREE.WebGLRenderer; scene: THREE.Scene; camera: THREE.OrthographicCamera;
  fields: THREE.Group; molecule: THREE.Group; grid: THREE.Group;
  meshes: Map<string, SurfaceEntry>; draw: () => void; resize: () => void;
  frame: number; disposed: boolean; moleculeSignature?: readonly unknown[];
  atoms?: MoleculeInstanceSlot<THREE.ShaderMaterial>; bonds?: MoleculeInstanceSlot<THREE.MeshPhongMaterial>;
  bondStyles?: { variant: string; values: Map<string, { color: string; dashed: boolean }> };
  gridSignature?: readonly unknown[];
};

// The same restrained core color and offset ellipses as MoleculeAtomSurface,
// rendered on instanced spheres so surfaces and atoms share a real depth buffer.
const atomVertexShader = `
attribute vec3 atomFill;
attribute vec3 atomStroke;
attribute vec3 atomLight;
varying vec3 vFill;
varying vec3 vStroke;
varying vec3 vLight;
varying vec3 vLocal;
void main() {
  vFill = atomFill; vStroke = atomStroke; vLight = atomLight; vLocal = position;
  gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(position, 1.0);
}`;
const atomFragmentShader = `
varying vec3 vFill;
varying vec3 vStroke;
varying vec3 vLight;
varying vec3 vLocal;
uniform float schematic;
void main() {
  vec2 p = vec2(vLocal.x, -vLocal.y);
  vec3 color = vFill;
  if (schematic < 0.5) {
    float shade = 1.0 - smoothstep(0.86, 1.03, length((p - vec2(0.28)) / vec2(0.48, 0.34)));
    float highlight = 1.0 - smoothstep(0.84, 1.04, length((p + vec2(0.34, 0.36)) / vec2(0.36, 0.22)));
    color = mix(color, vec3(0.0048, 0.0086, 0.0232), shade * vLight.x);
    color = mix(color, vec3(1.0), highlight * vLight.y);
  }
  float rim = smoothstep(1.0 - vLight.z, 1.0 - vLight.z * 0.25, length(p));
  gl_FragColor = vec4(mix(color, vStroke, rim), 1.0);
  #include <colorspace_fragment>
}`;

function disposeGroup(group: THREE.Group) {
  group.traverse(object => {
    if (object instanceof THREE.Mesh || object instanceof THREE.LineSegments) {
      if (object instanceof THREE.InstancedMesh) object.dispose();
      object.geometry.dispose();
      const materials = Array.isArray(object.material) ? object.material : [object.material];
      materials.forEach(material => material.dispose());
    }
  });
  group.clear();
}

function colorTriplet(value: string, target: Float32Array, offset: number, color: THREE.Color) {
  color.set(value);
  target[offset] = color.r; target[offset + 1] = color.g; target[offset + 2] = color.b;
}

function sameReferences(previous: readonly unknown[] | undefined, next: readonly unknown[]) {
  return previous?.length === next.length && next.every((value, index) => value === previous[index]);
}

function rebuildMolecule(runtime: Runtime, props: MoleculeVolumeLayerProps, host: SVGForeignObjectElement) {
  const count = props.projectedAtoms.length;
  runtime.atoms = retainMoleculeInstances(runtime.molecule, runtime.atoms, count, count > 4000 ? "compact" : "smooth", capacity => {
    const geometry = new THREE.SphereGeometry(1, count > 4000 ? 12 : 24, count > 4000 ? 8 : 16);
    for (const name of ["atomFill", "atomStroke", "atomLight"]) geometry.setAttribute(name, new THREE.InstancedBufferAttribute(new Float32Array(capacity * 3), 3).setUsage(THREE.DynamicDrawUsage));
    const material = new THREE.ShaderMaterial({ vertexShader: atomVertexShader, fragmentShader: atomFragmentShader, uniforms: { schematic: { value: props.representation === "schematic" ? 1 : 0 } } });
    return new THREE.InstancedMesh(geometry, material, capacity);
  });
  if (count && runtime.atoms) {
    const atoms = runtime.atoms.mesh, geometry = atoms.geometry;
    const fills = geometry.getAttribute("atomFill").array as Float32Array, strokes = geometry.getAttribute("atomStroke").array as Float32Array, lights = geometry.getAttribute("atomLight").array as Float32Array;
    atoms.material.uniforms.schematic.value = props.representation === "schematic" ? 1 : 0;
    const transform = new THREE.Object3D(), color = new THREE.Color();
    props.projectedAtoms.forEach((point, index) => {
      const appearance = props.atomAppearance(point);
      const selected = /(?:^|\s)selected(?:\s|$)/.test(appearance.classes), inspected = /(?:^|\s)inspected(?:\s|$)/.test(appearance.classes);
      colorTriplet(appearance.fill, fills, index * 3, color);
      colorTriplet(selected ? "#111827" : inspected ? "#f59e0b" : appearance.stroke, strokes, index * 3, color);
      lights[index * 3] = moleculeAtomDepthShadeOpacity(point, props.depthRange, props.depthCueStrength ?? 1);
      lights[index * 3 + 1] = moleculeAtomDepthHighlightOpacity(point, props.depthRange, props.depthCueStrength ?? 1);
      lights[index * 3 + 2] = Math.min(.35, (selected || inspected ? 3.1 : 1.65) * (point.displayScale ?? 1) / Math.max(.001, point.radius));
      const z = volumeScenePoint(props.worldToScene, [point.atom.xAng, point.atom.yAng, point.atom.zAng])[2];
      transform.position.set(point.x, -point.y, z);
      transform.scale.setScalar(point.radius); transform.updateMatrix(); atoms.setMatrixAt(index, transform.matrix);
    });
    for (const name of ["atomFill", "atomStroke", "atomLight"]) (geometry.getAttribute(name) as THREE.InstancedBufferAttribute).needsUpdate = true;
    atoms.instanceMatrix.needsUpdate = true;
  }
  const svg = host.ownerSVGElement;
  let probe: SVGLineElement | undefined;
  const segments: { from: THREE.Vector3; to: THREE.Vector3; radius: number; color: string }[] = [];
  const styleVariant = `${props.background}|${props.representation}`;
  if (runtime.bondStyles?.variant !== styleVariant) runtime.bondStyles = { variant: styleVariant, values: new Map() };
  const colorCache = runtime.bondStyles.values;
  for (const { bond, from, to } of props.sortedBonds) {
    const bondClass = moleculeBondClass(bond), key = `${bond.source}-${bondClass}`;
    let appearance = colorCache.get(key);
    if (!appearance) {
      if (!probe) {
        probe = document.createElementNS("http://www.w3.org/2000/svg", "line");
        probe.style.visibility = "hidden"; probe.style.pointerEvents = "none"; svg?.appendChild(probe);
      }
      probe.setAttribute("class", `molecule-bond molecule-bond-${bond.source} molecule-bond-order-${bondClass}`);
      const style = getComputedStyle(probe);
      appearance = { color: style.stroke === "none" ? (props.background === "dark" ? "#adb9c8" : "#657387") : style.stroke, dashed: style.strokeDasharray !== "none" && style.strokeDasharray !== "0px" };
      colorCache.set(key, appearance);
    }
    const fromZ = volumeScenePoint(props.worldToScene, [from.atom.xAng, from.atom.yAng, from.atom.zAng])[2];
    const toZ = volumeScenePoint(props.worldToScene, [to.atom.xAng, to.atom.yAng, to.atom.zAng])[2];
    const dx = to.x - from.x, dy = to.y - from.y, length = Math.hypot(dx, dy) || 1;
    const fraction = Math.max(0, Math.min(1, ((from.depth + to.depth) / 2 - props.depthRange.min) / props.depthRange.span));
    const displayScale = ((from.displayScale ?? 1) + (to.displayScale ?? 1)) / 2;
    const widthScale = props.representation === "schematic" || from.displayScale !== undefined ? 1 : .78 + Math.pow(fraction, .75) * .30;
    const width = moleculeBondWidth(props.showBondOrders && (props.bondDrawingMode ?? "clean") === "clean" ? bond.bondOrder : null, props.representation) * widthScale * Math.max(.55, Math.min(2.4, props.bondThicknessScale ?? 1)) * displayScale;
    moleculeBondSegmentOffsets(bond, props.showBondOrders ?? false, props.bondDrawingMode ?? "clean", props.representation).forEach((baseOffset, index) => {
      const offset = baseOffset * displayScale;
      const radius = (bondClass === "aromatic" && index === 1 ? Math.max(1.2 * displayScale, width * .56) : width) / 2;
      const start = new THREE.Vector3(from.x - dy / length * offset, -from.y - dx / length * offset, fromZ);
      const end = new THREE.Vector3(to.x - dy / length * offset, -to.y - dx / length * offset, toZ);
      const pieces = appearance!.dashed || bondClass === "aromatic" && index === 1 ? Math.max(2, Math.ceil(length / 11)) : 1;
      for (let part = 0; part < pieces; part++) segments.push({ from: start.clone().lerp(end, part / pieces), to: start.clone().lerp(end, (part + (pieces === 1 ? 1 : .6)) / pieces), radius, color: appearance!.color });
    });
  }
  probe?.remove();
  runtime.bonds = retainMoleculeInstances(runtime.molecule, runtime.bonds, segments.length, "cylinder", capacity => {
    const geometry = new THREE.CylinderGeometry(1, 1, 1, 10, 1);
    const material = new THREE.MeshPhongMaterial({ color: "#ffffff", shininess: 18, specular: "#252525" });
    const mesh = new THREE.InstancedMesh(geometry, material, capacity);
    mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 3), 3).setUsage(THREE.DynamicDrawUsage);
    return mesh;
  });
  if (segments.length && runtime.bonds) {
    const bonds = runtime.bonds.mesh;
    const transform = new THREE.Object3D(), up = new THREE.Vector3(0, 1, 0), direction = new THREE.Vector3(), color = new THREE.Color();
    segments.forEach((segment, index) => {
      direction.subVectors(segment.to, segment.from); const length = direction.length();
      transform.position.copy(segment.from).add(segment.to).multiplyScalar(.5);
      transform.quaternion.setFromUnitVectors(up, direction.normalize()); transform.scale.set(segment.radius, length, segment.radius);
      transform.updateMatrix(); bonds.setMatrixAt(index, transform.matrix); bonds.setColorAt(index, color.set(segment.color));
    });
    bonds.instanceMatrix.needsUpdate = true;
    if (bonds.instanceColor) bonds.instanceColor.needsUpdate = true;
  }
}

function updateSurfaces(runtime: Runtime, props: MoleculeVolumeLayerProps) {
  const live = new Set<string>();
  for (const surface of props.surfaces) {
    live.add(surface.id);
    let entry = runtime.meshes.get(surface.id);
    if (entry && (entry.source.positions !== surface.positions || entry.source.normals !== surface.normals || entry.source.indices !== surface.indices)) {
      runtime.fields.remove(entry.mesh); entry.mesh.geometry.dispose(); entry.mesh.material.dispose(); runtime.meshes.delete(surface.id); entry = undefined;
    }
    if (!entry) {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(surface.positions, 3));
      if (surface.indices) geometry.setIndex(new THREE.BufferAttribute(surface.indices, 1));
      if (surface.normals) geometry.setAttribute("normal", new THREE.BufferAttribute(surface.normals, 3)); else geometry.computeVertexNormals();
      geometry.computeBoundingSphere();
      const material = new THREE.MeshPhongMaterial({ side: THREE.DoubleSide, shininess: 38, specular: "#323c46" });
      const mesh = new THREE.Mesh(geometry, material); mesh.frustumCulled = false; runtime.fields.add(mesh);
      entry = { source: surface, mesh }; runtime.meshes.set(surface.id, entry);
    }
    const { mesh } = entry;
    if (surface.colors && mesh.geometry.getAttribute("color")?.array !== surface.colors) mesh.geometry.setAttribute("color", new THREE.BufferAttribute(surface.colors, 3));
    else if (!surface.colors && mesh.geometry.hasAttribute("color")) mesh.geometry.deleteAttribute("color");
    const vertexColors = !!surface.colors;
    if (mesh.material.vertexColors !== vertexColors) { mesh.material.vertexColors = vertexColors; mesh.material.needsUpdate = true; }
    mesh.material.color.set(vertexColors ? "#ffffff" : surface.color);
    mesh.material.opacity = Math.max(0, Math.min(1, surface.opacity));
    const transparent = mesh.material.opacity < .999;
    if (mesh.material.transparent !== transparent) { mesh.material.transparent = transparent; mesh.material.needsUpdate = true; }
    mesh.material.depthWrite = !mesh.material.transparent; mesh.material.wireframe = surface.wireframe ?? false;
    mesh.visible = surface.visible !== false && mesh.material.opacity > 0; entry.source = surface;
  }
  for (const [id, entry] of runtime.meshes) if (!live.has(id)) {
    runtime.fields.remove(entry.mesh); entry.mesh.geometry.dispose(); entry.mesh.material.dispose(); runtime.meshes.delete(id);
  }
  // Three's coordinates use upward Y; the Workbench's shared projection uses SVG Y.
  const matrix = new THREE.Matrix4().fromArray(Array.from(props.worldToScene));
  matrix.premultiply(new THREE.Matrix4().makeScale(1, -1, 1));
  runtime.fields.matrixAutoUpdate = false; runtime.fields.matrix.copy(matrix);
  const clippingPlanes = props.clipPlane ? [new THREE.Plane(new THREE.Vector3(...props.clipPlane.normal), props.clipPlane.constant).applyMatrix4(matrix)] : [];
  for (const entry of runtime.meshes.values()) {
    const changed = (entry.mesh.material.clippingPlanes?.length ?? 0) !== clippingPlanes.length;
    entry.mesh.material.clippingPlanes = clippingPlanes;
    if (changed) entry.mesh.material.needsUpdate = true;
  }
  const gridSignature = [props.showGrid, props.gridCorners, props.background];
  if (!sameReferences(runtime.gridSignature, gridSignature)) {
    disposeGroup(runtime.grid);
    runtime.gridSignature = gridSignature;
    if (props.showGrid && props.gridCorners?.length === 8) {
      const positions: number[] = [];
      // Binary-index corners: z changes fastest, then y, then x.
      for (let index = 0; index < 8; index++) for (const bit of [1, 2, 4]) if (!(index & bit)) positions.push(...props.gridCorners[index], ...props.gridCorners[index | bit]);
      const geometry = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
      runtime.grid.add(new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: props.background === "dark" ? "#c7d6e4" : "#687f94", transparent: true, opacity: .5, depthWrite: false })));
    }
  }
  runtime.grid.matrixAutoUpdate = false; runtime.grid.matrix.copy(matrix);
}

export function MoleculeVolumeLayer(props: MoleculeVolumeLayerProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null), hostRef = useRef<SVGForeignObjectElement>(null), runtimeRef = useRef<Runtime | null>(null);
  const latest = useRef(props); latest.current = props;
  const keyboardIndex = useRef(-1);
  const padding = useMemo(() => volumeLayerPadding(props.width, props.height, props.worldToScene, props.gridCorners), [props.width, props.height, props.worldToScene, props.gridCorners]);
  const paddingRef = useRef(padding); paddingRef.current = padding;

  useLayoutEffect(() => {
    const canvas = canvasRef.current, host = hostRef.current;
    if (!canvas || !host) return;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: "high-performance", preserveDrawingBuffer: true });
    } catch (error) { latest.current.onUnavailable(`The density scene needs WebGL 2. ${error instanceof Error ? error.message : String(error)}`); return; }
    renderer.setClearColor(0x000000, 0); renderer.outputColorSpace = THREE.SRGBColorSpace; renderer.localClippingEnabled = true;
    const scene = new THREE.Scene(), camera = new THREE.OrthographicCamera(0, props.width, 0, -props.height, .1, 100000);
    camera.position.set(0, 0, 40000);
    scene.add(new THREE.AmbientLight("#ffffff", 2));
    const key = new THREE.DirectionalLight("#ffffff", 2.2); key.position.set(-500, 700, 1000); scene.add(key);
    const rim = new THREE.DirectionalLight("#d1e1ff", .8); rim.position.set(400, -100, -700); scene.add(rim);
    const fields = new THREE.Group(), molecule = new THREE.Group(), grid = new THREE.Group(); scene.add(molecule, fields, grid);
    const runtime: Runtime = { renderer, scene, camera, fields, molecule, grid, meshes: new Map(), frame: 0, disposed: false, draw: () => {}, resize: () => {} };
    runtime.draw = () => {
      if (runtime.disposed) return;
      if (runtime.frame) cancelAnimationFrame(runtime.frame);
      runtime.frame = 0;
      try { renderer.render(scene, camera); canvas.dataset.renderedFrames = String(Number(canvas.dataset.renderedFrames ?? 0) + 1); }
      catch (error) { latest.current.onUnavailable(`Could not render this density scene: ${error instanceof Error ? error.message : String(error)}`); }
    };
    runtime.resize = () => {
      const { width, height } = latest.current, pad = paddingRef.current;
      const logicalWidth = width + 2 * pad, logicalHeight = height + 2 * pad;
      const ratio = volumeRasterRatio(canvas.getBoundingClientRect().width, logicalWidth, logicalHeight, window.devicePixelRatio || 1);
      // Do not resize/reallocate the drawing buffer on ordinary camera or color
      // updates. Its physical dimensions change only when the visible size does.
      const pixelWidth = Math.ceil(logicalWidth * ratio), pixelHeight = Math.ceil(logicalHeight * ratio);
      if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) renderer.setSize(pixelWidth, pixelHeight, false);
      camera.left = -pad; camera.right = width + pad; camera.top = pad; camera.bottom = -height - pad; camera.updateProjectionMatrix();
      if (!runtime.frame) runtime.frame = requestAnimationFrame(runtime.draw);
    };
    runtimeRef.current = runtime;
    const resizeObserver = new ResizeObserver(runtime.resize); resizeObserver.observe(host.ownerSVGElement ?? canvas);
    const contextLost = (event: Event) => { event.preventDefault(); latest.current.onUnavailable("The GPU context was lost. Reload the density view to restore the surface."); };
    canvas.addEventListener("webglcontextlost", contextLost);
    const handle: VolumeLayerHandle = {
      canvas,
      get bounds() { const pad = paddingRef.current; return { x: -pad, y: -pad, width: latest.current.width + pad * 2, height: latest.current.height + pad * 2 }; },
      render: runtime.draw,
      captureDataUrl: (scale = 1) => {
        const pad = paddingRef.current, width = latest.current.width + pad * 2, height = latest.current.height + pad * 2;
        // Re-render geometry at export resolution; never upscale a screen capture.
        const max = Math.min(renderer.capabilities.maxTextureSize, 8192);
        const ratio = Math.min(Math.max(1, scale) * Math.max(1, latest.current.zoom ?? 1), max / width, max / height, Math.sqrt(24000000 / (width * height)));
        try {
          renderer.setSize(Math.ceil(width * ratio), Math.ceil(height * ratio), false);
          runtime.draw(); return canvas.toDataURL("image/png");
        } finally { runtime.resize(); runtime.draw(); }
      }
    };
    latest.current.onReady?.(handle);
    return () => {
      latest.current.onReady?.(null); runtime.disposed = true; cancelAnimationFrame(runtime.frame); resizeObserver.disconnect(); canvas.removeEventListener("webglcontextlost", contextLost);
      disposeGroup(molecule); disposeGroup(fields); disposeGroup(grid); runtime.meshes.clear(); renderer.dispose(); runtimeRef.current = null;
    };
  }, []);

  useLayoutEffect(() => {
    const runtime = runtimeRef.current, host = hostRef.current;
    if (!runtime || !host) return;
    const signature = [props.projectedAtoms, props.sortedBonds, props.atomAppearance, props.representation, props.depthRange, props.depthCueStrength, props.showBondOrders, props.bondDrawingMode, props.bondThicknessScale, props.background, props.worldToScene];
    if (!sameReferences(runtime.moleculeSignature, signature)) { rebuildMolecule(runtime, props, host); runtime.moleculeSignature = signature; }
    updateSurfaces(runtime, props); runtime.resize();
    const canvas = canvasRef.current!;
    canvas.dataset.renderedAtoms = String(props.projectedAtoms.length); canvas.dataset.renderedBonds = String(props.sortedBonds.length);
    canvas.dataset.surfaceTriangles = String(props.surfaces.reduce((sum, mesh) => sum + (mesh.indices?.length ?? mesh.positions.length / 3) / 3, 0));
  }, [props.projectedAtoms, props.sortedBonds, props.atomAppearance, props.representation, props.depthRange, props.depthCueStrength, props.showBondOrders, props.bondDrawingMode, props.bondThicknessScale, props.background, props.worldToScene, props.surfaces, props.clipPlane, props.gridCorners, props.showGrid, props.width, props.height, props.zoom, padding]);

  useLayoutEffect(() => {
    const svg = hostRef.current?.ownerSVGElement, canvas = canvasRef.current;
    if (!svg || !canvas) return;
    const hit = (event: { clientX: number; clientY: number }) => {
      const matrix = (hostRef.current?.parentElement as unknown as SVGGraphicsElement | null)?.getScreenCTM();
      if (!matrix) return null;
      const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
      let winner: MoleculeProjectedAtom | null = null, depth = -Infinity;
      for (const atom of latest.current.projectedAtoms) {
        const distance2 = (point.x - atom.x) ** 2 + (point.y - atom.y) ** 2;
        if (distance2 <= atom.radius ** 2) {
          const z = volumeScenePoint(latest.current.worldToScene, [atom.atom.xAng, atom.atom.yAng, atom.atom.zAng])[2] + Math.sqrt(Math.max(0, atom.radius ** 2 - distance2));
          if (z > depth) { winner = atom; depth = z; }
        }
      }
      if (winner) return { atom: winner };
      for (let index = latest.current.sortedBonds.length - 1; index >= 0; index--) {
        const bond = latest.current.sortedBonds[index], dx = bond.to.x - bond.from.x, dy = bond.to.y - bond.from.y;
        const t = Math.max(0, Math.min(1, ((point.x - bond.from.x) * dx + (point.y - bond.from.y) * dy) / (dx * dx + dy * dy || 1)));
        if (Math.hypot(point.x - bond.from.x - t * dx, point.y - bond.from.y - t * dy) <= 5) return { bond };
      }
      return null;
    };
    const move = (event: PointerEvent) => { if (event.buttons) return; const item = hit(event); canvas.title = item?.atom ? `${item.atom.atom.row - 1}-${item.atom.atom.symbol}` : item?.bond ? `${item.bond.from.atom.row - 1}-${item.bond.from.atom.symbol} / ${item.bond.to.atom.row - 1}-${item.bond.to.atom.symbol}` : ""; };
    const leave = () => { canvas.title = ""; };
    const down = (event: PointerEvent) => { if (event.button !== 2 && hit(event)?.atom && latest.current.onAtomSelect) { canvas.focus({ preventScroll: true }); } };
    const click = (event: MouseEvent) => {
      if (latest.current.dragDidMoveRef?.current) return;
      const item = hit(event);
      if (item?.atom && latest.current.onAtomSelect) { event.stopPropagation(); latest.current.onAtomSelect(event, item.atom); }
      else if (item?.bond && latest.current.onBondSelect) { event.stopPropagation(); latest.current.onBondSelect(item.bond.from.atom.row, item.bond.to.atom.row); }
    };
    svg.addEventListener("pointermove", move, true); svg.addEventListener("pointerleave", leave); svg.addEventListener("pointerdown", down, true); svg.addEventListener("click", click, true);
    return () => { svg.removeEventListener("pointermove", move, true); svg.removeEventListener("pointerleave", leave); svg.removeEventListener("pointerdown", down, true); svg.removeEventListener("click", click, true); };
  }, []);

  return <foreignObject ref={hostRef} className="molecule-volume-layer" x={-padding} y={-padding} width={props.width + 2 * padding} height={props.height + 2 * padding} style={{ pointerEvents: "none" }}>
    <canvas ref={canvasRef} style={{ width: "100%", height: "100%", display: "block" }} tabIndex={0}
      aria-label={`Molecular density scene, ${props.projectedAtoms.length} atoms. Arrow keys select atoms; Enter inspects or measures.`}
      onContextMenu={event => event.preventDefault()}
      onKeyDown={event => {
        const atoms = props.projectedAtoms.slice().sort((a, b) => a.atom.row - b.atom.row);
        if (!atoms.length) return;
        if (["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) {
          event.preventDefault(); keyboardIndex.current = event.key === "Home" ? 0 : event.key === "End" ? atoms.length - 1 : keyboardIndex.current < 0 ? event.key === "ArrowRight" ? 0 : atoms.length - 1 : (keyboardIndex.current + (event.key === "ArrowRight" ? 1 : -1) + atoms.length) % atoms.length;
          event.currentTarget.setAttribute("aria-label", `Atom ${atoms[keyboardIndex.current].atom.row - 1}-${atoms[keyboardIndex.current].atom.symbol}; Enter to inspect or measure`);
        } else if ((event.key === "Enter" || event.key === " ") && keyboardIndex.current >= 0) { event.preventDefault(); props.onAtomSelect?.(event, atoms[Math.min(keyboardIndex.current, atoms.length - 1)]); }
      }} />
  </foreignObject>;
}
