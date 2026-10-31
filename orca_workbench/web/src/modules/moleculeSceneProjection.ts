import {
  DEFAULT_MOLECULE_ROTATION
} from "../workbenchDomain";
import type {
  GeometryAtom,
  GeometryBond,
  MoleculeFitInset,
  MoleculeProjectedAtom,
  MoleculeProjection,
  MoleculeRadiusModel,
  MoleculeRepresentationMode,
  MoleculeRotation
} from "../workbenchDomain";
import {
  createMoleculePointProjector
} from "./moleculeViewerMath";
import {
  isCarbonAtom,
  isHydrogenAtom,
  moleculeAtomRadius
} from "./moleculeViewerModel";

/** A one-time camera fit, independent of subsequent molecular rotation. */
export type MoleculeFitFrame = Readonly<{
  referenceCenter: Readonly<{ x: number; y: number; z: number }>;
  scale: number;
  screenOffset: Readonly<{ x: number; y: number }>;
}>;

/**
 * Fit the current orientation once and retain its molecular pivot on screen.
 * Recreate the frame for an explicit fit or a viewport/projection change, not
 * for each drag. Geometry and density probes must share the same frame.
 */
export function createMoleculeFitFrame(
  referenceAtoms: GeometryAtom[],
  projection: MoleculeProjection,
  width: number,
  height: number,
  rotation: MoleculeRotation = DEFAULT_MOLECULE_ROTATION,
  fitInset: MoleculeFitInset | null = null,
  zoom = 1
): MoleculeFitFrame {
  const referenceCenter = moleculeCoordinateCenter(referenceAtoms);
  const projectPoint = createMoleculePointProjector(projection, rotation);
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const atom of referenceAtoms) {
    const centered = centeredAtomCoordinates(atom, referenceAtoms, referenceCenter);
    const point = projectPoint(centered.x, centered.y, centered.z);
    minX = Math.min(minX, point.x);
    maxX = Math.max(maxX, point.x);
    minY = Math.min(minY, point.y);
    maxY = Math.max(maxY, point.y);
  }
  if (!referenceAtoms.length) {
    minX = maxX = minY = maxY = 0;
  }
  const fitViewport = moleculeFitViewport(width, height, fitInset);
  const scale = Math.min(
    Math.max(1, fitViewport.width - (fitInset ? 104 : 140)) / (maxX - minX || 1),
    Math.max(1, fitViewport.height - (fitInset ? 82 : 120)) / (maxY - minY || 1)
  ) * clampMoleculeProjectionValue(zoom, 0.65, 1.8);
  return Object.freeze({
    referenceCenter: Object.freeze(referenceCenter),
    scale,
    screenOffset: Object.freeze({
      x: fitViewport.centerX - (minX + maxX) / 2 * scale,
      y: fitViewport.centerY + (minY + maxY) / 2 * scale
    })
  });
}

export function projectMoleculeAtoms(
  atoms: GeometryAtom[],
  projection: MoleculeProjection,
  width: number,
  height: number,
  rotation: MoleculeRotation = DEFAULT_MOLECULE_ROTATION,
  representation: MoleculeRepresentationMode = "ball-stick",
  zoom = 1,
  fitInset: MoleculeFitInset | null = null,
  radiusModel: MoleculeRadiusModel = "auto",
  fitReferenceAtoms: GeometryAtom[] | null = null,
  molecularSizing = false,
  fitFrame: MoleculeFitFrame | null = null
): MoleculeProjectedAtom[] {
  if (!atoms.length) {
    return [];
  }
  const referenceAtoms = fitReferenceAtoms?.length ? fitReferenceAtoms : atoms;
  const referenceCenter = fitFrame?.referenceCenter ?? moleculeCoordinateCenter(referenceAtoms);
  const projectPoint = createMoleculePointProjector(projection, rotation);
  const raw = atoms.map((atom) => {
    const centered = centeredAtomCoordinates(atom, referenceAtoms, referenceCenter);
    const point = projectPoint(centered.x, centered.y, centered.z);
    return { atom, ...point };
  });
  if (fitFrame) {
    // The retained camera owns fit/zoom. Only depth cues follow the current
    // orientation; no bounding-box adjustment may move or resize the scene.
    let depthMin = Infinity;
    let depthMax = -Infinity;
    for (const point of raw) {
      depthMin = Math.min(depthMin, point.depth);
      depthMax = Math.max(depthMax, point.depth);
    }
    const depthSpan = depthMax - depthMin || 1;
    const displayScale = molecularSizing ? fitFrame.scale / 50 : 1;
    return raw.map((point) => {
      const depthFraction = (point.depth - depthMin) / depthSpan;
      const radiusDepthScale = molecularSizing || representation === "schematic" ? 1 : 0.86 + depthFraction * 0.22;
      return {
        atom: point.atom,
        x: fitFrame.screenOffset.x + point.x * fitFrame.scale,
        y: fitFrame.screenOffset.y - point.y * fitFrame.scale,
        depth: point.depth,
        radius: moleculeAtomRadius(point.atom.symbol, representation, radiusModel) * radiusDepthScale * displayScale,
        ...(molecularSizing ? { displayScale } : {})
      };
    });
  }
  const referenceRaw = referenceAtoms === atoms ? raw : referenceAtoms.map((atom) => {
    const centered = centeredAtomCoordinates(atom, referenceAtoms, referenceCenter);
    return projectPoint(centered.x, centered.y, centered.z);
  });
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let depthMin = Infinity;
  let depthMax = -Infinity;
  for (const point of referenceRaw) {
    minX = Math.min(minX, point.x);
    maxX = Math.max(maxX, point.x);
    minY = Math.min(minY, point.y);
    maxY = Math.max(maxY, point.y);
    depthMin = Math.min(depthMin, point.depth);
    depthMax = Math.max(depthMax, point.depth);
  }
  const spanX = maxX - minX || 1;
  const spanY = maxY - minY || 1;
  const fitViewport = moleculeFitViewport(width, height, fitInset);
  const fitPaddingX = fitInset ? 104 : 140;
  const fitPaddingY = fitInset ? 82 : 120;
  const scale = Math.min(
    Math.max(1, fitViewport.width - fitPaddingX) / spanX,
    Math.max(1, fitViewport.height - fitPaddingY) / spanY
  ) * clampMoleculeProjectionValue(zoom, 0.65, 1.8);
  const depthSpan = depthMax - depthMin || 1;
  // Density bounds can be much larger than the molecular scaffold. Keep atom
  // radii and bond widths in that same coordinate scale instead of fixed pixels.
  const displayScale = molecularSizing ? scale / 50 : 1;
  return raw.map((point) => {
    const depthFraction = (point.depth - depthMin) / depthSpan;
    const radiusDepthScale = molecularSizing || representation === "schematic" ? 1 : 0.86 + depthFraction * 0.22;
    return {
      atom: point.atom,
      x: fitViewport.centerX + (point.x - (minX + maxX) / 2) * scale,
      y: fitViewport.centerY - (point.y - (minY + maxY) / 2) * scale,
      depth: point.depth,
      radius: moleculeAtomRadius(point.atom.symbol, representation, radiusModel) * radiusDepthScale * displayScale,
      ...(molecularSizing ? { displayScale } : {})
    };
  });
}

export function moleculeFitViewport(width: number, height: number, fitInset: MoleculeFitInset | null = null) {
  const left = clampMoleculeProjectionValue(fitInset?.left ?? 0, 0, width * 0.42);
  const right = clampMoleculeProjectionValue(fitInset?.right ?? 0, 0, width * 0.42);
  const top = clampMoleculeProjectionValue(fitInset?.top ?? 0, 0, height * 0.42);
  const bottom = clampMoleculeProjectionValue(fitInset?.bottom ?? 0, 0, height * 0.42);
  const fitWidth = Math.max(1, width - left - right);
  const fitHeight = Math.max(1, height - top - bottom);
  return {
    left,
    right,
    top,
    bottom,
    width: fitWidth,
    height: fitHeight,
    centerX: left + fitWidth / 2,
    centerY: top + fitHeight / 2
  };
}

export function clampMoleculeScenePan(pan: { x: number; y: number }, width: number, height: number, zoom: number) {
  const zoomExcess = Math.max(zoom - 1, 0);
  const limitX = width * (0.18 + zoomExcess * 0.34);
  const limitY = height * (0.18 + zoomExcess * 0.34);
  return {
    x: clampMoleculeProjectionValue(pan.x, -limitX, limitX),
    y: clampMoleculeProjectionValue(pan.y, -limitY, limitY)
  };
}

export function centeredAtomCoordinates(atom: GeometryAtom, atoms: GeometryAtom[], precomputedCenter: { x: number; y: number; z: number } | null = null) {
  const center = precomputedCenter ?? moleculeCoordinateCenter(atoms);
  return {
    x: atom.xAng - center.x,
    y: atom.yAng - center.y,
    z: atom.zAng - center.z
  };
}

function moleculeCoordinateCenter(atoms: GeometryAtom[]) {
  if (!atoms.length) return { x: 0, y: 0, z: 0 };
  return {
    x: atoms.reduce((sum, item) => sum + item.xAng, 0) / atoms.length,
    y: atoms.reduce((sum, item) => sum + item.yAng, 0) / atoms.length,
    z: atoms.reduce((sum, item) => sum + item.zAng, 0) / atoms.length
  };
}

export function hiddenHydrogenRows(
  atoms: GeometryAtom[],
  bonds: GeometryBond[],
  hideHydrogens: boolean,
  hideCarbonHydrogens: boolean
) {
  const hidden = new Set<number>();
  if (hideHydrogens) {
    for (const atom of atoms) {
      if (isHydrogenAtom(atom)) {
        hidden.add(atom.row);
      }
    }
  }
  if (hideCarbonHydrogens) {
    for (const bond of bonds) {
      const fromHydrogen = isHydrogenAtom(bond.from);
      const toHydrogen = isHydrogenAtom(bond.to);
      const fromCarbon = isCarbonAtom(bond.from);
      const toCarbon = isCarbonAtom(bond.to);
      if (fromHydrogen && toCarbon) {
        hidden.add(bond.from.row);
      }
      if (toHydrogen && fromCarbon) {
        hidden.add(bond.to.row);
      }
    }
  }
  return hidden;
}

function clampMoleculeProjectionValue(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}
