import type { GeometryAtom } from "../workbenchDomain";

type PairVisitor = (from: GeometryAtom, to: GeometryAtom) => void;

/** Visit nearby pairs in the same input order as a nested i/j loop. */
export function forEachMoleculeNeighborPair(
  atoms: GeometryAtom[],
  maximumDistance: number,
  visit: PairVisitor
) {
  // A little slack keeps a pair exactly on a cutoff in adjacent cells despite
  // floating-point division at cell boundaries. Scientific cutoffs stay exact.
  const cellSize = maximumDistance * (1 + Number.EPSILON * 8);
  const maximumDistanceSquared = cellSize * cellSize;
  const cells = new Map<string, number[]>();
  const positions: Array<[number, number, number]> = [];
  for (let index = 0; index < atoms.length; index += 1) {
    const atom = atoms[index];
    const position: [number, number, number] = [
      Math.floor(atom.xAng / cellSize),
      Math.floor(atom.yAng / cellSize),
      Math.floor(atom.zAng / cellSize)
    ];
    // Keep the previous numerical behavior for malformed or extreme inputs;
    // ordinary extracted geometries contain finite, moderate coordinates.
    if (!position.every((value) => Number.isSafeInteger(value) && Math.abs(value) < Number.MAX_SAFE_INTEGER / 4)) {
      visitAllPairs(atoms, visit);
      return;
    }
    positions.push(position);
    const key = position.join(":");
    const bucket = cells.get(key);
    if (bucket) bucket.push(index);
    else cells.set(key, [index]);
  }
  for (let index = 0; index < atoms.length; index += 1) {
    const [x, y, z] = positions[index];
    const neighbors: number[] = [];
    for (let dx = -1; dx <= 1; dx += 1) {
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dz = -1; dz <= 1; dz += 1) {
          const bucket = cells.get(`${x + dx}:${y + dy}:${z + dz}`);
          if (!bucket) continue;
          for (const neighbor of bucket) {
            if (neighbor > index) neighbors.push(neighbor);
          }
        }
      }
    }
    // Stable candidate ordering matters when distances tie and valence or
    // contact display limits select only some of those equal-strength pairs.
    neighbors.sort((left, right) => left - right);
    const from = atoms[index];
    for (const neighbor of neighbors) {
      const to = atoms[neighbor];
      const dx = from.xAng - to.xAng;
      const dy = from.yAng - to.yAng;
      const dz = from.zAng - to.zAng;
      if (dx * dx + dy * dy + dz * dz <= maximumDistanceSquared) visit(from, to);
    }
  }
}

function visitAllPairs(atoms: GeometryAtom[], visit: PairVisitor) {
  for (let index = 0; index < atoms.length; index += 1) {
    for (let next = index + 1; next < atoms.length; next += 1) visit(atoms[index], atoms[next]);
  }
}
