export type SlicePoint = { x: number; y: number };
export type SliceSegment = { from: SlicePoint; to: SlicePoint };
export type SlicePlane = {
  origin: SlicePoint; u: SlicePoint; v: SlicePoint;
  spanU: number; spanV: number; shear: number; perpendicularSpan: number; angleDegrees: number;
  scale: number; left: number; top: number; width: number; height: number; viewWidth: number;
  worldOrigin: number[]; worldU: number[]; worldV: number[];
};

/** Preserve the Euclidean metric of the physical plane, including skew grids. */
export function buildVolumeSlicePlane(corners: readonly (readonly number[])[], availableWidth = 680): { ok: true; plane: SlicePlane } | { ok: false; reason: string } {
  if (!Array.isArray(corners) || corners.length !== 4 || corners.some(corner => !Array.isArray(corner) || corner.length !== 3 || corner.some(value => !Number.isFinite(value)))) return { ok: false, reason: "The section needs four finite three-dimensional corners." };
  const origin = Array.from(corners[0] as readonly number[]), u = origin.map((value, i) => corners[1][i] - value), v = origin.map((value, i) => corners[3][i] - value);
  const spanU = Math.hypot(...u), spanV = Math.hypot(...v), extent = Math.max(spanU, spanV);
  if (!Number.isFinite(extent)) return { ok: false, reason: "The section coordinate range exceeds supported finite geometry." };
  if (extent === 0 || Math.min(spanU, spanV) <= extent * 1e-10) return { ok: false, reason: "The section has a zero-length or degenerate grid axis." };
  const closureError = Math.hypot(...origin.map((value, i) => corners[2][i] - value - u[i] - v[i]));
  if (closureError > Math.max(1, extent) * 1e-7) return { ok: false, reason: "The section corners do not describe one affine grid plane." };
  const shear = u.reduce((sum, value, i) => sum + value * v[i], 0) / spanU;
  const cross = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const perpendicularSpan = Math.hypot(...cross) / spanU;
  if (!Number.isFinite(shear) || !Number.isFinite(perpendicularSpan)) return { ok: false, reason: "The section coordinate range exceeds supported finite geometry." };
  if (perpendicularSpan <= extent * 1e-8) return { ok: false, reason: "The section axes are collinear or too nearly collinear to display reliably." };
  const viewWidth = Math.max(360, Math.min(1200, Number.isFinite(availableWidth) && availableWidth > 0 ? availableWidth : 680));
  const plotWidth = viewWidth - 106;
  const scale = Math.min(plotWidth / (spanU + Math.abs(shear)), 470 / perpendicularSpan);
  if (!Number.isFinite(scale)) return { ok: false, reason: "The section coordinate range is too small to display reliably." };
  const width = (spanU + Math.abs(shear)) * scale, height = perpendicularSpan * scale;
  const left = 84 + (plotWidth - width) / 2, top = 76;
  return { ok: true, plane: {
    origin: { x: left - Math.min(0, shear) * scale, y: top + height },
    u: { x: spanU * scale, y: 0 }, v: { x: shear * scale, y: -perpendicularSpan * scale },
    spanU, spanV, shear, perpendicularSpan, angleDegrees: Math.atan2(perpendicularSpan, shear) * 180 / Math.PI,
    scale, left, top, width, height, viewWidth, worldOrigin: origin, worldU: u, worldV: v
  } };
}

/** Keep exported SVG notes readable without relying on external CSS or clipping text. */
export function volumeSliceWrapText(text: string, maxCharacters: number) {
  const limit = Math.max(12, Math.floor(maxCharacters)), lines: string[] = [];
  let line = "";
  for (const word of text.trim().split(/\s+/)) {
    if (line && line.length + word.length + 1 > limit) { lines.push(line); line = ""; }
    let remaining = word;
    while (remaining.length > limit) { if (line) { lines.push(line); line = ""; } lines.push(remaining.slice(0, limit)); remaining = remaining.slice(limit); }
    line += `${line ? " " : ""}${remaining}`;
  }
  if (line) lines.push(line);
  return lines;
}

export function volumeSliceScreenPoint(plane: SlicePlane, u: number, v: number): SlicePoint {
  return { x: plane.origin.x + u * plane.u.x + v * plane.v.x, y: plane.origin.y + u * plane.u.y + v * plane.v.y };
}

export function volumeSliceWorldPoint(plane: SlicePlane, u: number, v: number) {
  return plane.worldOrigin.map((value, index) => value + u * plane.worldU[index] + v * plane.worldV[index]);
}

export type SliceView = { zoom: number; panX: number; panY: number };
export type SliceColorScale = "linear" | "asinh";

export function volumeSliceViewPlane(plane: SlicePlane, view: SliceView): SlicePlane {
  const center = { x: plane.left + plane.width / 2, y: plane.top + plane.height / 2 };
  return { ...plane, origin: { x: center.x + (plane.origin.x - center.x) * view.zoom + view.panX, y: center.y + (plane.origin.y - center.y) * view.zoom + view.panY },
    u: { x: plane.u.x * view.zoom, y: plane.u.y * view.zoom }, v: { x: plane.v.x * view.zoom, y: plane.v.y * view.zoom }, scale: plane.scale * view.zoom };
}

/** Orthogonal projection onto the physical plane, expressed in its possibly skew basis. */
export function volumeSliceProjectPoint(plane: SlicePlane, point: readonly number[]) {
  if (point.length !== 3 || !point.every(Number.isFinite)) return null;
  const d = point.map((value, i) => value - plane.worldOrigin[i]), u = plane.worldU, v = plane.worldV;
  const dot = (a: readonly number[], b: readonly number[]) => a.reduce((sum, value, i) => sum + value * b[i], 0);
  const uu = dot(u, u), uv = dot(u, v), vv = dot(v, v), determinant = uu * vv - uv * uv;
  if (!(determinant > 0)) return null;
  const cross = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
  const normalLength = Math.hypot(...cross);
  const du = dot(d, u), dv = dot(d, v);
  return { u: (du * vv - dv * uv) / determinant, v: (dv * uu - du * uv) / determinant, signedDistance: dot(d, cross) / normalLength };
}

export function volumeSliceInSlab(distance: number, thickness: number) {
  return Number.isFinite(distance) && Number.isFinite(thickness) && thickness >= 0 && Math.abs(distance) <= thickness / 2 + 1e-10;
}

export function volumeSliceTransform(value: number, scale: SliceColorScale, softening: number) {
  if (scale === "linear") return value;
  const ratio = value / softening;
  return Number.isFinite(ratio) ? Math.asinh(ratio) : Math.sign(value) * (Math.log(Math.abs(value)) - Math.log(softening) + Math.LN2);
}

export function volumeSliceInverseTransform(value: number, scale: SliceColorScale, softening: number) {
  if (scale === "linear") return value;
  return Math.abs(value) < 700 ? softening * Math.sinh(value) : Math.sign(value) * Math.exp(Math.log(softening) + Math.abs(value) - Math.LN2);
}

/** Signed palettes place zero at their neutral midpoint, even for asymmetric bounds. */
export function volumeSliceColorFraction(value: number, low: number, high: number, scale: SliceColorScale, softening: number, diverging: boolean) {
  const v = volumeSliceTransform(Math.max(low, Math.min(high, value)), scale, softening);
  const lo = volumeSliceTransform(low, scale, softening), hi = volumeSliceTransform(high, scale, softening);
  if (diverging) {
    if (v < 0 && lo < 0) return .5 * (1 - v / lo);
    if (v > 0 && hi > 0) return .5 + .5 * v / hi;
    return .5;
  }
  return (v - lo) / (hi - lo);
}

export function volumeSliceLegendValue(fraction: number, low: number, high: number, scale: SliceColorScale, softening: number, diverging: boolean) {
  const lo = volumeSliceTransform(low, scale, softening), hi = volumeSliceTransform(high, scale, softening);
  const transformed = diverging && low < 0 && high > 0 ? fraction <= .5 ? lo * (1 - fraction * 2) : hi * (fraction * 2 - 1) : lo + (hi - lo) * fraction;
  return volumeSliceInverseTransform(transformed, scale, softening);
}

export function volumeSliceContourLevels(levels: readonly number[] | undefined, cutoff: number, includeZero: boolean) {
  const result = [...new Set((levels ?? [-cutoff, cutoff]).filter(value => Number.isFinite(value) && (levels !== undefined || value !== 0)))];
  if (includeZero && !result.includes(0)) result.push(0);
  return result.sort((a, b) => a - b);
}

export function volumeSliceProfile(values: ArrayLike<number>, width: number, height: number, plane: SlicePlane, probe: { col: number; row: number }, direction: "u" | "v") {
  if (width < 2 || height < 2 || values.length !== width * height || probe.col < 0 || probe.col >= width || probe.row < 0 || probe.row >= height) return [];
  const count = direction === "u" ? width : height, span = direction === "u" ? plane.spanU : plane.spanV;
  return Array.from({ length: count }, (_, index) => {
    const col = direction === "u" ? index : probe.col, row = direction === "v" ? index : probe.row;
    return { distance: index / (count - 1) * span, value: values[row * width + col], point: volumeSliceWorldPoint(plane, col / (width - 1), row / (height - 1)), col, row };
  });
}

export type SliceGridPoint = { col: number; row: number };

/** Display clipping describes finite retained samples, never transformed colors. */
export function volumeSliceRangeStats(values: ArrayLike<number>, low: number, high: number) {
  let finite = 0, missing = 0, below = 0, above = 0, minimum = Infinity, maximum = -Infinity;
  for (let i = 0; i < values.length; i++) {
    const value = values[i];
    if (!Number.isFinite(value)) { missing++; continue; }
    finite++; minimum = Math.min(minimum, value); maximum = Math.max(maximum, value);
    if (value < low) below++;
    if (value > high) above++;
  }
  return { finite, missing, below, above, minimum: finite ? minimum : null, maximum: finite ? maximum : null };
}

/** A pinned grid coordinate follows parallel sections of the same field only. */
export function volumeSliceSameFrame(a: { id?: unknown; width: number; height: number; units?: string; corners_angstrom: number[][] }, b: typeof a) {
  if (!a.id || a.id !== b.id || a.width !== b.width || a.height !== b.height || a.units !== b.units) return false;
  const previous = buildVolumeSlicePlane(a.corners_angstrom), next = buildVolumeSlicePlane(b.corners_angstrom);
  if (!previous.ok || !next.ok) return false;
  return ["worldU", "worldV"].every(key => {
    const u = previous.plane[key as "worldU" | "worldV"], v = next.plane[key as "worldU" | "worldV"];
    return Math.hypot(...u.map((value, i) => value - v[i])) <= Math.max(Math.hypot(...u), Math.hypot(...v)) * 1e-10;
  });
}

/** Bilinear interpolation uses only contributing samples; missing data is not zero. */
export function volumeSliceBilinearSample(values: ArrayLike<number>, width: number, height: number, point: SliceGridPoint) {
  const { col, row } = point;
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 2 || height < 2 || values.length !== width * height ||
      !Number.isFinite(col) || !Number.isFinite(row) || col < 0 || row < 0 || col > width - 1 || row > height - 1) return NaN;
  const x = Math.min(Math.floor(col), width - 2), y = Math.min(Math.floor(row), height - 2), fx = col - x, fy = row - y;
  const contributions = [[y * width + x, (1 - fx) * (1 - fy)], [y * width + x + 1, fx * (1 - fy)],
    [(y + 1) * width + x, (1 - fx) * fy], [(y + 1) * width + x + 1, fx * fy]];
  let value = 0;
  for (const [index, weight] of contributions) {
    if (weight === 0) continue;
    if (!Number.isFinite(values[index])) return NaN;
    value += values[index] * weight;
  }
  return value;
}

/** A two-point profile lies on this section and retains its physical metric. */
export function volumeSliceLineProfile(values: ArrayLike<number>, width: number, height: number, plane: SlicePlane,
  start: SliceGridPoint, end: SliceGridPoint, count = 160) {
  if (!Number.isInteger(count) || count < 2 || count > 2048 || width < 2 || height < 2 || values.length !== width * height ||
      [start, end].some(p => !Number.isFinite(p.col) || !Number.isFinite(p.row) || p.col < 0 || p.col > width - 1 || p.row < 0 || p.row > height - 1)) return [];
  const a = volumeSliceWorldPoint(plane, start.col / (width - 1), start.row / (height - 1));
  const b = volumeSliceWorldPoint(plane, end.col / (width - 1), end.row / (height - 1));
  const length = Math.hypot(...a.map((value, i) => b[i] - value));
  if (!(length > 0)) return [];
  return Array.from({ length: count }, (_, i) => {
    const fraction = i / (count - 1);
    const point = i === 0 ? start : i === count - 1 ? end : { col: start.col + (end.col - start.col) * fraction, row: start.row + (end.row - start.row) * fraction };
    return { distance: length * fraction, value: volumeSliceBilinearSample(values, width, height, point),
      point: volumeSliceWorldPoint(plane, point.col / (width - 1), point.row / (height - 1)), ...point };
  });
}

/** Fractional grid coordinates for in-plane endpoints; no edge extrapolation. */
export function volumeSliceGridPoint(plane: SlicePlane, point: SlicePoint, width: number, height: number): SliceGridPoint | null {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 2 || height < 2 || !Number.isFinite(point.x) || !Number.isFinite(point.y)) return null;
  const dx = point.x - plane.origin.x, dy = point.y - plane.origin.y;
  const determinant = plane.u.x * plane.v.y - plane.u.y * plane.v.x;
  const u = (dx * plane.v.y - dy * plane.v.x) / determinant, v = (dy * plane.u.x - dx * plane.u.y) / determinant;
  if (u < -1e-8 || u > 1 + 1e-8 || v < -1e-8 || v > 1 + 1e-8) return null;
  return { col: Math.max(0, Math.min(1, u)) * (width - 1), row: Math.max(0, Math.min(1, v)) * (height - 1) };
}

/** One label per level, kept inside the view and away from other labels. */
export function volumeSliceContourLabels(paths: { level: number; text: string; segments: SliceSegment[] }[], plane: SlicePlane, width: number, height: number) {
  const labels: { level: number; text: string; x: number; y: number; halfWidth: number }[] = [];
  for (const path of paths) {
    const halfWidth = path.text.length * 3.1 + 5;
    const candidates = path.segments.map(segment => volumeSliceScreenPoint(plane, (segment.from.x + segment.to.x) / (2 * (width - 1)), (segment.from.y + segment.to.y) / (2 * (height - 1))))
      .filter(p => p.x > plane.left + halfWidth && p.x < plane.left + plane.width - halfWidth && p.y > plane.top + 12 && p.y < plane.top + plane.height - 12)
      .sort((a, b) => Math.hypot(a.x - plane.left - plane.width / 2, a.y - plane.top - plane.height / 2) - Math.hypot(b.x - plane.left - plane.width / 2, b.y - plane.top - plane.height / 2));
    const candidate = candidates.find(p => labels.every(label => Math.abs(label.x - p.x) > label.halfWidth + halfWidth + 10 || Math.abs(label.y - p.y) > 22));
    if (candidate) labels.push({ level: path.level, text: path.text, ...candidate, halfWidth });
  }
  return labels;
}

export function volumeSliceProbe(plane: SlicePlane, point: SlicePoint, width: number, height: number) {
  const grid = volumeSliceGridPoint(plane, point, width, height);
  if (!grid) return null;
  const col = Math.round(grid.col), row = Math.round(grid.row);
  return { col, row, point: volumeSliceWorldPoint(plane, col / (width - 1), row / (height - 1)) };
}

/** Bilinear marching squares, with the asymptotic decider for saddle cells. */
export function volumeSliceContours(values: ArrayLike<number>, width: number, height: number, level: number): SliceSegment[] {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 2 || height < 2 || values.length !== width * height || !Number.isFinite(level)) return [];
  const segments: SliceSegment[] = [];
  const add = (from: SlicePoint, to: SlicePoint) => { if (Math.hypot(from.x - to.x, from.y - to.y) > 1e-12) segments.push({ from, to }); };
  for (let row = 0; row < height - 1; row++) for (let col = 0; col < width - 1; col++) {
    const f = [values[row * width + col] - level, values[row * width + col + 1] - level, values[(row + 1) * width + col + 1] - level, values[(row + 1) * width + col] - level];
    if (!f.every(Number.isFinite)) continue;
    const vertices = [{ x: col, y: row }, { x: col + 1, y: row }, { x: col + 1, y: row + 1 }, { x: col, y: row + 1 }];
    const intersections = new Map<number, SlicePoint>();
    for (let edge = 0; edge < 4; edge++) {
      const next = (edge + 1) % 4;
      if ((f[edge] >= 0) === (f[next] >= 0)) continue;
      const t = f[edge] / (f[edge] - f[next]);
      intersections.set(edge, { x: vertices[edge].x + t * (vertices[next].x - vertices[edge].x), y: vertices[edge].y + t * (vertices[next].y - vertices[edge].y) });
    }
    if (intersections.size === 2) { const points = Array.from(intersections.values()); add(points[0], points[1]); }
    else if (intersections.size === 4) {
      const determinant = f[0] * f[2] - f[1] * f[3];
      const tolerance = Number.EPSILON * 32 * Math.max(Math.abs(f[0] * f[2]), Math.abs(f[1] * f[3]));
      if (Math.abs(determinant) <= tolerance) {
        const mixed = f[0] - f[1] - f[3] + f[2];
        const saddle = { x: col + (f[0] - f[3]) / mixed, y: row + (f[0] - f[1]) / mixed };
        // The exact bilinear saddle has four branches, not either diagonal pair.
        for (const point of intersections.values()) add(point, saddle);
      } else {
        const pairs = determinant > 0 ? [[0, 1], [2, 3]] : [[0, 3], [1, 2]];
        for (const [a, b] of pairs) add(intersections.get(a)!, intersections.get(b)!);
      }
    }
  }
  return segments;
}
