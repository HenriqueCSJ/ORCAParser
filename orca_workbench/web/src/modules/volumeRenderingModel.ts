/** Column-major affine transform from Angstrom coordinates to viewer pixels. */
export type VolumeWorldToScene = readonly number[];
export type VolumePoint = readonly [number, number, number];

export function volumeScenePoint(matrix: VolumeWorldToScene, point: VolumePoint): [number, number, number] {
  return [
    matrix[0] * point[0] + matrix[4] * point[1] + matrix[8] * point[2] + matrix[12],
    matrix[1] * point[0] + matrix[5] * point[1] + matrix[9] * point[2] + matrix[13],
    matrix[2] * point[0] + matrix[6] * point[1] + matrix[10] * point[2] + matrix[14]
  ];
}

export function volumeLayerPadding(width: number, height: number, matrix: VolumeWorldToScene, corners: readonly VolumePoint[] = []) {
  let padding = 64;
  for (const corner of corners) {
    const [x, y] = volumeScenePoint(matrix, corner);
    if (Number.isFinite(x) && Number.isFinite(y)) padding = Math.max(padding, 32 - x, 32 - y, x - width + 32, y - height + 32);
  }
  // The parent SVG clips to its viewport; preserve a generous pan margin without
  // allocating unbounded offscreen textures for a mistakenly mismatched grid.
  return Math.ceil(Math.min(4096, padding));
}

export function volumeRasterRatio(cssWidth: number, logicalWidth: number, logicalHeight: number, devicePixelRatio: number) {
  const displayedRatio = Math.max(.1, cssWidth / Math.max(1, logicalWidth)) * Math.max(1, devicePixelRatio);
  const memoryRatio = Math.sqrt(8_000_000 / Math.max(1, logicalWidth * logicalHeight));
  return Math.max(.05, Math.min(2, displayedRatio, memoryRatio, 8192 / Math.max(logicalWidth, logicalHeight)));
}
