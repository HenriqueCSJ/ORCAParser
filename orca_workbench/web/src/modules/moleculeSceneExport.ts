/**
 * Temporarily put a complete vector scene in the live SVG while its computed
 * styles are copied for export. The materializer must return a restoration
 * callback and undo any partial changes itself if materialization throws.
 */
export type MoleculeSceneExportMaterializer = (rasterScale?: number) => () => void;

type SceneExportRegistration = {
  materialize: MoleculeSceneExportMaterializer;
};

const sceneExports = new WeakMap<SVGElement, SceneExportRegistration>();
const materializedScenes = new WeakSet<SVGElement>();

/** Register the current scene; an old cleanup cannot remove a newer scene. */
export function registerMoleculeSceneExport(
  svg: SVGElement,
  materialize: MoleculeSceneExportMaterializer
): () => void {
  const registration = { materialize };
  sceneExports.set(svg, registration);
  return () => {
    if (sceneExports.get(svg) === registration) {
      sceneExports.delete(svg);
    }
  };
}

/** Run synchronous export work with vector geometry present, then restore it. */
export function withMaterializedMoleculeScene<T>(svg: SVGElement, serialize: () => T, rasterScale = 1): T {
  const registration = sceneExports.get(svg);
  if (!registration || materializedScenes.has(svg)) {
    return serialize();
  }

  materializedScenes.add(svg);
  try {
    const restore = registration.materialize(rasterScale);
    try {
      return serialize();
    } finally {
      restore();
    }
  } finally {
    materializedScenes.delete(svg);
  }
}
