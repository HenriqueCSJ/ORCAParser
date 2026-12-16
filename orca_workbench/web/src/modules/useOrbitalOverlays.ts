import { useEffect, useMemo, useRef, useState } from "react";
import { volumeRequest } from "./volumeModel";
import type { VolumeMeshResult, VolumeMetadata } from "./volumeModel";

export function useOrbitalOverlays(fields: VolumeMetadata[], cutoff: string, sign: string, step: number, enabled: boolean) {
  const cache = useRef(new Map<string, VolumeMeshResult>());
  const key = JSON.stringify([fields.map(field => field.id), cutoff, sign, step, enabled]);
  const cachedResults = () => Object.fromEntries(enabled ? fields.flatMap(field => {
    const result = cache.current.get(JSON.stringify([field.id, Number(cutoff), sign, step]));
    return result ? [[field.id, result]] : [];
  }) : []);
  const [state, setState] = useState<{ key: string; results: Record<string, VolumeMeshResult>; errors: Record<string, string>; pending: boolean }>({ key: "", results: {}, errors: {}, pending: false });
  useEffect(() => {
    const level = Number(cutoff);
    if (!enabled || !fields.length || !(level > 0) || !Number.isFinite(level)) {
      setState({ key, results: {}, errors: {}, pending: false });
      return;
    }
    const controller = new AbortController();
    setState({ key, results: cachedResults(), errors: {}, pending: true });
    // Serialize mesh requests to keep memory use bounded on large grids.
    const timer = window.setTimeout(async () => {
      for (const field of fields) {
        if (controller.signal.aborted) return;
        const cacheKey = JSON.stringify([field.id, level, sign, step]);
        try {
          let result = cache.current.get(cacheKey);
          if (!result) {
            const response = await volumeRequest<VolumeMeshResult>(`/${field.id}/mesh`, { isovalue: level, sign, step_size: step }, controller.signal);
            if (controller.signal.aborted) return;
            result = { ...response, requested_isovalue: level, requested_sign: sign };
            const encodedSize = (value: VolumeMeshResult) => value.meshes.reduce((total, item) => total + item.positions.length + item.normals.length + item.indices.length, 0);
            if (encodedSize(result) <= 32 * 1024 * 1024) {
              cache.current.set(cacheKey, result);
              while (cache.current.size > 12 || [...cache.current.values()].reduce((total, value) => total + encodedSize(value), 0) > 32 * 1024 * 1024) cache.current.delete(cache.current.keys().next().value!);
            }
          }
          const completed = result;
          setState(current => current.key === key ? { ...current, results: { ...current.results, [field.id]: completed } } : current);
        } catch (error) {
          if (controller.signal.aborted) return;
          setState(current => current.key === key ? { ...current, errors: { ...current.errors, [field.id]: (error as Error).message } } : current);
        }
      }
      if (!controller.signal.aborted) setState(current => current.key === key ? { ...current, pending: false } : current);
    }, 180);
    return () => { window.clearTimeout(timer); controller.abort(); };
    // The serialized key owns the exact field list and settings of this request.
  }, [key]);
  return useMemo(() => state.key === key ? state : { key, results: cachedResults(), errors: {}, pending: enabled && fields.length > 0 && Number(cutoff) > 0 }, [state, key]);
}
