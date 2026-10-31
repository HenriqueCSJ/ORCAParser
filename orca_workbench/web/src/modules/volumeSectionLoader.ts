import type { VolumeSlice } from "./volumeModel";

export type SectionTarget = { key: string; path: string; body: Record<string, unknown>; label: string };
export type SectionLoadState = { slice: VolumeSlice | null; key: string; targetKey: string; pending: boolean; error: string };
export const EMPTY_SECTION_STATE: SectionLoadState = { slice: null, key: "", targetKey: "", pending: false, error: "" };

/** One active read and one replaceable target: movement never restarts a debounce.
 * Completed planes can advance the display during a long drag; their own labels
 * and values travel together. A newer cache hit always wins over an older read.
 */
export function createVolumeSectionLoader(
  read: (target: SectionTarget, signal: AbortSignal) => Promise<VolumeSlice>,
  changed: (state: SectionLoadState) => void,
  frame: (callback: () => void) => number = callback => requestAnimationFrame(callback),
  cancelFrame: (handle: number) => void = handle => cancelAnimationFrame(handle),
  limits = { entries: 24, bytes: 16 * 1024 * 1024 }
) {
  let state = { ...EMPTY_SECTION_STATE }, desired: (SectionTarget & { serial: number }) | null = null;
  let active: AbortController | null = null, scheduled: number | null = null, serial = 0, published = 0, disposed = false;
  const cache = new Map<string, { slice: VolumeSlice; bytes: number }>();
  let bytes = 0;
  const emit = (patch: Partial<SectionLoadState>) => { state = { ...state, ...patch }; if (!disposed) changed(state); };
  const remember = (key: string, slice: VolumeSlice) => {
    // Account conservatively for a UTF-16 base64 string, plus metadata.
    const size = slice.values.length * 2 + 4096;
    const old = cache.get(key); if (old) { bytes -= old.bytes; cache.delete(key); }
    if (size > limits.bytes) return;
    cache.set(key, { slice, bytes: size }); bytes += size;
    while (cache.size > limits.entries || bytes > limits.bytes) {
      const first = cache.keys().next().value!; bytes -= cache.get(first)!.bytes; cache.delete(first);
    }
  };
  const show = (target: SectionTarget & { serial: number }, slice: VolumeSlice) => {
    published = target.serial;
    // Reconfirming the same cached plane must not reset its probe or pin.
    const described = state.key === target.key && state.slice?.plane_label === target.label ? state.slice : { ...slice, plane_label: target.label };
    emit({ slice: described, key: target.key, pending: desired?.key !== target.key, error: "" });
  };
  const schedule = () => { if (!disposed && !active && desired && scheduled === null) scheduled = frame(pump); };
  function pump() {
    scheduled = null;
    if (disposed || active || !desired) return;
    const target = desired;
    const hit = cache.get(target.key);
    if (hit) { cache.delete(target.key); cache.set(target.key, hit); show(target, hit.slice); return; }
    if (state.key === target.key && state.slice) { show(target, state.slice); return; }
    const controller = new AbortController(); active = controller;
    read(target, controller.signal).then(slice => {
      if (disposed || controller.signal.aborted) return;
      remember(target.key, slice);
      const presentation = desired?.key === target.key ? desired : target;
      if (desired && presentation.serial >= published) show(presentation, slice);
    }).catch(cause => {
      if (disposed || controller.signal.aborted) return;
      if (desired?.key === target.key) emit({ pending: false, error: String(cause?.message ?? cause) });
    }).finally(() => {
      if (active !== controller) return;
      active = null;
      // Do not retry a failed target automatically. A new selection can retry it.
      if (!disposed && !controller.signal.aborted && desired && desired.key !== target.key) schedule();
    });
  }
  return {
    select(target: SectionTarget) {
      if (disposed) return;
      desired = { ...target, serial: ++serial };
      emit({ targetKey: target.key, pending: state.key !== target.key, error: "" });
      const hit = cache.get(target.key);
      if (hit) { cache.delete(target.key); cache.set(target.key, hit); show(desired, hit.slice); }
      else if (state.key === target.key && state.slice) show(desired, state.slice);
      else { emit({ pending: true }); schedule(); }
    },
    pause() {
      desired = null; active?.abort(); active = null;
      if (scheduled !== null) cancelFrame(scheduled); scheduled = null;
      emit({ pending: false, error: "" });
    },
    dispose() {
      disposed = true; desired = null; active?.abort(); active = null;
      if (scheduled !== null) cancelFrame(scheduled); scheduled = null;
      cache.clear(); bytes = 0;
    }
  };
}
