import { useEffect, useSyncExternalStore } from "react";
import type { ComponentType } from "react";

/** Selection and render share the same code request. The promise holds no job data. */
export function lazySpecialist<Props extends object>(load: () => Promise<ComponentType<Props>>) {
  type Snapshot = "idle" | "loading" | "failed" | ComponentType<Props>;
  let snapshot: Snapshot = "idle";
  const listeners = new Set<() => void>();
  const getSnapshot = () => snapshot;

  function subscribe(listener: () => void) {
    listeners.add(listener);
    return () => { listeners.delete(listener); };
  }

  function publish(value: Snapshot) {
    snapshot = value;
    listeners.forEach(listener => listener());
  }

  function preload() {
    if (snapshot !== "idle") return;
    publish("loading");
    void load().then(publish, () => publish("failed"));
  }

  function Specialist(props: Props) {
    const view = useSyncExternalStore(subscribe, getSnapshot);
    useEffect(preload, []);
    if (view === "failed") {
      return <div className="opening-results-placeholder" role="alert">
        <h2>Could not load this analysis</h2>
        <button type="button" onClick={() => window.location.reload()}>Reload Workbench</button>
      </div>;
    }
    if (view === "idle" || view === "loading") {
      return <div className="opening-results-placeholder" role="status" aria-busy="true">
        <h2>Loading analysis</h2>
      </div>;
    }
    const View = view;
    return <View {...props} />;
  }

  return Object.assign(Specialist, { preload });
}
