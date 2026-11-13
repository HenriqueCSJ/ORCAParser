import { useEffect, useState } from "react";
import type { VolumeGenerationActivity } from "./volumeGenerationModel";

export function volumeGenerationActive(activity: VolumeGenerationActivity | null): boolean {
  return Boolean(activity && ["submitting", "queued", "running", "cancelling"].includes(activity.status));
}

/** One visible status for the existing generation task; no second polling loop. */
export function VolumeGenerationStatus({ activity, hasField, onDismiss, onReviewSource, onImport }: {
  activity: VolumeGenerationActivity;
  hasField: boolean;
  onDismiss: () => void;
  onReviewSource?: () => void;
  onImport?: () => void;
}) {
  const active = volumeGenerationActive(activity);
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (!active) return;
    setNow(Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [active, activity.startedAt]);
  const elapsed = Math.max(0, Math.floor(((activity.finishedAt ?? now) - activity.startedAt) / 1000));
  const title = {
    submitting: "Submitting volume…", queued: "Volume queued…", running: "Calculating volume…",
    cancelling: "Cancelling volume…", complete: "Volume ready", cancelled: "Generation cancelled", failed: "Generation failed"
  }[activity.status];
  const percent = activity.progress == null ? null : Math.floor(activity.progress * 100);
  return <section className={`volume-activity volume-activity-${activity.status}`} aria-label="Volume generation status">
    <div className="volume-activity-main">
      {active && <span className="volume-activity-spinner" aria-hidden="true" />}
      <div className="volume-activity-copy">
        <strong role="status" aria-live="polite">{title}</strong>
        <span>{activity.description}</span>
      </div>
      <span className="volume-activity-elapsed">Elapsed {Math.floor(elapsed / 60)}:{String(elapsed % 60).padStart(2, "0")}</span>
      {active ? <button type="button" disabled={activity.status === "cancelling"} onClick={activity.cancel}>{activity.status === "cancelling" ? "Cancelling…" : "Cancel generation"}</button>
        : <button type="button" aria-label="Dismiss volume generation status" onClick={onDismiss}>Dismiss</button>}
    </div>
    {active && <div className="volume-activity-meter">
      <progress aria-label="Volume calculation progress" max={1} value={activity.progress ?? undefined} />
      {percent != null && <b>{percent}%</b>}
    </div>}
    {activity.message && <p className="volume-activity-stage" role="status" aria-live="polite">{activity.message}</p>}
    {active && hasField && <p className="volume-activity-context">The current field remains displayed while this volume is calculated.</p>}
    {activity.error && <p className="volume-activity-error" role="alert">{activity.error}</p>}
    {activity.status === "failed" && <div className="volume-activity-recovery">
      {onReviewSource && <button type="button" onClick={onReviewSource}>Review generation source</button>}
      {onImport && <button type="button" onClick={onImport}>Import a CUBE</button>}
    </div>}
  </section>;
}
