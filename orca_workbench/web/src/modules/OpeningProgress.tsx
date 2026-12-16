import { useEffect, useState } from "react";
import { AlertCircle, LoaderCircle } from "lucide-react";
import type { WorkbenchBatch, WorkbenchJob } from "../api";

export type OpeningActivity = { message: string; startedAt: number };

export function OpeningProgress({ intake, batch, selectedJob, loadingDetails, detailStartedAt, connectionLost }: {
  intake: OpeningActivity | null;
  batch: WorkbenchBatch | null;
  selectedJob: WorkbenchJob | null;
  loadingDetails: boolean;
  detailStartedAt: number;
  connectionLost: boolean;
}) {
  const running = batch && batch.status !== "finished";
  const job = running ? batch.jobs.find((item) => item.status === "running") ?? batch.jobs.find((item) => item.status === "queued") : null;
  const completed = batch?.jobs.filter((item) => item.status === "parsed" || item.status === "failed").length ?? 0;
  const failed = batch?.jobs.filter((item) => item.status === "failed").length ?? 0;
  const visible = Boolean(intake || running || loadingDetails);
  const [now, setNow] = useState(Date.now);
  const [receivedAt, setReceivedAt] = useState(Date.now);
  const elapsed = job?.progress?.elapsed_seconds ?? 0;
  useEffect(() => { setReceivedAt(Date.now()); }, [job?.id, elapsed]);
  useEffect(() => {
    if (!visible) return;
    setNow(Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [visible]);
  if (!visible) return null;

  const disconnected = !intake && Boolean(running && connectionLost);
  const title = intake?.message ?? (disconnected ? "Reconnecting to the Workbench…" : running
    ? job?.progress?.message ?? (job?.status === "queued" ? "Waiting to open output…" : job ? "Reading output and extracting calculation data…" : "Finishing batch…")
    : "Loading results into the Workbench…");
  const seconds = intake ? (now - intake.startedAt) / 1000 : running
    ? elapsed + (job?.status === "running" && !disconnected ? Math.max(0, now - receivedAt) / 1000 : 0)
    : (now - detailStartedAt) / 1000;
  const duration = Math.max(0, Math.floor(seconds));
  const time = duration >= 60 ? `${Math.floor(duration / 60)}m ${String(duration % 60).padStart(2, "0")}s` : `${duration}s`;
  const filename = intake ? null : running ? job?.name : selectedJob?.name;
  return <section className={`opening-progress${disconnected ? " connection-lost" : ""}`} aria-label="Output opening progress">
    {disconnected ? <AlertCircle size={22} aria-hidden="true" /> : <LoaderCircle className="opening-spinner" size={22} aria-hidden="true" />}
    <div className="opening-progress-copy">
      <strong role="status">{title}</strong>
      <div className="opening-progress-detail">
        {filename && <span className="opening-filename" title={filename}>{filename}</span>}
        <span>{disconnected ? "Progress is temporarily unavailable. Retrying automatically." : "Large outputs can take a while. You can keep using the Workbench."}</span>
      </div>
      {!intake && running && loadingDetails && <span className="opening-secondary">Also loading results for {selectedJob?.name}</span>}
    </div>
    <div className="opening-progress-meta">
      {!intake && running && batch.jobs.length > 1 && <span>{completed} of {batch.jobs.length} processed{failed ? ` · ${failed} failed` : ""}</span>}
      {!disconnected && <span className="opening-elapsed" aria-label={`Elapsed time ${time}`}>{time} elapsed</span>}
    </div>
    {!disconnected && <div className="opening-progress-track" aria-hidden="true"><span /></div>}
  </section>;
}
