import type { WorkbenchJob } from "../api";
import { ArrowRight, BookOpen, Box, ChevronRight, Clock3, ExternalLink, FileText, Files, FlaskConical, FolderOpen, Info, Monitor, Route, Terminal } from "lucide-react";

type HomeProps = {
  jobs: WorkbenchJob[];
  hasWorkspace: boolean;
  busy: boolean;
  pathText: string;
  onPathText: (value: string) => void;
  onOpenFiles: () => void;
  onOpenFolder: () => void;
  onLoadSamples: () => void;
  onDiscover: () => void;
  onOpenFields: () => void;
  onResume: (jobId?: string) => void;
};

const manual = "https://www.faccts.de/docs/orca/6.1/manual/";

export function WorkbenchHome({ jobs, hasWorkspace, busy, pathText, onPathText, onOpenFiles, onOpenFolder, onLoadSamples, onDiscover, onOpenFields, onResume }: HomeProps) {
  return (
    <main className="workbench-home" aria-label="Workbench home">
      <div className="home-content">
        <header className="home-introduction">
          <div>
            <p className="eyebrow">Your calculation workspace</p>
            <h2 tabIndex={-1}>What would you like to work on?</h2>
            <p>Explore ORCA results, inspect molecular fields, and take your analysis further.</p>
          </div>
          {hasWorkspace && <button className="home-resume" type="button" onClick={() => onResume()}>Return to workspace <ArrowRight aria-hidden="true" size={16} /></button>}
        </header>

        <section className="home-start" aria-labelledby="home-start-title">
          <h3 id="home-start-title">Start an analysis</h3>
          <div className="home-action-grid">
            <article className="home-action home-action-primary">
              <div className="home-action-heading"><span className="home-action-icon"><FileText aria-hidden="true" size={25} strokeWidth={1.6} /></span><span className="home-action-kind">Calculation outputs</span></div>
              <h4>Explore your results</h4>
              <p>Inspect structures, convergence, electronic states, and spectra from your ORCA outputs.</p>
              <div className="home-file-types" aria-label="Supported output formats"><span>.out</span><span>.log</span></div>
              <button type="button" disabled={busy} onClick={onOpenFiles} aria-describedby="home-files-hint">Open files <ArrowRight aria-hidden="true" size={16} /></button>
              <small id="home-files-hint" className="home-action-hint"><Info aria-hidden="true" size={14} /> Select several files at once.</small>
            </article>
            <article className="home-action home-action-folder">
              <div className="home-action-heading"><span className="home-action-icon"><FolderOpen aria-hidden="true" size={25} strokeWidth={1.6} /></span><span className="home-action-kind">Calculation folders</span></div>
              <h4>Open a calculation folder</h4>
              <p>Bring related outputs into one workspace and move easily between calculations.</p>
              <div className="home-file-types"><span>Folder + subfolders</span></div>
              <button type="button" disabled={busy} onClick={onOpenFolder} aria-describedby="home-folder-hint">Open folder <ArrowRight aria-hidden="true" size={16} /></button>
              <small id="home-folder-hint" className="home-action-hint"><Info aria-hidden="true" size={14} /> Outputs are found and parsed for you.</small>
            </article>
            <article className="home-action home-action-field">
              <div className="home-action-heading"><span className="home-action-icon"><Box aria-hidden="true" size={25} strokeWidth={1.6} /></span><span className="home-action-kind">Spatial fields</span></div>
              <h4>Explore molecular fields</h4>
              <p>View electron densities, spin densities, and orbitals as surfaces or sections.</p>
              <div className="home-file-types" aria-label="Supported field format"><span>.cube</span><span>.cub</span></div>
              <button type="button" onClick={onOpenFields} aria-describedby="home-fields-hint">Open field viewer <ArrowRight aria-hidden="true" size={16} /></button>
              <small id="home-fields-hint" className="home-action-hint"><Info aria-hidden="true" size={14} /> Start with a CUBE file; no output needed.</small>
            </article>
          </div>
          <div className="home-import-options">
            <details className="home-paths">
              <summary><ChevronRight className="home-disclosure-chevron" aria-hidden="true" size={15} /><Terminal aria-hidden="true" size={16} /><span>Open using file or folder paths</span></summary>
              <form onSubmit={event => { event.preventDefault(); onDiscover(); }}>
                <label htmlFor="home-output-paths">Local output files or folders, one per line</label>
                <textarea id="home-output-paths" value={pathText} onChange={event => onPathText(event.target.value)} placeholder="Paste paths from this computer" aria-describedby="home-path-hint" />
                <small id="home-path-hint">Use full paths from this computer. Folders include their subfolders.</small>
                <button type="submit" disabled={busy || !pathText.trim()}>Discover and open <ArrowRight aria-hidden="true" size={15} /></button>
              </form>
            </details>
            <button className="home-text-button" type="button" disabled={busy} onClick={onLoadSamples} title="Explore the example outputs available on this computer"><FlaskConical aria-hidden="true" size={16} />Load samples</button>
          </div>
        </section>

        <section className="home-session" aria-labelledby="home-session-title">
          <div className="home-section-heading">
            <h3 id="home-session-title"><Clock3 aria-hidden="true" size={18} />Current session</h3>
            <span>{jobs.length ? `${jobs.length} calculation${jobs.length === 1 ? "" : "s"}` : "No calculations open"}</span>
          </div>
          {jobs.length ? <>
            <div className="home-job-list">
              {jobs.map(job => <button className="home-job" type="button" key={job.id} onClick={() => onResume(job.id)}>
                <FileText className="home-job-icon" aria-hidden="true" size={20} />
                <span className="home-job-description"><strong>{job.name}</strong><span title={job.path}>{job.path}</span></span>
                <span className={`home-job-status ${job.status}`}>{job.status === "parsed" ? "Open analysis" : job.status === "failed" ? "Review error" : job.status}</span>
              </button>)}
            </div>
            <p className="home-session-note">This session stays available while this page is open. Reloading starts a new session.</p>
          </> : <div className="home-session-empty"><Files aria-hidden="true" size={27} strokeWidth={1.5} /><div><strong>Your calculations will appear here</strong><p>Open an output above, or load samples to get started.</p></div></div>}
        </section>

        <section className="home-future" aria-labelledby="home-future-title">
          <div className="home-section-heading"><h3 id="home-future-title"><Route aria-hidden="true" size={18} />Build calculations, too</h3><span className="home-planned">Planned</span></div>
          <p>A future input and workflow builder: place calculation steps on a canvas, connect their inputs and results, and export an ORCA Compound script.</p>
          <details>
            <summary>Explore the workflow direction</summary>
            <p>Start with an input generator, then connect calculations with explicit geometry and orbital dependencies. Loops, conditions, and reusable workflows would build on ORCA 6.1 Compound.</p>
            <p>Input generation and the visual builder are not available in this version.</p>
            <a href={`${manual}contents/workflowsautomatization/compound.html`} target="_blank" rel="noreferrer">Read about ORCA Compound <ExternalLink aria-hidden="true" size={12} /><span className="sr-only"> (opens in a new tab)</span></a>
          </details>
        </section>

        <footer className="home-footer"><span><Monitor aria-hidden="true" size={14} />Analysis runs on this computer.</span><a href={manual} target="_blank" rel="noreferrer"><BookOpen aria-hidden="true" size={14} />ORCA 6.1 manual <ExternalLink aria-hidden="true" size={12} /><span className="sr-only"> (opens in a new tab)</span></a></footer>
      </div>
    </main>
  );
}
