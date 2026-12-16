import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { VolumeMetadata } from "./volumeModel";
import { generatedOrbitalSelection, generationIsActive, generationKinds, generationPresets, generationRequest, generationRequests, generationSourceLabel, generationValidation, orbitalChannelLabel, sourceAvailabilityMessage } from "./volumeGenerationModel";
import type { FieldGenerationRequest, FieldGenerationTask, GeneratedFieldKind, GeneratedOrbitalSelection, NativeWavefunctionTool, NativeWavefunctionTools, OrbitalSelection, PrintedWavefunctions, VolumeGenerationActivity, WavefunctionSourceRoute } from "./volumeGenerationModel";
import { OrbitalSelectionControls } from "./OrbitalSelectionControls";
import "./volumeGeneration.css";

type WavefunctionSourceChoice = WavefunctionSourceRoute | "auto";

function SavedSourceOptions({ sources }: { sources: PrintedWavefunctions["sources"] }) {
  const groups = new Map<string, typeof sources>();
  for (const record of sources) {
    const label = !record.density_name ? "Orbital sets"
      : record.available_kinds.includes("electron-density") ? "Electron density records"
      : record.available_kinds.includes("spin-density") ? "Spin density records" : "Other saved records";
    const group = groups.get(label) ?? [];
    group.push(record);
    groups.set(label, group);
  }
  const labels = ["Electron density records", "Spin density records", "Orbital sets", "Other saved records"];
  return <>{labels.map(label => {
    const records = groups.get(label);
    return records && <optgroup key={label} label={label}>
      {records.map(record => <option key={record.mo_block_id} value={record.mo_block_id}>{generationSourceLabel(record)}</option>)}
    </optgroup>;
  })}</>;
}

type Run = {
  id: string | null; cancelled: boolean; ticket: number; startedAt: number; finishedAt: number | null; description: string;
  requests: FieldGenerationRequest[]; labels: string[]; index: number; completed: number; appendToScene: boolean;
  orbitalSelections: Array<GeneratedOrbitalSelection | null>;
};
export function VolumeGenerationControls({ jobId, resultRevision, discoverSaved, reviewRequested, onStart, onComplete, onActivity, onImport }: {
  jobId?: string | null;
  resultRevision?: number;
  discoverSaved: boolean;
  reviewRequested: boolean;
  onStart: () => number;
  onComplete: (field: VolumeMetadata, ticket: number, options?: { appendToScene: boolean }) => boolean;
  onActivity: (activity: VolumeGenerationActivity | null) => void;
  onImport: () => void;
}) {
  const [sources, setSources] = useState<PrintedWavefunctions | null>(null);
  const [sourceChoice, setSourceChoice] = useState<WavefunctionSourceChoice>(discoverSaved ? "saved" : "auto");
  const [printedChosen, setPrintedChosen] = useState(false);
  const [searchInstallations, setSearchInstallations] = useState(false);
  const [nativeTools, setNativeTools] = useState<NativeWavefunctionTools | null>(null);
  const [toolsLoading, setToolsLoading] = useState(false), [toolchainId, setToolchainId] = useState("");
  const [directory, setDirectory] = useState(""), [distro, setDistro] = useState("");
  const [installing, setInstalling] = useState(false), [installationError, setInstallationError] = useState("");
  const [sourceError, setSourceError] = useState("");
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const generationHeading = useRef<HTMLHeadingElement>(null);
  const sourceDetails = useRef<HTMLDetailsElement>(null);
  useLayoutEffect(() => {
    if (!reviewRequested) return;
    setAdvancedOpen(true);
    const details = sourceDetails.current;
    if (details) {
      details.open = true;
      details.querySelector("summary")?.focus();
    } else {
      generationHeading.current?.focus();
    }
  }, [reviewRequested]);
  const [loading, setLoading] = useState(false), [refresh, setRefresh] = useState(0);
  const [error, setError] = useState("");
  const [blockId, setBlockId] = useState("");
  const [kind, setKind] = useState<GeneratedFieldKind>("electron-density");
  const [orbitals, setOrbitals] = useState<OrbitalSelection[]>([]);
  const [shape, setShape] = useState<[string, string, string]>(["80", "80", "80"]);
  const [padding, setPadding] = useState("3"), [workers, setWorkers] = useState("4");
  const [task, setTask] = useState<FieldGenerationTask | null>(null);
  const [submitting, setSubmitting] = useState(false), [cancelling, setCancelling] = useState(false);
  const [queueActive, setQueueActive] = useState(false);
  const [completionNote, setCompletionNote] = useState("");
  const live = useRef(true), run = useRef<Run | null>(null), taskRef = useRef<FieldGenerationTask | null>(null);
  const callbacks = useRef({ onStart, onComplete, onActivity }); callbacks.current = { onStart, onComplete, onActivity };
  const source = sources?.sources.find(item => item.mo_block_id === blockId);
  const usable = Boolean(source?.available_kinds.length);
  const saved = sourceChoice === "saved";
  const binaryReader = nativeTools?.tools.find(item => item.id === "binary");
  const readerId = saved ? sources?.toolchain_id || toolchainId : "";
  const reader = nativeTools?.tools.find(item => item.id === readerId);
  const readerLabel = reader?.label ?? (readerId ? "Matching ORCA installation" : "");
  const fixedSavedDensity = saved && Boolean(source?.density_name) && source?.available_kinds.length === 1 && kind !== "orbital";
  const hidePreselectedDensityPicker = fixedSavedDensity && kind === "electron-density"
    && Boolean(source?.native_source_id && source.orbital_file) && sources?.job_id === jobId
    && sources?.sources.filter(item => item.available_kinds.includes("electron-density")).length === 1;
  const compactDensity = hidePreselectedDensityPicker && source?.density_context?.scope !== "state_averaged"
    && source?.density_context?.scope !== "state_specific";
  const findSaved = sourceChoice === "auto" && sources && !loading;
  const preferSaved = findSaved && !source?.available_kinds.includes("electron-density");
  // Sidecar evidence can arrive after a printed block has been suggested.
  // A manual choice or a submitted generation keeps its exact source.
  const checkSavedAutomatically = discoverSaved && sourceChoice === "auto" && !printedChosen;
  const request: FieldGenerationRequest = {
    job_id: jobId ?? "", mo_block_id: blockId, kind,
    shape: shape.map(Number) as [number, number, number], padding_angstrom: Number(padding), workers: Number(workers),
    ...(resultRevision !== undefined ? { result_revision: resultRevision } : {}),
    ...(saved ? { source_route: "saved", native_source_id: source?.native_source_id, toolchain_id: readerId || undefined } : {})
  };
  const requests = generationRequests(request, orbitals);
  const invalid = requests.length ? requests.map(item => generationValidation(item, source)).find(Boolean) ?? null : "Select one or more orbitals.";
  const active = queueActive || submitting || generationIsActive(task);
  const pointCount = request.shape.every(n => Number.isInteger(n) && n > 0) ? request.shape.reduce((total, n) => total * n, 1) : null;

  function clearSourceSelection() {
    setSources(null); setBlockId(""); setOrbitals([]); setSourceError(""); setLoading(false);
  }

  function chooseSourceRoute(choice: WavefunctionSourceChoice) {
    const next = choice === "auto" && discoverSaved ? "saved" : choice;
    if (next === sourceChoice && !(choice === "auto" && toolchainId)) return;
    clearSourceSelection();
    setPrintedChosen(false);
    if (choice === "auto") setToolchainId("");
    setSourceChoice(next);
  }

  useEffect(() => {
    if (checkSavedAutomatically) chooseSourceRoute("saved");
  }, [checkSavedAutomatically]);

  async function registerInstallation() {
    if (!directory.trim() || installing || active) return;
    setInstalling(true); setInstallationError("");
    try {
      const result = await generationRequest<{ tool: NativeWavefunctionTool }>("/native-tools", { method: "POST", body: { directory: directory.trim(), ...(distro.trim() ? { distro: distro.trim() } : {}) } });
      if (!live.current) return;
      setNativeTools(current => ({ tools: [...(current?.tools ?? []).filter(item => item.id !== result.tool.id), result.tool], diagnostics: current?.diagnostics ?? [] }));
      clearSourceSelection(); setToolchainId(result.tool.id); setRefresh(value => value + 1);
    } catch (cause) { if (live.current) setInstallationError((cause as Error).message); }
    finally { if (live.current) setInstalling(false); }
  }

  function receive(next: FieldGenerationTask, current: Run) {
    if (!live.current || run.current !== current || current.id !== next.id) return;
    // A poll dispatched before cancellation must not resurrect a terminal task.
    if (taskRef.current?.id === next.id && !generationIsActive(taskRef.current)) return;
    taskRef.current = next; setTask(next);
    if (next.status === "complete" && next.volume) {
      current.completed++;
      const orbitalSelection = current.orbitalSelections[current.index];
      const field = orbitalSelection ? { ...next.volume, source: { ...next.volume.source, orbital_selection: orbitalSelection } } : next.volume;
      const activated = callbacks.current.onComplete(field, current.cancelled ? -1 : current.ticket, { appendToScene: current.appendToScene });
      setCompletionNote(current.requests.length === 1
        ? current.cancelled ? "Generation finished before cancellation. The field was added without changing the active selection." : activated ? "Field generated and opened in the viewer." : "Field added. Your newer active-field selection was preserved."
        : `${current.completed} of ${current.requests.length} orbitals generated.${activated ? " Added to the shared view." : " Field retained; your current view was preserved."}`);
    }
    if (!generationIsActive(next)) {
      if (next.status === "complete" && next.volume && !current.cancelled && current.index + 1 < current.requests.length) {
        current.index++;
        void submitNext(current);
      } else {
        current.finishedAt ??= Date.now(); setQueueActive(false); setCancelling(false);
        if (current.requests.length > 1 && (current.cancelled || next.status !== "complete" || !next.volume)) {
          setCompletionNote(`${current.completed} of ${current.requests.length} orbitals generated. ${current.completed ? "Completed fields are retained. " : ""}The remaining selection was stopped.`);
        }
      }
    }
  }

  // Publish the existing task state to the visible instrument, even when these
  // source controls are hidden. Polling and cancellation remain owned here.
  useEffect(() => {
    const current = run.current;
    if (!current) { callbacks.current.onActivity(null); return; }
    const multiple = current.requests.length > 1;
    const status = cancelling && active ? "cancelling" : multiple && current.cancelled && !active ? "cancelled" : submitting && !task ? "submitting" : task?.status ?? "failed";
    const failure = error || (task?.status === "failed" ? task.error ?? "" : "");
    const stage = cancelling && active ? multiple ? "Stopping the current orbital; remaining orbitals will not start…" : "Waiting for the current field to stop…"
      : submitting && !task ? "Submitting field generation…"
      : completionNote || (status === "failed" && failure ? "" : task?.message || "The generation request could not be started.");
    const fraction = task?.status === "running" && Number.isFinite(task.progress) ? Math.max(0, Math.min(1, task.progress)) : null;
    callbacks.current.onActivity({
      jobId: jobId ?? null, resultRevision, status,
      progress: multiple && active ? (current.completed + (fraction ?? 0)) / current.requests.length : fraction,
      message: multiple && active ? `Orbital ${current.index + 1} of ${current.requests.length} · ${current.labels[current.index]} · ${stage}` : stage,
      description: current.description, startedAt: current.startedAt, finishedAt: current.finishedAt,
      error: failure,
      cancel: () => { if (live.current && run.current === current) void cancelRun(current); }
    });
  }, [jobId, resultRevision, task, submitting, cancelling, active, completionNote, error]);

  // A departing calculation must never keep a stale result callback or an orphaned calculation.
  // An in-flight POST is allowed to return its task ID so it can also be cancelled.
  useEffect(() => {
    live.current = true;
    return () => {
      live.current = false;
      const current = run.current;
      if (current) {
        current.cancelled = true;
        if (current.id && generationIsActive(taskRef.current)) void generationRequest(`/volumes/generations/${encodeURIComponent(current.id)}`, { method: "DELETE" }).catch(() => {});
      }
    };
  }, []);

  useEffect(() => {
    if (!jobId || !saved || nativeTools) return;
    const controller = new AbortController(); setToolsLoading(true); setSourceError("");
    generationRequest<NativeWavefunctionTools>(searchInstallations ? "/native-tools" : "/native-tools?discover=false", { signal: controller.signal })
      .then(result => { if (!controller.signal.aborted) { setNativeTools(result); setToolsLoading(false); } })
      .catch(cause => { if (!controller.signal.aborted) { setSourceError(cause.message); setNativeTools({ tools: [], diagnostics: [] }); setToolsLoading(false); } });
    return () => controller.abort();
  }, [jobId, saved, nativeTools, searchInstallations]);

  useEffect(() => {
    if (!jobId) { setSources(null); setLoading(false); return; }
    if (saved && (!nativeTools || toolsLoading)) return;
    if (saved && !nativeTools?.tools.length) { setSources({ job_id: jobId, sources: [], diagnostics: nativeTools?.diagnostics ?? [] }); setLoading(false); return; }
    const controller = new AbortController(); clearSourceSelection(); setLoading(true);
    const path = `/jobs/${encodeURIComponent(jobId)}/${saved ? "native-wavefunctions" : "wavefunctions"}`;
    const query = saved || resultRevision === undefined ? "" : `?revision=${resultRevision}`;
    generationRequest<PrintedWavefunctions>(path + query, {
      signal: controller.signal, ...(saved ? { method: "POST", body: {
        ...(toolchainId ? { toolchain_id: toolchainId } : {}),
        ...(resultRevision !== undefined ? { result_revision: resultRevision } : {})
      } } : {})
    })
      .then(result => {
        if (controller.signal.aborted) return;
        // Offer a uniquely determined electron-density source. Keep competing
        // states explicit, even when their labels or filenames look alike.
        const ready = result.sources.filter(item => item.available_kinds.length);
        const electronDensity = ready.filter(item => item.available_kinds.includes("electron-density"));
        const candidates = saved && electronDensity.length ? electronDensity : ready;
        const suggested = candidates.length === 1 &&
          (sourceChoice !== "auto" || electronDensity.length === 1) ? candidates[0] : undefined;
        if (result.job_id !== jobId) throw new Error("The source response belongs to a different calculation. Retry source reading.");
        if (saved && toolchainId && result.toolchain_id && result.toolchain_id !== toolchainId) {
          throw new Error("The selected reader did not return these records. Retry source reading.");
        }
        setSources(result);
        if (suggested) {
          setBlockId(suggested.mo_block_id);
          setKind(suggested.available_kinds.includes("electron-density") ? "electron-density" : suggested.available_kinds[0]);
        }
      })
      .catch(cause => { if (!controller.signal.aborted) setSourceError(cause.message); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [jobId, resultRevision, refresh, sourceChoice, toolchainId, nativeTools, toolsLoading]);

  useEffect(() => {
    if (!task || !generationIsActive(task)) return;
    const current = run.current;
    if (!current) return;
    const taskId = task.id;
    const controller = new AbortController(); let timer: number;
    async function poll() {
      try {
        const next = await generationRequest<FieldGenerationTask>(`/volumes/generations/${encodeURIComponent(taskId)}`, { signal: controller.signal });
        if (controller.signal.aborted || current!.id !== taskId) return;
        setError(""); receive(next, current!);
        if (generationIsActive(next) && current!.id === taskId && generationIsActive(taskRef.current)) timer = window.setTimeout(poll, 700);
      } catch (cause) {
        if (!controller.signal.aborted && current!.id === taskId) {
          setError(`Progress connection: ${(cause as Error).message} Retrying; you can still cancel.`);
          timer = window.setTimeout(poll, 2500);
        }
      }
    }
    timer = window.setTimeout(poll, 350);
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [task?.id, task?.status]);

  async function cancelRun(current: Run) {
    if (!live.current || run.current !== current || current.finishedAt !== null) return;
    current.cancelled = true; setCancelling(true);
    if (!current.id) return;
    const taskId = current.id;
    try {
      const next = await generationRequest<FieldGenerationTask>(`/volumes/generations/${encodeURIComponent(taskId)}`, { method: "DELETE" });
      receive(next, current);
      if (live.current && run.current === current) setError("");
    } catch (cause) {
      if (live.current && run.current === current) { setError(`Cancellation was not confirmed: ${(cause as Error).message}`); setCancelling(false); }
    }
  }

  async function submitNext(current: Run) {
    const index = current.index;
    current.id = null; taskRef.current = null; setTask(null); setSubmitting(true); setError(""); setCompletionNote("");
    try {
      const next = await generationRequest<FieldGenerationTask>("/volumes/generate", { method: "POST", body: current.requests[index] });
      current.id = next.id;
      if (!live.current || run.current !== current) {
        if (generationIsActive(next)) await generationRequest(`/volumes/generations/${encodeURIComponent(next.id)}`, { method: "DELETE" });
        return;
      }
      receive(next, current);
      if (current.cancelled && generationIsActive(next)) await cancelRun(current);
    } catch (cause) {
      if (live.current && run.current === current) {
        current.finishedAt ??= Date.now(); setQueueActive(false); setError((cause as Error).message); setCancelling(false);
        if (current.requests.length > 1) setCompletionNote(`${current.completed} of ${current.requests.length} orbitals generated. ${current.completed ? "Completed fields are retained. " : ""}The remaining selection was stopped.`);
      }
    } finally { if (live.current && run.current === current && current.index === index) setSubmitting(false); }
  }

  async function generate() {
    if (invalid || loading || installing || active || (run.current && run.current.finishedAt === null)) return;
    if (!saved) setPrintedChosen(true);
    const property = generationKinds.find(([value]) => value === kind)?.[1] ?? kind;
    const labels = requests.map(item => {
      const channel = source?.channels.find(value => value.id === item.channel);
      return item.kind === "orbital" ? `${channel ? orbitalChannelLabel(channel) : item.channel} MO ${item.orbital_index}` : property;
    });
    const current: Run = { id: null, cancelled: false, ticket: callbacks.current.onStart(), startedAt: Date.now(), finishedAt: null,
      requests, labels, index: 0, completed: 0, appendToScene: kind === "orbital" && requests.length > 1,
      orbitalSelections: requests.map(item => generatedOrbitalSelection(item, source)),
      description: [requests.length > 1 ? `${requests.length} orbital amplitudes` : labels[0],
        saved && source ? generationSourceLabel(source) : blockId.replace("mo-block-", "Block "), readerLabel, shape.join(" × ")].filter(Boolean).join(" · ") };
    run.current = current; setQueueActive(true);
    await submitNext(current);
  }

  const savedAction = findSaved && <button type="button" className={!sources.sources.length ? "volume-primary" : undefined}
    disabled={active} onClick={() => chooseSourceRoute("saved")}>Find saved density</button>;
  const readerPicker = saved && nativeTools && nativeTools.tools.length > 0 && <label>
    {binaryReader ? "Saved wavefunction reader" : "ORCA installation"}
    <select aria-label={binaryReader ? "Saved wavefunction reader" : "Saved wavefunction ORCA installation"}
      value={toolchainId} disabled={active || installing || loading}
      onChange={event => { clearSourceSelection(); setInstallationError(""); setToolchainId(event.target.value); }}>
      <option value="">{binaryReader ? "Automatic · binary first" : "Automatic · match calculation"}</option>
      {nativeTools.tools.map(item => <option key={item.id} value={item.id}>
        {item.label}{item.version ? " · " + item.version : ""} · {item.transport}
      </option>)}
    </select>
  </label>;
  const sourcePicker = (sources?.sources.length || sourceChoice === "printed") ? <label>
    {saved ? "Saved density or orbitals" : "Orbital block"}
    <select aria-label={saved ? "Saved wavefunction source" : "Printed MO block"} value={blockId} disabled={loading || active} onChange={event => {
      if (!saved) setPrintedChosen(true);
      setBlockId(event.target.value); setOrbitals([]);
      const next = sources?.sources.find(item => item.mo_block_id === event.target.value);
      if (next && !next.available_kinds.includes(kind)) setKind(next.available_kinds[0] ?? "electron-density");
    }}>
      <option value="">{saved ? "Choose a saved record" : "Choose a source block"}</option>
      {saved ? <SavedSourceOptions sources={sources?.sources ?? []} /> : sources?.sources.map(item => <option key={item.mo_block_id} value={item.mo_block_id}>{generationSourceLabel(item)}</option>)}
    </select>
  </label> : null;

  return <div className="volume-generation" aria-label="Generate field from wavefunction">
    <h4 ref={generationHeading} tabIndex={-1}>Generate from this calculation</h4>
    {!jobId ? <p>Select a parsed calculation to generate a field from its ORCA output.</p> : <>
      {saved && toolsLoading && <p role="status"><span className="volume-activity-spinner" aria-hidden="true" />Checking saved wavefunction readers…</p>}
      {loading && <p role="status"><span className="volume-activity-spinner" aria-hidden="true" />{saved ? "Finding saved density and orbital records…" : "Checking printed MO and basis data…"}</p>}
      {saved && sources?.sources.length && readerLabel ? <p className="volume-generation-source">Reader · {readerLabel}</p> : null}
      {preferSaved && !checkSavedAutomatically && <div className="volume-source-unavailable">
        {!sources.sources.length && <p>Look for the matching density records saved beside this output.</p>}
        {savedAction}
      </div>}
      {!hidePreselectedDensityPicker && !checkSavedAutomatically && sourcePicker}
      {source && !fixedSavedDensity && <p className="volume-generation-source">{[source.reference_type, source.channels.map(item => item.spin === "alpha" ? "α" : item.spin === "beta" ? "β" : item.spin).join(" / "), usable ? "data available" : "needs attention"].filter(Boolean).join(" · ")}</p>}
      {source?.density_context && !compactDensity && <p className="volume-generation-info"><strong>{source.density_context.label}</strong><br />{saved ? source.density_context.scope === "state_averaged" ? "Uses the saved state ensemble identified by this source." : source.density_context.scope === "state_specific" ? "Uses the saved state identified by this source." : "Uses this exact saved source; a state or ensemble is not inferred from its filename." : <>{source.density_context.scope === "state_averaged" ? "Uses the printed weighted state ensemble, not an individual root. " : "Uses the matched selected-state density. "}Available density fields use their full CAS matrices.</>}</p>}
      {source?.representation_note && <p className="volume-generation-diagnostic">{source.representation_note}</p>}
      {sources && !sources.sources.length && sourceChoice !== "auto" && <div className="volume-source-unavailable" role="status">
        <strong>{saved ? nativeTools?.tools.length ? "No usable saved wavefunction found" : "No saved wavefunction reader available" : "No printed orbital coefficients found"}</strong>
        <p>{saved ? nativeTools?.tools.length ? "Keep the matching orbital and density files beside the output. Check Source details for diagnostics." : "Retry reader discovery or choose an ORCA directory under ORCA installation settings." : "Use Saved wavefunction to read the orbital and density files next to this output."}</p>
        {saved && <button type="button" disabled={installing} onClick={() => chooseSourceRoute("printed")}>Use printed output</button>}
        <button type="button" onClick={onImport}>Import a grid instead</button>
      </div>}
      {source && !usable && <div className="volume-source-unavailable" role="status"><strong>This block cannot generate a field yet</strong><p>{sourceAvailabilityMessage(source)}</p><p>{sources?.sources.some(item => item.mo_block_id !== blockId && item.available_kinds.length) ? "Choose another available orbital block above, keeping its calculation state in mind." : "Check the source details below. You can also import a grid generated from the matching wavefunction."}</p><button type="button" onClick={onImport}>Import a grid instead</button></div>}
      {usable && <>
      {fixedSavedDensity ? <p className="volume-generation-fixed-quantity">
        <strong>{kind === "electron-density" ? "Electron density" : "Spin density · α − β"}</strong>
        {hidePreselectedDensityPicker && source && <span>{generationSourceLabel(source)}</span>}
        <span>{shape.join(" × ")} sampling grid</span>
      </p> : <label>Property<select aria-label="Generated field property" value={kind} disabled={active} onChange={event => {
        if (!saved) setPrintedChosen(true);
        setKind(event.target.value as GeneratedFieldKind);
      }}>{generationKinds.filter(([value]) => source!.available_kinds.includes(value)).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select></label>}
      {!source!.available_kinds.includes("spin-density") && source!.available_kinds.includes("orbital") && <p className="volume-generation-info">{source!.reference_type === "CASSCF" || saved ? "A matched spin-density source is required; total natural-orbital occupations alone do not determine spin density." : "Spin density is unavailable for this source. See Source details for its reported capabilities."}</p>}
      {kind === "spin-density" && <p className="volume-generation-info">{saved ? "α − β electron density from the selected saved ORCA spin-density record." : <>{source!.density_context ? "α − β electron density from the full printed CAS spin matrix, including off-diagonal terms. " : "α − β electron density from this printed orbital block. "}It can differ from ORCA’s saved binary density; normalization alone does not establish that they are identical.</>}</p>}
      {kind === "orbital" && <OrbitalSelectionControls key={`${sourceChoice}:${blockId}`} channels={source!.channels} selected={orbitals} disabled={active} onChange={setOrbitals} />}
      {invalid && !active && <p className="volume-generation-hint">{invalid}</p>}
      <button type="button" className="volume-primary" disabled={Boolean(invalid) || active || loading || installing} onClick={generate}>{active ? <><span className="volume-activity-spinner" aria-hidden="true" />{cancelling ? "Cancelling…" : "Calculating volume…"}</> : kind === "orbital" && requests.length > 1 ? `Generate ${requests.length} orbitals` : hidePreselectedDensityPicker ? "Generate electron density" : "Generate field"}</button>
      {kind === "orbital" && requests.length > 1 && !active && <p className="volume-generation-info">Orbitals are calculated one at a time and added to the same view as they finish.</p>}
      </>}
      {!checkSavedAutomatically && !source && sources?.sources.length ? <p className="volume-generation-hint">{saved ? "Choose the density record or orbital set you want to use." : "Choose an orbital block to see the fields it can generate."}</p> : null}
      {!preferSaved && !checkSavedAutomatically && savedAction}
      {hidePreselectedDensityPicker && <button type="button" className="volume-generation-advanced"
        aria-expanded={advancedOpen} aria-controls="volume-generation-advanced-options" onClick={() => setAdvancedOpen(open => !open)}>Advanced settings</button>}
      <div id="volume-generation-advanced-options" hidden={hidePreselectedDensityPicker && !advancedOpen && !reviewRequested} className="volume-generation">
        {usable && <details className="volume-generation-grid-details">
          <summary>Grid settings</summary>
          <p>Sampling grid · {shape.join(" × ")} · {padding || "?"} Å padding · {workers} CPU workers</p>
          <fieldset disabled={active} className="volume-generation-grid">
            <div className="volume-generation-presets" role="group" aria-label="Generation grid presets">{generationPresets.map(preset => <button key={preset.name} type="button" aria-pressed={shape.every(n => n === String(preset.points))} onClick={() => setShape([String(preset.points), String(preset.points), String(preset.points)])}>{preset.name}<span>{preset.points}³</span></button>)}</div>
            <details className="volume-generation-grid-details"><summary>Grid dimensions & resources</summary>
              <div className="volume-generation-axes">{["X", "Y", "Z"].map((axis, index) => <label key={axis}>{axis} points<input aria-label={`Generated grid ${axis} points`} type="number" min={8} max={192} step={1} value={shape[index]} onChange={event => setShape(current => current.map((value, i) => i === index ? event.target.value : value) as [string, string, string])} /></label>)}</div>
              <p>{pointCount == null ? "Enter grid dimensions." : `${pointCount.toLocaleString()} points · ${(pointCount * 8 / 1048576).toFixed(1)} MiB field array`}</p>
              <label>Padding on each side / Å<input aria-label="Generated grid padding" type="number" min={.1} max={20} step={.5} value={padding} onChange={event => setPadding(event.target.value)} /></label>
              <label>CPU workers<select aria-label="Generation CPU workers" value={workers} onChange={event => setWorkers(event.target.value)}>{Array.from({ length: 8 }, (_, i) => <option key={i + 1} value={i + 1}>{i + 1}</option>)}</select></label>
              <p>Padding surrounds the selected geometry on each side. The field-array size excludes calculation workspace.</p>
            </details>
          </fieldset>
        </details>}
        <details className="volume-generation-source-details volume-generation-route">
          <summary>Source options</summary>
          <label>Wavefunction source<select aria-label="Wavefunction source" value={sourceChoice} disabled={active || installing} onChange={event => chooseSourceRoute(event.target.value as WavefunctionSourceChoice)}>
            <option value="auto">Automatic</option><option value="printed">Printed output</option><option value="saved">Saved wavefunction</option>
          </select></label>
          {binaryReader && readerPicker}
          {hidePreselectedDensityPicker && sourcePicker}
        </details>
        {sources && <details ref={sourceDetails} className="volume-generation-source-details"><summary>Source details</summary>
          {source && <p>{saved ? `Saved orbital file: ${source.orbital_file ?? "not reported"}.${source.density_name ? ` Density record: ${source.density_name}.` : ""}` : `ORCA output line ${source.source_line}.`} Source status: {source.status.replace(/_/g, " ")}.</p>}
          {compactDensity && source?.density_context && <p>The saved record does not identify a state or ensemble.</p>}
          {source?.channels.map(item => <p key={item.id}>{item.spin}: {item.orbital_count ?? item.mo_indices.length} orbitals{item.ao_count != null ? `, ${item.ao_count} basis functions` : ""}{item.status ? `, ${item.status}` : ""}{item.missing_coefficient_count ? `, ${item.missing_coefficient_count} missing coefficients` : ""}.</p>)}
          {[...new Set([...(sources.diagnostics ?? []), ...(source?.diagnostics ?? []), ...(source?.channels.flatMap(item => item.diagnostics ?? []) ?? [])])].map((message, index) => <p key={index}>{message}</p>)}
          {!loading && !active && <button type="button" className="volume-generation-refresh" onClick={() => setRefresh(value => value + 1)}>Refresh source availability</button>}
        </details>}
        {saved && <details className="volume-generation-source-details"><summary>ORCA installation settings</summary>
            <div className="volume-generation">
              {!binaryReader && readerPicker}
              <p>{binaryReader ? "Optional for formats the binary reader supports. Add an ORCA installation for other formats." : "Use an installed ORCA directory if automatic discovery does not find the required version."}</p>
              <label>ORCA directory<input aria-label="ORCA installation directory" value={directory} disabled={active || installing} onChange={event => setDirectory(event.target.value)} placeholder="Directory containing ORCA tools" /></label>
              <label>WSL distribution · optional<input aria-label="ORCA WSL distribution" value={distro} disabled={active || installing} onChange={event => setDistro(event.target.value)} placeholder="For an installation inside WSL" /></label>
              <button type="button" disabled={!directory.trim() || installing || active || loading || toolsLoading} onClick={registerInstallation}>{installing ? "Checking installation…" : "Use this installation"}</button>
              <button type="button" disabled={installing || active || loading || toolsLoading} onClick={() => { clearSourceSelection(); setToolchainId(""); setSearchInstallations(true); setNativeTools(null); }}>Find installed ORCA tools</button>
              {nativeTools?.diagnostics.map((message, index) => <p key={index}>{message}</p>)}
              {installationError && <p className="volume-generation-diagnostic" role="alert">{installationError}</p>}
            </div>
          </details>}
        <details className="volume-generation-help"><summary>Output requirements & accuracy</summary>{saved ? <><p>{binaryReader
          ? "Automatic tries the ORCA Parser binary reader first. It can use a matching ORCA installation for unsupported files. Choose the binary reader in Source options to use it exclusively."
          : "Choose a matching ORCA installation to read saved orbital and density files."} Keep the files associated with the selected calculation together.</p><p>Choose the exact density record or orbital set. State-specific, state-averaged, corrected NEVPT2 and spin-orbit sources are distinct. A total natural-orbital occupation list does not define spin density.</p></> : <><p>For generation from printed output, the output needs PrintBasis and PrintMOs, or these explicit print flags:</p><pre>{"%output\n  Print[P_Basis] 2\n  Print[P_MOs] 1\nend"}</pre><p>If the output omits basis or MO coefficients, choose Saved wavefunction under Source options. The Parser binary reader can read a supported GBW directly, without those print flags.</p><p>SCF fields use the selected orbital occupations. CASSCF fields additionally require the matching full density matrices and state weights. State-specific, corrected NEVPT2 and spin-orbit densities are distinct sources and are never substituted for the printed CAS ensemble.</p></>}</details>
      </div>
    </>}
    {sourceError && <div className="volume-generation-diagnostic" role="alert"><p>{sourceError}</p><button type="button" disabled={loading || active} onClick={() => {
      if (saved && !nativeTools?.tools.length) { setNativeTools(null); setSourceError(""); }
      else setRefresh(value => value + 1);
    }}>Retry source reading</button>
      {saved && !sources && <button type="button" disabled={installing} onClick={() => chooseSourceRoute("printed")}>Use printed output</button>}
    </div>}
  </div>;
}
