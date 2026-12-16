import { useEffect, useRef, useState } from "react";
import { inspectBinary, WorkbenchHttpError, type BinaryInspection } from "../api";
import { JsonPreviewBlock } from "./ModulePanels";
import { WorkbenchField, WorkbenchNotice, WorkbenchPanel, WorkbenchToolbar } from "./WorkbenchUi";
import { downloadJson, getArray, getRecord, isPlainObject, safeFileName } from "./workbenchShared";

type DensityState = { mult: number; root: number };
type Preview = { label: string; data: unknown };

function inspectionError(cause: unknown) {
  if (cause instanceof WorkbenchHttpError) {
    try {
      const { detail } = JSON.parse(cause.message);
      if (typeof detail === "string") return detail;
      if (Array.isArray(detail)) return detail.map(item => item.msg ?? JSON.stringify(item)).join(" ");
    } catch { /* Plain text response. */ }
  }
  return cause instanceof Error ? cause.message : "Could not read the companion file.";
}

export function BinaryInspector({ jobId, revision }: { jobId: string; revision?: number }) {
  const [files, setFiles] = useState<string[] | null>(null);
  const [file, setFile] = useState("");
  const [summary, setSummary] = useState<Record<string, unknown>>({});
  const [stateIndex, setStateIndex] = useState(0);
  const [matrixIndex, setMatrixIndex] = useState(0);
  const [first, setFirst] = useState("");
  const [last, setLast] = useState("");
  const [preview, setPreview] = useState<Preview | null>(null);
  const [error, setError] = useState("");
  const [pending, setPending] = useState<BinaryInspection["action"] | null>(null);
  const request = useRef<AbortController | null>(null);
  useEffect(() => () => request.current?.abort(), [jobId, revision]);

  function clearPreview() {
    request.current?.abort();
    setPending(null);
    setError("");
    setPreview(null);
  }

  function selectFile(name: string) {
    clearPreview();
    setFile(name);
    setSummary({});
    setStateIndex(0);
    setMatrixIndex(0);
    setFirst("");
    setLast("");
  }

  async function inspect(query: BinaryInspection) {
    if (query.action === "list") {
      selectFile("");
      setFiles(null);
    } else if (query.action === "summary") {
      selectFile(query.file);
    } else {
      clearPreview();
    }
    const controller = new AbortController();
    request.current = controller;
    setPending(query.action);
    try {
      const data = await inspectBinary(jobId, query, controller.signal, revision);
      if (controller.signal.aborted) return;
      if (query.action === "list") {
        const names = getRecord(data).files;
        if (!Array.isArray(names) || !names.every(name => typeof name === "string" && name.length)) {
          throw new Error("Invalid companion file list. Try listing files again.");
        }
        setFiles(names);
        setFile(names[0] ?? "");
      } else {
        if (query.action === "summary") setSummary(getRecord(data));
        const label = query.action === "state" ? `State · multiplicity ${query.mult}, root ${query.root}`
          : query.action === "matrix" ? `Matrix preview · ${query.name}` : "Summary";
        setPreview({ label, data });
      }
    } catch (cause) {
      if (controller.signal.aborted) return;
      if (cause instanceof WorkbenchHttpError && cause.status === 409) setSummary({});
      setError(inspectionError(cause));
    } finally {
      if (!controller.signal.aborted) setPending(null);
    }
  }

  const states = getArray(summary.states).filter((item): item is DensityState =>
    isPlainObject(item) && Number.isInteger(item.mult) && Number.isInteger(item.root));
  const matrices = getArray(summary.matrices).filter((item): item is string => typeof item === "string");
  const source = typeof summary.source_version === "string" ? summary.source_version : "";
  const active = getArray(summary.active);
  const customRange = summary.qd === false && (first !== "" || last !== "");
  const validIndex = (value: string) => /^\d+$/.test(value) && Number.isSafeInteger(Number(value));
  const invalidRange = customRange && (!validIndex(first) || !validIndex(last) || Number(first) > Number(last));

  return <WorkbenchPanel className="binary-inspector" title="Binary companion files" aria-label="Binary companion files"
    description="Inspect companion files on demand with the ORCA Parser binary reader. Use Densities to generate a spatial field."
    actions={<button type="button" disabled={pending === "list"} onClick={() => void inspect({ action: "list" })}>
      {files ? "Refresh files" : "List binary files"}
    </button>}>
    {files?.length === 0 && <span role="status">No supported companion files found for this calculation.</span>}
    {files && files.length > 0 && <WorkbenchToolbar label="Binary file">
      <WorkbenchField label="Companion file">
        <select value={file} onChange={event => selectFile(event.target.value)}>
          {files.map(name => <option key={name} value={name}>{name}</option>)}
        </select>
      </WorkbenchField>
      <button type="button" disabled={!!pending} onClick={() => void inspect({ action: "summary", file })}>Load summary</button>
    </WorkbenchToolbar>}
    {!source && (states.length > 0 || matrices.length > 0) && <WorkbenchNotice tone="warning">
      The summary has no source version. Reload it before requesting a state or matrix.
    </WorkbenchNotice>}
    {source && states.length > 0 && <p className="quiet-text">
      {summary.qd ? "The active range comes from the matching QD output." :
        "Active MO indices start at zero and include both endpoints. Leave both blank to use a unique printed range or return AO traces only."}
    </p>}
    {source && states.length > 0 && <WorkbenchToolbar label="Density state">
      <WorkbenchField label="Density state">
        <select value={stateIndex} onChange={event => { clearPreview(); setStateIndex(Number(event.target.value)); }}>
          {states.map(({ mult, root }, index) => <option value={index} key={index}>Multiplicity {mult} · Root {root}</option>)}
        </select>
      </WorkbenchField>
      {summary.qd === false && <>
        <WorkbenchField label="First active MO">
          <input inputMode="numeric" placeholder={String(active[0] ?? "Auto")} value={first}
            onChange={event => { clearPreview(); setFirst(event.target.value); }} />
        </WorkbenchField>
        <WorkbenchField label="Last active MO (inclusive)">
          <input inputMode="numeric" placeholder={String(active[1] ?? "Auto")} value={last}
            onChange={event => { clearPreview(); setLast(event.target.value); }} />
        </WorkbenchField>
      </>}
      <button type="button" disabled={!!pending || invalidRange} onClick={() => void inspect({
        action: "state", file, source_version: source, mult: states[stateIndex].mult, root: states[stateIndex].root,
        ...(customRange ? { first: Number(first), last: Number(last) } : {})
      })}>Load state</button>
      {invalidRange && <span role="status">Enter both indices in ascending order, or leave both blank.</span>}
    </WorkbenchToolbar>}
    {source && matrices.length > 0 && <WorkbenchToolbar label="Density matrix">
      <WorkbenchField label="Matrix">
        <select value={matrixIndex} onChange={event => { clearPreview(); setMatrixIndex(Number(event.target.value)); }}>
          {matrices.map((name, index) => <option key={name} value={index}>{name}</option>)}
        </select>
      </WorkbenchField>
      <button type="button" disabled={!!pending} onClick={() => void inspect({
        action: "matrix", file, source_version: source, name: matrices[matrixIndex]
      })}>Load matrix</button>
    </WorkbenchToolbar>}
    {pending && <span role="status">{pending === "list" ? "Listing files…" : `Loading ${pending}…`}</span>}
    {error && <WorkbenchNotice tone="error">{error}</WorkbenchNotice>}
    {preview && <>
      <div className="wb-panel-header">
        <strong role="status">{preview.label}</strong>
        <button type="button" onClick={() => downloadJson(`${safeFileName(file)}-${safeFileName(preview.label)}.json`, preview.data)}>
          Export binary JSON
        </button>
      </div>
      {isPlainObject(preview.data) && Array.isArray(preview.data.preview) && <p className="quiet-text">
        Matrix JSON includes up to 8 × 8 entries and the full matrix extrema. Use the Parser reader.matrix API for the complete array.
      </p>}
      <JsonPreviewBlock value={preview.data} className="text-panel" maxChars={60000} />
    </>}
  </WorkbenchPanel>;
}
