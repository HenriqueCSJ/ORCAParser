import { getPropertyScope, getPropertyTableQuery } from "../api";
import type { PropertiesResponse, PropertyCatalog, PropertyScope } from "../api";
import { adoptPropertySnapshot, markWorkbenchSnapshot } from "./snapshotMemo";
import { TableQuerySource } from "./tableQuerySource";

export function isPropertyCatalog(value: PropertyCatalog | PropertiesResponse): value is PropertyCatalog {
  return "schema" in value && value.schema === "orca-workbench/property-catalog.v1";
}
const owns = (value: object, key: string) => Object.prototype.hasOwnProperty.call(value, key);

/** One activation owns its requests. View changes share pending sections;
 * switching jobs/revisions aborts the activation, including late successes.
 * Every publication replaces the map and retains unchanged section references.
 */
export class PropertySession {
  snapshot: PropertiesResponse;
  readonly catalog?: PropertyCatalog;
  readonly tableSource?: TableQuerySource;
  private pending = new Map<string, Promise<void>>();

  constructor(readonly jobId: string, initial: PropertyCatalog | PropertiesResponse,
    readonly signal: AbortSignal, private publish: (snapshot: PropertiesResponse) => void,
    private load = getPropertyScope) {
    if (isPropertyCatalog(initial)) {
      if (initial.job.id !== jobId || initial.job.status !== "parsed" || !Number.isInteger(initial.revision)
          || initial.job.result_revision !== initial.revision) throw new Error("The result catalog does not match this calculation.");
      this.catalog = markWorkbenchSnapshot(initial);
      if (initial.table_queries?.schema === "orca-workbench/table-query.v1") this.tableSource = new TableQuerySource(initial, signal,
        getPropertyTableQuery, () => this.snapshot.properties);
      markWorkbenchSnapshot(initial.job);
      this.snapshot = adoptPropertySnapshot({property_keys: initial.property_keys, properties: {}, catalog: initial,
        retained_backend_sections: initial.retained_backend_sections, retained_backend_note: initial.retained_backend_note});
    } else {
      this.snapshot = adoptPropertySnapshot(initial);
    }
  }

  has(keys: readonly string[]) { return keys.every(key => owns(this.snapshot.properties, key)); }

  async ensure(keys: readonly string[]): Promise<PropertiesResponse> {
    this.checkActive();
    const requested = [...new Set(keys)];
    if (requested.some(key => !this.snapshot.property_keys.includes(key))) throw new Error("An unavailable result section was requested.");
    const missing = requested.filter(key => !owns(this.snapshot.properties, key) && !this.pending.has(key));
    if (missing.length) {
      if (!this.catalog) throw new Error("The complete result response is missing a section.");
      const revision = this.catalog.revision;
      const controller = new AbortController();
      const abort = () => controller.abort();
      this.signal.addEventListener("abort", abort, {once: true});
      const timeout = setTimeout(abort, 120000);
      let pending: Promise<void>;
      pending = Promise.resolve().then(() => { this.checkActive(); return this.load(this.jobId, revision, missing, controller.signal); }).then((response: PropertyScope) => {
        this.checkActive();
        if (controller.signal.aborted) throw new Error("Loading results timed out. Try loading them again.");
        if (response.schema !== "orca-workbench/property-scope.v1" || response.revision !== revision
            || response.property_keys.length !== missing.length
            || missing.some(key => !response.property_keys.includes(key) || !owns(response.properties, key))
            || Object.keys(response.properties).some(key => !missing.includes(key))) {
          throw new Error("The result sections do not match the requested revision.");
        }
        this.snapshot = adoptPropertySnapshot({...this.snapshot,
          properties: {...this.snapshot.properties, ...response.properties}});
        this.publish(this.snapshot);
      }).catch(error => {
        if (controller.signal.aborted && !this.signal.aborted) throw new Error("Loading results timed out. Try loading them again.");
        throw error;
      }).finally(() => {
        clearTimeout(timeout);
        this.signal.removeEventListener("abort", abort);
        missing.forEach(key => { if (this.pending.get(key) === pending) this.pending.delete(key); });
      });
      missing.forEach(key => this.pending.set(key, pending));
    }
    await Promise.all([...new Set(requested.map(key => this.pending.get(key)).filter(Boolean))]);
    this.checkActive();
    return this.snapshot;
  }

  private checkActive() {
    if (this.signal.aborted) throw new DOMException("Result loading was cancelled.", "AbortError");
  }
}
