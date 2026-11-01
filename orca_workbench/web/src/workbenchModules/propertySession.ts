import { getPropertyFields, getPropertyScope, getPropertyTableQuery } from "../api";
import type { PropertiesResponse, PropertyCatalog, PropertyScope } from "../api";
import { adoptPropertySnapshot, markWorkbenchSnapshot } from "./snapshotMemo";
import { TableQuerySource } from "./tableQuerySource";
import { hasPropertyFields, propertyFieldSlots, resolvePropertyTable } from "./propertyFields";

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
  private fieldPending = new Map<string, Map<string, Promise<void>>>();

  constructor(readonly jobId: string, initial: PropertyCatalog | PropertiesResponse,
    readonly signal: AbortSignal, private publish: (snapshot: PropertiesResponse) => void,
    private load = getPropertyScope, private loadFields = getPropertyFields) {
    if (isPropertyCatalog(initial)) {
      if (initial.job.id !== jobId || initial.job.status !== "parsed" || !Number.isInteger(initial.revision)
          || initial.job.result_revision !== initial.revision) throw new Error("The result catalog does not match this calculation.");
      this.catalog = markWorkbenchSnapshot(initial);
      if (initial.table_queries?.schema === "orca-workbench/table-query.v1") this.tableSource = new TableQuerySource(initial, signal,
        getPropertyTableQuery, () => this.snapshot.properties, table => resolvePropertyTable(this.snapshot, table));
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
    const projected = missing.filter(key => this.fieldPending.has(key) || owns(this.snapshot.field_scopes ?? {}, key));
    for (const key of projected) {
      const fields = this.catalog!.sections.find(section => section.key === key)!.fields;
      let pending: Promise<void>;
      pending = this.ensureFields(key, fields).then(() => {}).finally(() => {
        if (this.pending.get(key) === pending) this.pending.delete(key);
      });
      this.pending.set(key, pending);
    }
    const whole = missing.filter(key => !projected.includes(key));
    if (whole.length) {
      if (!this.catalog) throw new Error("The complete result response is missing a section.");
      const revision = this.catalog.revision;
      const controller = new AbortController();
      const abort = () => controller.abort();
      this.signal.addEventListener("abort", abort, {once: true});
      const timeout = setTimeout(abort, 120000);
      let pending: Promise<void>;
      pending = Promise.resolve().then(() => { this.checkActive(); return this.load(this.jobId, revision, whole, controller.signal); }).then((response: PropertyScope) => {
        this.checkActive();
        if (controller.signal.aborted) throw new Error("Loading results timed out. Try loading them again.");
        if (response.schema !== "orca-workbench/property-scope.v1" || response.revision !== revision
            || response.property_keys.length !== whole.length
            || whole.some(key => !response.property_keys.includes(key) || !owns(response.properties, key))
            || Object.keys(response.properties).some(key => !whole.includes(key))) {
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
        whole.forEach(key => { if (this.pending.get(key) === pending) this.pending.delete(key); });
      });
      whole.forEach(key => this.pending.set(key, pending));
    }
    await Promise.all([...new Set(requested.map(key => this.pending.get(key)).filter(Boolean))]);
    this.checkActive();
    return this.snapshot;
  }

  async ensureRequirements(requirements: {keys: readonly string[]; fields?: Record<string, string[]>}) {
    // Start complete sections first so a declaration containing both never
    // creates a redundant member request for the same section.
    await Promise.all([this.ensure(requirements.keys), ...Object.entries(requirements.fields ?? {})
      .filter(([key]) => !requirements.keys.includes(key)).map(([key, fields]) => this.ensureFields(key, fields))]);
    return this.snapshot;
  }

  async ensureFields(key: string, fields: readonly string[]): Promise<PropertiesResponse> {
    this.checkActive();
    const section = this.catalog?.sections.find(section => section.key === key && section.kind === "object");
    const requested = [...new Set(fields)];
    if (!this.snapshot.property_keys.includes(key) || (section && requested.some(field => !section.fields.includes(field)))) {
      throw new Error("An unavailable result field was requested.");
    }
    if (this.catalog?.property_fields?.schema !== "orca-workbench/property-fields.v1") return this.ensure([key]);
    if (!section) throw new Error("Result fields require an object section.");
    if (owns(this.snapshot.properties, key)) return this.snapshot;
    const whole = this.pending.get(key);
    if (whole) {await whole; this.checkActive(); return this.snapshot;}
    let pendingFields = this.fieldPending.get(key);
    if (!pendingFields) pendingFields = new Map();
    const slots = propertyFieldSlots(this.snapshot, key) ?? {};
    const missing = section.fields.filter(field => requested.includes(field) && !owns(slots, field) && !pendingFields.has(field));
    if (missing.length) {
      this.fieldPending.set(key, pendingFields);
      const revision = this.catalog.revision, controller = new AbortController();
      const abort = () => controller.abort();
      this.signal.addEventListener("abort", abort, {once: true});
      const timeout = setTimeout(abort, 120000);
      let pending: Promise<void>;
      pending = Promise.resolve().then(() => {this.checkActive(); return this.loadFields(this.jobId, revision, key, missing, controller.signal);})
        .then(response => {
          this.checkActive();
          if (controller.signal.aborted) throw new Error("Loading results timed out. Try loading them again.");
          if (response.schema !== "orca-workbench/property-fields.v1" || response.revision !== revision || response.property_key !== key
              || JSON.stringify(response.field_names) !== JSON.stringify(missing)
              || Object.keys(response.fields).length !== missing.length || missing.some(field => !owns(response.fields, field))) {
            throw new Error("The result fields do not match the requested revision.");
          }
          const additions = Object.fromEntries(missing.map(field => {
            const value = response.fields[field];
            if (value !== null && typeof value === "object") markWorkbenchSnapshot(value);
            return [field, markWorkbenchSnapshot({value})];
          }));
          const complete = markWorkbenchSnapshot({...propertyFieldSlots(this.snapshot, key), ...additions});
          const fieldScopes = {...this.snapshot.field_scopes, [key]: complete};
          const properties = section.fields.every(field => owns(complete, field))
            ? {...this.snapshot.properties, [key]: Object.fromEntries(section.fields.map(field => [field, complete[field].value]))}
            : this.snapshot.properties;
          this.snapshot = adoptPropertySnapshot({...this.snapshot, properties, field_scopes: fieldScopes});
          this.publish(this.snapshot);
        }).catch(error => {
          if (controller.signal.aborted && !this.signal.aborted) throw new Error("Loading results timed out. Try loading them again.");
          throw error;
        }).finally(() => {
          clearTimeout(timeout); this.signal.removeEventListener("abort", abort);
          missing.forEach(field => {if (pendingFields!.get(field) === pending) pendingFields!.delete(field);});
          if (!pendingFields!.size && this.fieldPending.get(key) === pendingFields) this.fieldPending.delete(key);
        });
      missing.forEach(field => pendingFields!.set(field, pending));
    }
    await Promise.all([...new Set(requested.map(field => pendingFields!.get(field)).filter(Boolean))]);
    this.checkActive();
    if (!hasPropertyFields(this.snapshot, key, requested)) throw new Error("The requested result fields are incomplete.");
    return this.snapshot;
  }

  private checkActive() {
    if (this.signal.aborted) throw new DOMException("Result loading was cancelled.", "AbortError");
  }
}
