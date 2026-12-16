import type { PropertiesResponse } from "../api";

// Opt-in publication: standalone callers can still edit their own inputs and
// obtain fresh models. Published payloads and their dependencies are read-only.
const published = new WeakSet<object>();

export function markWorkbenchSnapshot<T extends object>(value: T): T {
  published.add(value);
  return value;
}

export function isWorkbenchSnapshot(value: unknown): value is object {
  return value !== null && typeof value === "object" && published.has(value);
}

export function adoptPropertySnapshot(properties: PropertiesResponse): PropertiesResponse {
  markWorkbenchSnapshot(properties);
  markWorkbenchSnapshot(properties.properties);
  markWorkbenchSnapshot(properties.property_keys);
  for (const value of Object.values(properties.properties)) {
    if (value !== null && typeof value === "object") markWorkbenchSnapshot(value);
  }
  return properties;
}

type SnapshotKey = object | null | undefined;
type Entry<Value> = { children: WeakMap<object, Entry<Value>>; ready: boolean; value?: Value };
const nullKey = {};
const undefinedKey = {};

/** Synchronous, pure models only; every input reference is part of the key.
 * Weak keys release models with their source snapshots. Failed builds retry.
 */
export function memoizeSnapshot<Args extends SnapshotKey[], Value>(build: (...args: Args) => Value) {
  const entry = (): Entry<Value> => ({ children: new WeakMap(), ready: false });
  const root = entry();
  return (...args: Args): Value => {
    let current = root;
    for (const argument of args) {
      const key = argument === null ? nullKey : argument === undefined ? undefinedKey : argument;
      let next = current.children.get(key);
      if (!next) {
        next = entry();
        current.children.set(key, next);
      }
      current = next;
    }
    if (current.ready) return current.value as Value;
    const value = build(...args);
    if (value && typeof (value as { then?: unknown }).then === "function") {
      throw new TypeError("Snapshot memoization accepts synchronous derived models only.");
    }
    current.value = value;
    current.ready = true;
    return value;
  };
}
