import type { PropertiesResponse } from "../api";
import { adoptPropertySnapshot, memoizeSnapshot } from "./snapshotMemo";

/** An owner's object sections, independent of unrelated scope publications. */
export function sourceSnapshotSelector(keys: string[]) {
  const select = memoizeSnapshot((...values: Array<object | undefined>) => adoptPropertySnapshot({
    property_keys: keys,
    properties: Object.fromEntries(keys.map((key, index) => [key, values[index]]))
  }));
  return (properties: PropertiesResponse) => select(...keys.map(key => {
    const value = properties.properties[key];
    return value !== null && typeof value === "object" ? value : undefined;
  }));
}
