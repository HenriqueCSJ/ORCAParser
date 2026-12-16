import { ANGSTROM } from "./workbenchUnits";

export function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function getRecord(value: unknown): Record<string, unknown> {
  return isPlainObject(value) ? value : {};
}

export function getArray(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

export function toNumber(value: unknown) {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }
  if (typeof value === "string" && value.trim() !== "") {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

export function firstNumber(...values: unknown[]): number | null {
  for (const value of values) {
    const numeric = toNumber(value);
    if (numeric !== null) {
      return numeric;
    }
  }
  return null;
}

export function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

export function finiteOr(value: number | null | undefined, fallback: number) {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

export function parseFiniteNumberInput(value: string, fallback: number) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

export function shortValue(value: unknown) {
  if (value === null || value === undefined || value === "") {
    return "N/A";
  }
  if (typeof value === "number") {
    return Number.isInteger(value) ? String(value) : value.toPrecision(7);
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (typeof value === "string") {
    return value.length > 110 ? `${value.slice(0, 107)}...` : value;
  }
  if (Array.isArray(value)) {
    return `${value.length} row${value.length === 1 ? "" : "s"}`;
  }
  if (isPlainObject(value)) {
    const keys = Object.keys(value);
    return `${keys.length} field${keys.length === 1 ? "" : "s"}`;
  }
  return String(value);
}

export function formatNumber(value: unknown, digits: number, suffix: string) {
  if (typeof value === "number") {
    return `${value.toFixed(digits)}${suffix}`;
  }
  if (value === null || value === undefined || value === "") {
    return "";
  }
  return `${value}${suffix}`;
}

export function formatNullableNumber(value: unknown, digits: number) {
  const numeric = toNumber(value);
  return numeric === null ? "N/A" : numeric.toFixed(digits);
}

export function formatScientificNumber(value: unknown, digits = 2) {
  const numeric = toNumber(value);
  if (numeric === null) {
    return "N/A";
  }
  if (numeric === 0) {
    return "0";
  }
  return numeric.toExponential(digits);
}

export function downloadFile(filename: string, mimeType: string, content: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

export function downloadCsv(filename: string, rows: Record<string, unknown>[], columns: string[]) {
  downloadFile(filename, "text/csv", rowsToCsv(rows, columns));
}

export function rowsToCsv(rows: Record<string, unknown>[], columns: string[]) {
  const header = columns.map(csvEscape).join(",");
  const body = rows.map((row) => columns.map((column) => csvEscape(row[column])).join(","));
  return [header, ...body].join("\n");
}

export function safeFileName(name: string) {
  return name
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 80) || "orca-workbench-table";
}

export function formatPropertyTitle(key: string) {
  return normalizeDisplayUnits(key
    .replace(/_/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase()));
}

export function truncateText(text: string, maxLength: number) {
  return text.length > maxLength ? `${text.slice(0, Math.max(0, maxLength - 1))}...` : text;
}

export function formatSignedNumber(value: number, digits: number) {
  const prefix = value > 0 ? "+" : "";
  return `${prefix}${value.toFixed(digits)}`;
}

export function formatEasySpinNumber(value: number | null, digits: number) {
  if (value === null || !Number.isFinite(value)) {
    return "NaN";
  }
  return Number(value.toFixed(digits)).toString();
}

export function previewValue(value: unknown) {
  if (Array.isArray(value)) {
    return value.length ? shortValue(value[0]) : "No rows";
  }
  if (isPlainObject(value)) {
    const parts = Object.entries(value)
      .filter(([, nested]) => !isComplexValue(nested))
      .slice(0, 4)
      .map(([key, nested]) => `${key}: ${shortValue(nested)}`);
    return parts.length ? parts.join(" | ") : "Nested parsed data";
  }
  return shortValue(value);
}

export function summarizeStringList(primary: unknown[], fallback: unknown[]) {
  const values = [...primary, ...fallback]
    .map((value) => String(value ?? "").trim())
    .filter(Boolean)
    .filter((value) => value.toLowerCase() !== "undefined" && value.toLowerCase() !== "null");
  return Array.from(new Set(values)).slice(0, 6).join(", ");
}

export function medianNumber(values: number[]) {
  if (!values.length) {
    return null;
  }
  const sorted = [...values].sort((left, right) => left - right);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

export function populationDivergingColor(value: number, maxAbs: number) {
  const normalized = clamp(value / Math.max(maxAbs, 1e-8), -1, 1);
  if (Math.abs(normalized) < 0.025) {
    return "#f8fafc";
  }
  if (normalized < 0) {
    return interpolateRgb("#f8fafc", "#0e7490", Math.abs(normalized));
  }
  return interpolateRgb("#f8fafc", "#be123c", normalized);
}

export function interpolateRgb(from: string, to: string, amount: number) {
  const start = hexToRgb(from);
  const end = hexToRgb(to);
  const mix = (left: number, right: number) => Math.round(left + (right - left) * clamp(amount, 0, 1));
  return `rgb(${mix(start.r, end.r)} ${mix(start.g, end.g)} ${mix(start.b, end.b)})`;
}

function hexToRgb(color: string) {
  const normalized = color.replace("#", "");
  return {
    r: parseInt(normalized.slice(0, 2), 16),
    g: parseInt(normalized.slice(2, 4), 16),
    b: parseInt(normalized.slice(4, 6), 16)
  };
}

export function stringOrNull(value: unknown) {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

export function compactTableTitle(title: string) {
  const pieces = title.split(" / ").map((piece) => piece.trim()).filter(Boolean);
  if (pieces.length <= 2) {
    return truncateText(normalizeDisplayUnits(title), 56);
  }
  const compact = pieces.slice(-2).join(" / ");
  return truncateText(normalizeDisplayUnits(compact), 56);
}

function normalizeDisplayUnits(text: string) {
  return text.replace(/\bAngstrom\b/g, ANGSTROM);
}

export function compactPathLabel(path: string) {
  const pieces = path.split(".");
  return formatPropertyTitle(pieces[pieces.length - 1] ?? path);
}

export function orbitalFileName(path: string) {
  return path.split(/[\\/]/).filter(Boolean).pop() || path;
}

export function joinLimitedFileNames(paths: string[], maxItems: number) {
  const names = paths.map(orbitalFileName);
  const visible = names.slice(0, maxItems).join(", ");
  return names.length > maxItems ? `${visible} +${names.length - maxItems}` : visible;
}

export function collectColumns(rows: Record<string, unknown>[]) {
  const columns = new Set<string>();
  for (const row of rows) {
    for (const key of Object.keys(row)) columns.add(key);
  }
  return [...columns];
}

export function downloadJson(filename: string, value: unknown) {
  downloadFile(filename, "application/json", JSON.stringify(value, null, 2));
}

export function downloadTablesCsv(tables: { title: string; rows: Record<string, unknown>[]; columns: string[] }[]) {
  if (tables.length === 0) {
    return;
  }
  const content = tables
    .map((table) => [
      `# ${table.title}`,
      rowsToCsv(table.rows, table.columns)
    ].join("\n"))
    .join("\n\n");
  downloadFile("orca-workbench-selected-tables.csv", "text/csv", content);
}

export function buildJsonPreview(value: unknown, maxChars: number) {
  const text = JSON.stringify(value, null, 2);
  if (text.length <= maxChars) {
    return { text, truncated: false, fullLength: text.length };
  }
  return {
    text: `${text.slice(0, maxChars)}\n\n... truncated preview ...`,
    truncated: true,
    fullLength: text.length
  };
}

function csvEscape(value: unknown) {
  const text = csvCellText(value);
  if (/[",\n\r]/.test(text)) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

function csvCellText(value: unknown): string {
  if (value === null || value === undefined || value === "") {
    return "N/A";
  }
  if (typeof value === "string") {
    return value;
  }
  if (typeof value === "number") {
    return Number.isFinite(value) ? String(value) : "N/A";
  }
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  if (Array.isArray(value) || isPlainObject(value)) {
    return JSON.stringify(value);
  }
  return String(value);
}

function isComplexValue(value: unknown) {
  return Array.isArray(value) || isPlainObject(value);
}
