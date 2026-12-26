import { UPLOAD_LIMITS } from "@/lib/constants";
import { formatBytes } from "@/lib/format";

/** Minimal client-side CSV inspection for the upload dialog (header + a few rows). */
export interface CsvPreview {
  columns: string[];
  rows: string[][];
  rowCount: number;
}

function splitLine(line: string): string[] {
  const out: string[] = [];
  let cur = "";
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (quoted && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else quoted = !quoted;
    } else if (ch === "," && !quoted) {
      out.push(cur.trim());
      cur = "";
    } else cur += ch;
  }
  out.push(cur.trim());
  return out;
}

export function parseCsvPreview(text: string, maxRows = 5): CsvPreview {
  const lines = text
    .replace(/^\uFEFF/, "")
    .split(/\r?\n/)
    .filter((l) => l.trim().length > 0);
  const columns = lines.length ? splitLine(lines[0]!) : [];
  return {
    columns,
    rows: lines.slice(1, 1 + maxRows).map(splitLine),
    rowCount: Math.max(0, lines.length - 1),
  };
}

export interface SchemaCheck {
  missing: string[];
  extra: string[];
  matched: string[];
}

export function checkAgainstSchema(
  columns: string[],
  features: string[],
  target?: string,
): SchemaCheck {
  const set = new Set(columns);
  return {
    matched: features.filter((f) => set.has(f)),
    missing: features.filter((f) => !set.has(f)),
    extra: columns.filter((c) => !features.includes(c) && c !== target),
  };
}

/**
 * Client-side version of the API's upload checks (services/datasets.py), so an obviously wrong file
 * is refused before it is sent. Returns a message, or null when the file may be uploaded.
 */
export function checkUploadFile(file: File, maxMb: number = UPLOAD_LIMITS.maxMb): string | null {
  const ext = /\.[^./\\]+$/.exec(file.name)?.[0].toLowerCase() ?? "";
  if (ext && !UPLOAD_LIMITS.extensions.includes(ext))
    return `Only CSV files can be uploaded (.csv or .txt), not ${ext}. Export the data as CSV first.`;
  if (file.size > maxMb * 1024 * 1024)
    return `This file is ${formatBytes(file.size)}; the server accepts up to ${maxMb} MB. Upload a smaller CSV or a sample of the data.`;
  return null;
}
