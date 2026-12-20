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
