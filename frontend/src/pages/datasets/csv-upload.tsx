import { AlertTriangle, CheckCircle2, FileSpreadsheet, Upload, XCircle } from "lucide-react";
import { useState } from "react";
import { useSystemInfo } from "@/lib/api/hooks";
import { UPLOAD_LIMITS } from "@/lib/constants";
import { formatBytes, formatNumber } from "@/lib/format";
import { cn } from "@/lib/utils";
import { checkUploadFile, parseCsvPreview, type CsvPreview, type SchemaCheck } from "./csv";

/** Picks a CSV by click or drop, and refuses one that the server would refuse anyway. */
export function CsvDropzone({
  file,
  preview,
  minColumns = 2,
  onAccept,
}: {
  file: File | null;
  preview: CsvPreview | null;
  minColumns?: 1 | 2;
  onAccept: (file: File, preview: CsvPreview) => void;
}) {
  const info = useSystemInfo();
  const maxMb = info.data?.max_upload_mb ?? UPLOAD_LIMITS.maxMb;
  const [dragging, setDragging] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);

  const read = async (f: File | undefined) => {
    setFileError(null);
    if (!f) return;
    const problem = checkUploadFile(f, maxMb);
    if (problem) {
      setFileError(problem);
      return;
    }
    const p = parseCsvPreview(await f.text());
    if (p.columns.length < minColumns) {
      setFileError(
        `The file needs a header row with at least ${minColumns === 1 ? "one column" : "two columns"}.`,
      );
      return;
    }
    if (p.rowCount > UPLOAD_LIMITS.maxRows) {
      setFileError(
        `This file has ${formatNumber(p.rowCount)} rows; one upload holds at most ${formatNumber(UPLOAD_LIMITS.maxRows)}. Split it or upload a sample.`,
      );
      return;
    }
    onAccept(f, p);
  };

  return (
    <div className="space-y-4">
      <label
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          void read(e.dataTransfer.files[0]);
        }}
        className={cn(
          "flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed px-6 py-8 text-center transition-colors focus-within:ring-2 focus-within:ring-ring",
          dragging
            ? "border-primary bg-brand-soft"
            : "border-border-strong hover:border-primary/60 hover:bg-accent/40",
        )}
      >
        <input
          type="file"
          accept={UPLOAD_LIMITS.accept}
          className="sr-only"
          aria-label="CSV file"
          onChange={(e) => void read(e.target.files?.[0])}
        />
        {file ? (
          <>
            <FileSpreadsheet className="size-8 text-brand" aria-hidden />
            <p className="text-[13px] font-medium">{file.name}</p>
            <p className="text-xs text-muted-foreground">
              {formatBytes(file.size)} · {formatNumber(preview?.rowCount)} rows ·{" "}
              {preview?.columns.length} columns — click to replace
            </p>
          </>
        ) : (
          <>
            <Upload className="size-8 text-muted-foreground" aria-hidden />
            <p className="text-[13px] font-medium">Drop a CSV here, or click to browse</p>
            <p className="text-xs text-muted-foreground">
              .csv or .txt · up to {maxMb} MB and {formatNumber(UPLOAD_LIMITS.maxRows)} rows
            </p>
          </>
        )}
      </label>
      {fileError && (
        <p role="alert" className="text-xs text-danger">
          {fileError}
        </p>
      )}
    </div>
  );
}

/** Whether the file has a column for every input of the model. */
export function SchemaCheckNote({ check }: { check: SchemaCheck }) {
  return (
    <div
      className={cn(
        "rounded-lg border p-3 text-[13px]",
        check.missing.length
          ? "border-danger/40 bg-danger-soft/40"
          : "border-success/30 bg-success-soft/40",
      )}
      role={check.missing.length ? "alert" : "status"}
    >
      <p className="flex items-center gap-2 font-medium">
        {check.missing.length ? (
          <XCircle className="size-4 text-danger" aria-hidden />
        ) : (
          <CheckCircle2 className="size-4 text-success" aria-hidden />
        )}
        {check.missing.length
          ? `${check.missing.length} required column${check.missing.length > 1 ? "s" : ""} missing`
          : `All ${check.matched.length} feature columns found`}
      </p>
      {check.missing.length > 0 && (
        <p className="mt-1 font-mono text-xs">{check.missing.join(", ")}</p>
      )}
      {check.extra.length > 0 && (
        <p className="mt-1 flex items-center gap-1.5 text-xs text-muted-foreground">
          <AlertTriangle className="size-3.5 text-warning" aria-hidden /> Extra columns are kept in
          the file but ignored by the model:{" "}
          <span className="font-mono">{check.extra.join(", ")}</span>
        </p>
      )}
    </div>
  );
}
