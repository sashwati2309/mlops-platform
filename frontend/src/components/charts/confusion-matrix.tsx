import { cn } from "@/lib/utils";

/** Confusion matrix as a heatmap with row-normalised intensity and raw counts. */
export function ConfusionMatrix({
  matrix,
  classNames,
}: {
  matrix: number[][];
  classNames: string[];
}) {
  const n = classNames.length;
  return (
    <div className="w-full overflow-x-auto">
      <table
        className="mx-auto border-separate border-spacing-1 text-[12px]"
        aria-label="Confusion matrix: rows are actual classes, columns are predicted classes"
      >
        <thead>
          <tr>
            <th />
            <th
              colSpan={n}
              className="pb-1 text-center text-[11px] font-medium text-muted-foreground"
            >
              Predicted
            </th>
          </tr>
          <tr>
            <th className="pr-2 text-right text-[11px] font-medium text-muted-foreground">
              Actual
            </th>
            {classNames.map((c) => (
              <th
                key={c}
                scope="col"
                className="max-w-24 truncate px-1 text-center font-mono text-[11px] font-normal text-muted-foreground"
              >
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => {
            const total = row.reduce((a, b) => a + b, 0) || 1;
            return (
              <tr key={classNames[i]}>
                <th
                  scope="row"
                  className="max-w-28 truncate pr-2 text-right font-mono text-[11px] font-normal text-muted-foreground"
                >
                  {classNames[i]}
                </th>
                {row.map((v, j) => {
                  const share = v / total;
                  const diag = i === j;
                  return (
                    <td
                      key={j}
                      title={`Actual ${classNames[i]}, predicted ${classNames[j]}: ${v} (${(share * 100).toFixed(1)}%)`}
                      className={cn(
                        "size-16 rounded-md text-center align-middle sm:size-[72px]",
                        v === 0 && "text-muted-foreground",
                      )}
                      style={{
                        background:
                          v === 0
                            ? "var(--muted)"
                            : diag
                              ? `color-mix(in oklch, var(--seq-high) ${Math.round(18 + share * 82)}%, var(--seq-low))`
                              : `color-mix(in oklch, var(--danger) ${Math.round(12 + share * 70)}%, var(--card))`,
                        color: diag && share > 0.5 ? "white" : undefined,
                      }}
                    >
                      <span className="tabular block text-sm font-semibold">{v}</span>
                      <span
                        className={cn(
                          "tabular block text-[10px]",
                          diag && share > 0.5 ? "text-white/80" : "text-muted-foreground",
                        )}
                      >
                        {(share * 100).toFixed(0)}%
                      </span>
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
