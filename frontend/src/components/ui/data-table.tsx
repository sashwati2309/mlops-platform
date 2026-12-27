import { ChevronLeft, ChevronRight, Search } from "lucide-react";
import { useMemo, useState } from "react";
import { cn } from "@/lib/utils";
import { Button } from "./button";
import { Input } from "./input";
import { Skeleton } from "./skeleton";
import {
  SortableHead,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableHeader,
  TableRow,
  type SortDirection,
} from "./table";

export interface Column<T> {
  id: string;
  header: React.ReactNode;
  cell: (row: T) => React.ReactNode;
  /** Return a comparable value to make the column sortable. */
  sortValue?: (row: T) => number | string | null | undefined;
  align?: "left" | "right";
  className?: string;
  headClassName?: string;
  /** Hidden on phones; show what matters in another cell with `sm:hidden`. */
  wide?: boolean;
}

const WIDE = "max-sm:hidden";

/**
 * Client-side table: optional text filter, sortable columns, pagination, row click.
 * For server-paginated data (jobs, predictions, events) use Table primitives + Pagination.
 */
export function DataTable<T>({
  data,
  columns,
  getRowId,
  onRowClick,
  filterPlaceholder,
  filterFn,
  pageSize = 10,
  initialSort,
  loading,
  empty,
  toolbar,
  className,
  caption,
}: {
  data: T[] | undefined;
  columns: Column<T>[];
  getRowId: (row: T) => string;
  onRowClick?: (row: T) => void;
  filterPlaceholder?: string;
  filterFn?: (row: T, query: string) => boolean;
  pageSize?: number;
  initialSort?: { id: string; direction: SortDirection };
  loading?: boolean;
  empty?: React.ReactNode;
  toolbar?: React.ReactNode;
  className?: string;
  caption?: string;
}) {
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState(initialSort);
  const [page, setPage] = useState(0);

  const rows = useMemo(() => {
    let out = data ?? [];
    const q = query.trim().toLowerCase();
    if (q && filterFn) out = out.filter((r) => filterFn(r, q));
    if (sort) {
      const col = columns.find((c) => c.id === sort.id);
      if (col?.sortValue) {
        const sv = col.sortValue;
        out = [...out].sort((a, b) => {
          const va = sv(a);
          const vb = sv(b);
          if (va == null && vb == null) return 0;
          if (va == null) return 1;
          if (vb == null) return -1;
          const cmp = va < vb ? -1 : va > vb ? 1 : 0;
          return sort.direction === "asc" ? cmp : -cmp;
        });
      }
    }
    return out;
  }, [data, query, filterFn, sort, columns]);

  const pageCount = Math.max(1, Math.ceil(rows.length / pageSize));
  const safePage = Math.min(page, pageCount - 1);
  const visible = rows.slice(safePage * pageSize, safePage * pageSize + pageSize);

  return (
    <div className={cn("flex flex-col", className)}>
      {(filterFn || toolbar) && (
        <div className="flex flex-wrap items-center gap-2 border-b border-border px-4 py-3 sm:px-5">
          {filterFn && (
            <div className="relative w-full sm:w-72">
              <Search
                className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground"
                aria-hidden
              />
              <Input
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setPage(0);
                }}
                placeholder={filterPlaceholder ?? "Filter…"}
                aria-label={filterPlaceholder ?? "Filter rows"}
                className="h-8 pl-8 text-[13px]"
              />
            </div>
          )}
          {toolbar && <div className="flex flex-wrap items-center gap-2 sm:ml-auto">{toolbar}</div>}
        </div>
      )}
      <TableContainer>
        <Table>
          {caption && <caption className="sr-only">{caption}</caption>}
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              {columns.map((c) =>
                c.sortValue ? (
                  <SortableHead
                    key={c.id}
                    align={c.align}
                    className={cn(c.wide && WIDE, c.headClassName)}
                    active={sort?.id === c.id}
                    direction={sort?.id === c.id ? sort.direction : "desc"}
                    onSort={() => {
                      setPage(0);
                      setSort((s) =>
                        s?.id === c.id
                          ? { id: c.id, direction: s.direction === "asc" ? "desc" : "asc" }
                          : { id: c.id, direction: "desc" },
                      );
                    }}
                  >
                    {c.header}
                  </SortableHead>
                ) : (
                  <TableHead
                    key={c.id}
                    className={cn(
                      c.align === "right" && "text-right",
                      c.wide && WIDE,
                      c.headClassName,
                    )}
                  >
                    {c.header}
                  </TableHead>
                ),
              )}
            </TableRow>
          </TableHeader>
          <TableBody>
            {loading
              ? Array.from({ length: 5 }).map((_, i) => (
                  <TableRow key={i}>
                    {columns.map((c) => (
                      <TableCell key={c.id} className={cn(c.wide && WIDE)}>
                        <Skeleton className="h-4 w-full max-w-28" />
                      </TableCell>
                    ))}
                  </TableRow>
                ))
              : visible.map((row) => (
                  <TableRow
                    key={getRowId(row)}
                    interactive={!!onRowClick}
                    onClick={onRowClick ? () => onRowClick(row) : undefined}
                  >
                    {columns.map((c) => (
                      <TableCell
                        key={c.id}
                        className={cn(
                          c.align === "right" && "tabular text-right whitespace-nowrap",
                          c.wide && WIDE,
                          c.className,
                        )}
                      >
                        {c.cell(row)}
                      </TableCell>
                    ))}
                  </TableRow>
                ))}
          </TableBody>
        </Table>
      </TableContainer>
      {!loading && rows.length === 0 && empty}
      {!loading && rows.length > pageSize && (
        <Pagination
          page={safePage}
          pageCount={pageCount}
          total={rows.length}
          pageSize={pageSize}
          onPageChange={setPage}
        />
      )}
    </div>
  );
}

export function Pagination({
  page,
  pageCount,
  total,
  pageSize,
  onPageChange,
  className,
}: {
  page: number;
  pageCount: number;
  total: number;
  pageSize: number;
  onPageChange: (page: number) => void;
  className?: string;
}) {
  const from = total === 0 ? 0 : page * pageSize + 1;
  const to = Math.min(total, (page + 1) * pageSize);
  return (
    <div
      className={cn(
        "flex items-center justify-between gap-3 border-t border-border px-4 py-2.5 text-xs text-muted-foreground sm:px-5",
        className,
      )}
    >
      <span className="tabular">
        {from.toLocaleString()}–{to.toLocaleString()} of {total.toLocaleString()}
      </span>
      <div className="flex items-center gap-1">
        <Button
          variant="ghost"
          size="icon-xs"
          aria-label="Previous page"
          disabled={page === 0}
          onClick={() => onPageChange(page - 1)}
        >
          <ChevronLeft />
        </Button>
        <span className="tabular px-1">
          Page {page + 1} of {pageCount}
        </span>
        <Button
          variant="ghost"
          size="icon-xs"
          aria-label="Next page"
          disabled={page >= pageCount - 1}
          onClick={() => onPageChange(page + 1)}
        >
          <ChevronRight />
        </Button>
      </div>
    </div>
  );
}
