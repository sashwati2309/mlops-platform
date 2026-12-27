import { Download, Pencil, Printer } from "lucide-react";
import { useState } from "react";
import { Link, useParams } from "react-router";
import { toast } from "sonner";
import { formatActor } from "@/components/common/event-item";
import { MetricDelta } from "@/components/common/metric-delta";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { StatusBadge } from "@/components/common/status-badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import {
  Dialog,
  DialogBody,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/input";
import { Field } from "@/components/ui/label";
import { PageHeader } from "@/components/ui/page-header";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { api } from "@/lib/api/endpoints";
import { useModelCard, useUpdateCardText } from "@/lib/api/hooks";
import type { ModelCard, ModelCardTexts } from "@/lib/api/types";
import {
  formatDateTime,
  formatMetric,
  formatNumber,
  formatPercent,
  humanizeAlgorithm,
  humanizeTrigger,
  metricLabel,
} from "@/lib/format";
import { toastError } from "@/lib/notify";

export default function ModelCardPage() {
  const { name = "", version = "" } = useParams();
  const card = useModelCard(name, Number(version));
  const [editing, setEditing] = useState(false);

  if (card.isError) return <ErrorState error={card.error} onRetry={() => card.refetch()} />;
  if (card.isPending)
    return (
      <div className="space-y-4">
        <Skeleton className="h-8 w-64" />
        <Skeleton className="h-[640px] w-full max-w-4xl rounded-xl" />
      </div>
    );

  const c = card.data;
  const download = async () => {
    try {
      await api.downloadCard(name, c.version);
    } catch (err) {
      toastError(err, { title: "Couldn't download the card" });
    }
  };
  return (
    <>
      <PageHeader
        className="max-w-4xl"
        eyebrow="Model card"
        title={`${c.display_name} · version ${c.version}`}
        description={
          <span className="flex flex-wrap items-center gap-2">
            <StatusBadge status={c.status} />
            Trained {c.trained_at ? formatDateTime(c.trained_at) : <Missing />}
          </span>
        }
        actions={
          <div className="flex flex-wrap gap-2 print:hidden">
            <PermissionGate capability="model_card">
              <Button size="sm" onClick={() => setEditing(true)}>
                <Pencil /> Edit texts
              </Button>
            </PermissionGate>
            <Button size="sm" onClick={download}>
              <Download /> Markdown
            </Button>
            <Button size="sm" onClick={() => window.print()}>
              <Printer /> Print
            </Button>
          </div>
        }
      />
      <CardSheet card={c} />
      <TextDialog card={c} open={editing} onOpenChange={setEditing} />
    </>
  );
}

const Missing = () => <span className="text-muted-foreground italic">not recorded</span>;

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="border-t border-border px-5 py-4 first:border-t-0 print:break-inside-avoid print:px-0">
      <h2 className="mb-2 text-sm font-semibold tracking-tight">{title}</h2>
      {children}
    </section>
  );
}

function Facts({ rows }: { rows: [string, React.ReactNode][] }) {
  return (
    <dl className="grid gap-x-6 gap-y-2 text-[13px] sm:grid-cols-[13rem_1fr]">
      {rows.map(([label, value]) => (
        <div key={label} className="contents max-sm:block">
          <dt className="text-muted-foreground">{label}</dt>
          <dd className="min-w-0 break-words">
            {value === null || value === undefined || value === "" ? <Missing /> : value}
          </dd>
        </div>
      ))}
    </dl>
  );
}

function Prose({ text }: { text: string }) {
  return (
    <p className="max-w-prose text-[13px] leading-relaxed whitespace-pre-line">
      {text || <Missing />}
    </p>
  );
}

const rows = (n: number | null) => (n === null ? null : formatNumber(n));

function CardSheet({ card: c }: { card: ModelCard }) {
  const { training, champion, gate, approval, drift, live } = c;
  return (
    <Card className="max-w-4xl print:border-0 print:shadow-none">
      <Section title="Purpose">
        <Prose text={c.text.purpose || c.description} />
      </Section>
      <Section title="Intended use">
        <Prose text={c.text.intended_use} />
      </Section>
      <Section title="Known limits">
        <Prose text={c.text.limitations} />
        {c.text.updated_at && (
          <p className="mt-2 text-xs text-muted-foreground">
            Texts edited {formatDateTime(c.text.updated_at)} by {formatActor(c.text.updated_by)}.
            They are the same for every version.
          </p>
        )}
      </Section>
      <Section title="Training data">
        <Facts
          rows={[
            ["Source", training.source],
            [
              "Reference data",
              training.reference_dataset_name && (
                <Link
                  to={`/datasets/${training.reference_dataset_id}`}
                  className="text-brand hover:underline"
                >
                  {training.reference_dataset_name}
                </Link>
              ),
            ],
            ["Rows used for training", rows(training.n_train)],
            ["Rows held back for scoring", rows(training.n_test)],
            ["Labelled production rows", rows(training.n_production_rows)],
            ["Target", training.target],
            ["Classes", training.class_names.join(", ")],
            [`Inputs (${training.features.length})`, training.features.join(", ")],
            [
              "Training started by",
              training.started_by &&
                `${formatActor(training.started_by)} (${humanizeTrigger(training.trigger).toLowerCase()})`,
            ],
          ]}
        />
      </Section>
      <Section title="Algorithm">
        <Facts
          rows={[
            ["Algorithm", c.algorithm && humanizeAlgorithm(c.algorithm)],
            ...Object.entries(c.hyperparams).map(([k, v]): [string, React.ReactNode] => [
              k,
              <span key={k} className="font-mono text-xs">
                {v}
              </span>,
            ]),
          ]}
        />
      </Section>
      <Section title="Scores on held-back data">
        <Scores card={c} />
        {!champion && (
          <p className="mt-2 text-xs text-muted-foreground">
            {gate?.reason === "no_champion" ? (
              "There was no champion to compare with."
            ) : (
              <>
                Comparison with the champion at that time: <Missing />.
              </>
            )}
          </p>
        )}
        {champion && !champion.same_data && (
          <p className="mt-2 text-xs text-muted-foreground">
            The champion's scores are from its own training, not from the same rows.
          </p>
        )}
      </Section>
      <Section title="Approval">
        <Facts
          rows={[
            [
              "Gate decision",
              gate && `${gate.passed ? "Passed" : "Rejected"}: ${gate.message ?? "no message"}`,
            ],
            ["Approved", approvalText(c)],
            ...(approval ? [["Reason", approval.reason] as [string, React.ReactNode]] : []),
          ]}
        />
      </Section>
      <Section title="In production">
        <Facts
          rows={[
            [
              "Drift",
              drift && (
                <span className="flex flex-wrap items-center gap-2">
                  <StatusBadge status={drift.status} />
                  {drift.n_drifted} of {drift.n_features} inputs drifted, checked{" "}
                  {formatDateTime(drift.checked_at)}
                </span>
              ),
            ],
            [
              "Live accuracy",
              live &&
                `${formatPercent(live.accuracy)} of ${formatNumber(live.n_labeled)} labelled predictions, last ${live.days} days`,
            ],
          ]}
        />
      </Section>
    </Card>
  );
}

function approvalText({ approval, status }: ModelCard): string | null {
  if (!approval) return ["candidate", "rejected"].includes(status) ? "Never promoted" : null;
  const who = approval.automatic
    ? `Automatically by the gate, in a job of ${formatActor(approval.approved_by)}`
    : `By ${formatActor(approval.approved_by)}`;
  return `${who}, ${formatDateTime(approval.approved_at)}`;
}

function Scores({ card: { metrics, champion } }: { card: ModelCard }) {
  return (
    <TableContainer>
      <Table>
        <TableHeader>
          <TableRow className="hover:bg-transparent">
            <TableHead className="first:pl-0">Metric</TableHead>
            <TableHead className="text-right">This version</TableHead>
            {champion && (
              <>
                <TableHead className="text-right">Champion then (v{champion.version})</TableHead>
                <TableHead className="text-right">Difference</TableHead>
              </>
            )}
          </TableRow>
        </TableHeader>
        <TableBody>
          {Object.entries(metrics).map(([name, value]) => {
            const before = champion?.metrics[name];
            return (
              <TableRow key={name}>
                <TableCell className="h-9 first:pl-0">{metricLabel(name)}</TableCell>
                <TableCell className="tabular h-9 text-right">
                  {formatMetric(name, value)}
                </TableCell>
                {champion && (
                  <>
                    <TableCell className="tabular h-9 text-right">
                      {before === undefined ? <Missing /> : formatMetric(name, before)}
                    </TableCell>
                    <TableCell className="h-9 text-right">
                      <MetricDelta
                        metric={name}
                        delta={before === undefined ? null : value - before}
                      />
                    </TableCell>
                  </>
                )}
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </TableContainer>
  );
}

const TEXTS: [keyof ModelCardTexts, string, string][] = [
  ["purpose", "Purpose", "What question does the model answer, and for whom?"],
  ["intended_use", "Intended use", "Where it may be used, and where it must not be."],
  ["limitations", "Known limits", "Cases where it is known to be wrong or untested."],
];

function TextDialog({
  card,
  open,
  onOpenChange,
}: {
  card: ModelCard;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  const update = useUpdateCardText(card.model_name);
  const submit = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    try {
      await update.mutateAsync(
        Object.fromEntries(TEXTS.map(([key]) => [key, String(form.get(key))])),
      );
      toast.success("Model card saved");
      onOpenChange(false);
    } catch (err) {
      toastError(err, { title: "Couldn't save the card" });
    }
  };
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent size="lg">
        <form onSubmit={submit} className="contents">
          <DialogHeader>
            <DialogTitle>Edit model card</DialogTitle>
            <DialogDescription>
              These texts belong to the model and show on the card of every version.
            </DialogDescription>
          </DialogHeader>
          <DialogBody className="grid gap-4">
            {TEXTS.map(([key, label, hint]) => (
              <Field key={key} label={label} htmlFor={`card-${key}`} hint={hint}>
                <Textarea
                  id={`card-${key}`}
                  name={key}
                  maxLength={5000}
                  defaultValue={card.text[key]}
                  aria-describedby={`card-${key}-hint`}
                />
              </Field>
            ))}
          </DialogBody>
          <DialogFooter>
            <Button size="sm" onClick={() => onOpenChange(false)} type="button">
              Cancel
            </Button>
            <Button size="sm" variant="primary" type="submit" loading={update.isPending}>
              Save
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
