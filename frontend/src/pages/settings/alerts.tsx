import { BellRing, Pencil, Plus, Send, Trash2 } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Button, buttonVariants } from "@/components/ui/button";
import { Card, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogBody,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  Dialog,
  DialogBody,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { EmptyState } from "@/components/ui/empty-state";
import { Input } from "@/components/ui/input";
import { Field } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import {
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { errorMessage } from "@/lib/api/errors";
import {
  useAlertChannels,
  useCreateAlertChannel,
  useDeleteAlertChannel,
  useTestAlertChannel,
  useUpdateAlertChannel,
} from "@/lib/api/hooks";
import type { AlertChannel, AlertKind, AlertMinSeverity } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { toastError } from "@/lib/notify";

const KIND_LABELS: Record<AlertKind, string> = {
  slack: "Slack-compatible",
  webhook: "Generic webhook (JSON)",
};

const SEVERITY_LABELS: Record<AlertMinSeverity, string> = {
  error: "Errors only",
  warning: "Warnings and errors",
  info: "Everything",
};

const GROUPS: { value: string; label: string }[] = [
  { value: "drift.", label: "Drift" },
  { value: "accuracy.", label: "Live accuracy" },
  { value: "job.", label: "Job failures" },
  { value: "model.", label: "Models & versions" },
  { value: "retrain.", label: "Retraining" },
  { value: "dataset.", label: "Datasets" },
  { value: "policy.", label: "Policies" },
  { value: "user.", label: "Users" },
  { value: "api_key.", label: "API keys" },
];

const groupLabel = (value: string) => GROUPS.find((g) => g.value === value)?.label ?? value;

function ChannelForm({ channel, onDone }: { channel: AlertChannel | null; onDone: () => void }) {
  const create = useCreateAlertChannel();
  const update = useUpdateAlertChannel();
  const [name, setName] = useState(channel?.name ?? "");
  const [kind, setKind] = useState<AlertKind>(channel?.kind ?? "slack");
  const [url, setUrl] = useState("");
  const [secret, setSecret] = useState("");
  const [removeSecret, setRemoveSecret] = useState(false);
  const [severity, setSeverity] = useState<AlertMinSeverity>(channel?.min_severity ?? "warning");
  const [types, setTypes] = useState<string[]>(channel?.event_types ?? []);
  const [errors, setErrors] = useState<{ name?: string; url?: string; form?: string }>({});

  // Types set through the API that have no checkbox of their own stay visible (and are kept).
  const options = [
    ...GROUPS,
    ...(channel?.event_types ?? [])
      .filter((t) => !GROUPS.some((g) => g.value === t))
      .map((t) => ({ value: t, label: t })),
  ];

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    const found: typeof errors = {};
    if (!name.trim()) found.name = "Give the channel a name.";
    if ((!channel || url.trim()) && !/^https?:\/\/\S+$/i.test(url.trim())) {
      found.url = "Enter the full address, starting with https:// or http://.";
    }
    setErrors(found);
    if (Object.keys(found).length) return;
    const body = {
      name: name.trim(),
      kind,
      min_severity: severity,
      event_types: types,
      ...(url.trim() && { url: url.trim() }),
      ...(removeSecret ? { secret: "" } : secret && { secret }),
    };
    try {
      if (channel) await update.mutateAsync({ id: channel.id, body });
      else await create.mutateAsync({ ...body, url: url.trim() });
      toast.success(channel ? `Saved ${body.name}` : `Added ${body.name}`);
      onDone();
    } catch (err) {
      setErrors({ form: errorMessage(err) });
    }
  };

  return (
    <form onSubmit={submit} noValidate>
      <DialogHeader>
        <DialogTitle>{channel ? `Edit ${channel.name}` : "Add alert channel"}</DialogTitle>
        <DialogDescription>
          Driftwise sends a request to this address each time a matching event happens.
        </DialogDescription>
      </DialogHeader>
      <DialogBody className="space-y-4">
        <Field label="Name" htmlFor="ch-name" error={errors.name}>
          <Input
            id="ch-name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="#ml-alerts"
            maxLength={200}
            aria-invalid={!!errors.name}
          />
        </Field>
        <Field
          label="Format"
          htmlFor="ch-kind"
          hint={
            kind === "slack"
              ? "Works with Slack and Mattermost incoming webhooks, and Discord URLs ending in /slack."
              : "Sends the whole event as JSON to your own service."
          }
        >
          <Select value={kind} onValueChange={(v) => setKind(v as AlertKind)}>
            <SelectTrigger id="ch-kind">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {Object.entries(KIND_LABELS).map(([value, label]) => (
                <SelectItem key={value} value={value}>
                  {label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
        <Field
          label="Webhook URL"
          htmlFor="ch-url"
          error={errors.url}
          hint={
            channel
              ? `Now ${channel.url_hint}. Leave empty to keep it.`
              : "Treated like a password: it isn't shown again after saving."
          }
        >
          <Input
            id="ch-url"
            type="url"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            placeholder="https://"
            autoComplete="off"
            maxLength={2000}
            aria-invalid={!!errors.url}
          />
        </Field>
        <Field
          label="Signing secret (optional)"
          htmlFor="ch-secret"
          hint={
            channel?.has_secret
              ? "A secret is set. Leave empty to keep it."
              : "Your service can use it to verify that a request came from Driftwise."
          }
        >
          <Input
            id="ch-secret"
            type="password"
            value={secret}
            onChange={(e) => setSecret(e.target.value)}
            autoComplete="new-password"
            maxLength={200}
            disabled={removeSecret}
          />
        </Field>
        {channel?.has_secret && (
          <div className="flex items-center gap-2 text-[13px]">
            <Checkbox
              id="ch-remove-secret"
              checked={removeSecret}
              onCheckedChange={(v) => setRemoveSecret(v === true)}
            />
            <label htmlFor="ch-remove-secret">Remove the signing secret</label>
          </div>
        )}
        <Field label="Send" htmlFor="ch-severity">
          <Select value={severity} onValueChange={(v) => setSeverity(v as AlertMinSeverity)}>
            <SelectTrigger id="ch-severity">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {Object.entries(SEVERITY_LABELS).map(([value, label]) => (
                <SelectItem key={value} value={value}>
                  {label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </Field>
        <fieldset>
          <legend className="text-[13px] font-medium">Only about</legend>
          <p className="mt-0.5 mb-2 text-xs text-muted-foreground">
            Nothing selected means every kind of event.
          </p>
          <div className="grid gap-2 sm:grid-cols-2">
            {options.map((o) => (
              <div key={o.value} className="flex items-center gap-2 text-[13px]">
                <Checkbox
                  id={`ch-type-${o.value}`}
                  checked={types.includes(o.value)}
                  onCheckedChange={(v) =>
                    setTypes((now) =>
                      v === true ? [...now, o.value] : now.filter((t) => t !== o.value),
                    )
                  }
                />
                <label htmlFor={`ch-type-${o.value}`}>{o.label}</label>
              </div>
            ))}
          </div>
        </fieldset>
        {errors.form && (
          <p role="alert" className="text-[13px] text-danger">
            {errors.form}
          </p>
        )}
      </DialogBody>
      <DialogFooter>
        <Button type="button" variant="secondary" size="sm" onClick={onDone}>
          Cancel
        </Button>
        <Button
          type="submit"
          variant="primary"
          size="sm"
          loading={create.isPending || update.isPending}
        >
          {channel ? "Save changes" : "Add channel"}
        </Button>
      </DialogFooter>
    </form>
  );
}

function LastDelivery({ channel }: { channel: AlertChannel }) {
  if (channel.last_error) {
    return (
      <span className="flex flex-wrap items-center gap-1.5">
        <Badge variant="danger">Failed</Badge>
        <span>
          {channel.last_error}
          {channel.last_error_at && (
            <>
              {" · "}
              <TimeAgo value={channel.last_error_at} />
            </>
          )}
        </span>
      </span>
    );
  }
  return channel.last_success_at ? <TimeAgo value={channel.last_success_at} /> : "Nothing sent yet";
}

export default function AlertsSettings() {
  const { can } = useAuth();
  const allowed = can("alerts");
  const channels = useAlertChannels(allowed);
  const update = useUpdateAlertChannel();
  const remove = useDeleteAlertChannel();
  const test = useTestAlertChannel();
  const [editing, setEditing] = useState<AlertChannel | "new" | null>(null);
  const [toDelete, setToDelete] = useState<AlertChannel | null>(null);

  if (!allowed) {
    return (
      <Card>
        <EmptyState
          icon={BellRing}
          title="Alert channels need the Admin role"
          description="Ask an admin to send drift warnings and failures to your team's chat."
        />
      </Card>
    );
  }

  const sendTest = async (channel: AlertChannel) => {
    try {
      const result = await test.mutateAsync(channel.id);
      if (result.ok) toast.success(`Test alert delivered to ${channel.name}`);
      else {
        toast.error(`${channel.name} didn't accept the test`, {
          description: result.error ?? undefined,
        });
      }
    } catch (err) {
      toastError(err, { title: "Couldn't send the test" });
    }
  };

  return (
    <Card className="overflow-hidden">
      <CardHeader>
        <div>
          <CardTitle>Alert channels</CardTitle>
          <CardDescription>
            Send drift warnings, failed jobs and other events to a chat or your own service.
          </CardDescription>
        </div>
        <Button variant="primary" size="sm" onClick={() => setEditing("new")}>
          <Plus /> Add channel
        </Button>
      </CardHeader>
      {channels.isError ? (
        <ErrorState error={channels.error} onRetry={() => channels.refetch()} />
      ) : channels.data?.length === 0 ? (
        <EmptyState
          icon={BellRing}
          title="No alert channels yet"
          description="Add one to hear about drift and failures without opening the console."
        />
      ) : (
        <TableContainer>
          <Table>
            <caption className="sr-only">Alert channels</caption>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead>Channel</TableHead>
                <TableHead>Sends</TableHead>
                <TableHead>Last delivery</TableHead>
                <TableHead>On</TableHead>
                <TableHead>
                  <span className="sr-only">Actions</span>
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {channels.isPending
                ? Array.from({ length: 2 }).map((_, i) => (
                    <TableRow key={i}>
                      {Array.from({ length: 5 }).map((__, j) => (
                        <TableCell key={j}>
                          <Skeleton className="h-4 w-20" />
                        </TableCell>
                      ))}
                    </TableRow>
                  ))
                : channels.data.map((c) => (
                    <TableRow key={c.id} className="[&>td]:py-3">
                      <TableCell>
                        <div className="font-medium">{c.name}</div>
                        <div className="text-xs text-muted-foreground">
                          {c.url_hint}
                          {c.has_secret && " · signed"}
                        </div>
                      </TableCell>
                      <TableCell className="text-muted-foreground">
                        {[SEVERITY_LABELS[c.min_severity], c.event_types.map(groupLabel).join(", ")]
                          .filter(Boolean)
                          .join(" · ")}
                      </TableCell>
                      <TableCell className="text-muted-foreground">
                        <LastDelivery channel={c} />
                      </TableCell>
                      <TableCell>
                        <Switch
                          checked={c.enabled}
                          disabled={update.isPending}
                          aria-label={`Send alerts to ${c.name}`}
                          onCheckedChange={(enabled) =>
                            update.mutate(
                              { id: c.id, body: { enabled } },
                              {
                                onError: (err) =>
                                  toastError(err, { title: "Couldn't update the channel" }),
                              },
                            )
                          }
                        />
                      </TableCell>
                      <TableCell className="text-right whitespace-nowrap">
                        <Button
                          variant="ghost"
                          size="xs"
                          loading={test.isPending && test.variables === c.id}
                          onClick={() => void sendTest(c)}
                          aria-label={`Send a test to ${c.name}`}
                        >
                          <Send /> Test
                        </Button>
                        <Button
                          variant="ghost"
                          size="xs"
                          onClick={() => setEditing(c)}
                          aria-label={`Edit ${c.name}`}
                        >
                          <Pencil /> Edit
                        </Button>
                        <Button
                          variant="danger-ghost"
                          size="xs"
                          onClick={() => setToDelete(c)}
                          aria-label={`Delete ${c.name}`}
                        >
                          <Trash2 /> Delete
                        </Button>
                      </TableCell>
                    </TableRow>
                  ))}
            </TableBody>
          </Table>
        </TableContainer>
      )}

      <Dialog open={!!editing} onOpenChange={(o) => !o && setEditing(null)}>
        <DialogContent size="md">
          {editing && (
            <ChannelForm
              channel={editing === "new" ? null : editing}
              onDone={() => setEditing(null)}
            />
          )}
        </DialogContent>
      </Dialog>

      <AlertDialog open={!!toDelete} onOpenChange={(o) => !o && setToDelete(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Delete “{toDelete?.name}”?</AlertDialogTitle>
            <AlertDialogDescription>
              Alerts stop at once, including any still waiting to be sent. To pause them instead,
              switch the channel off.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogBody />
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              className={buttonVariants({ variant: "danger", size: "sm" })}
              onClick={async () => {
                if (!toDelete) return;
                try {
                  await remove.mutateAsync(toDelete.id);
                  toast.success(`Deleted ${toDelete.name}`);
                } catch (err) {
                  toastError(err, { title: "Couldn't delete the channel" });
                }
              }}
            >
              Delete channel
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </Card>
  );
}
