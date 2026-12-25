import { AlertTriangle, KeyRound, Plus, Trash2 } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { PermissionGate } from "@/components/common/permission-gate";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Button, buttonVariants } from "@/components/ui/button";
import { Card, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { CodeBlock, CopyButton } from "@/components/ui/code-block";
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
import { errorMessage } from "@/lib/api/errors";
import { toastError } from "@/lib/notify";
import { useApiKeys, useCreateApiKey, useRevokeApiKey } from "@/lib/api/hooks";
import type { ApiKey, ApiKeyCreated } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { formatDate } from "@/lib/format";

function CreateKeyBody({ onDone }: { onDone: () => void }) {
  const create = useCreateApiKey();
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [created, setCreated] = useState<ApiKeyCreated | null>(null);

  if (created) {
    return (
      <>
        <DialogHeader>
          <DialogTitle>Copy your new API key</DialogTitle>
          <DialogDescription>
            This is the only time the full key is shown. Store it in a secret manager — Driftwise
            keeps only a hash.
          </DialogDescription>
        </DialogHeader>
        <DialogBody className="space-y-4">
          <div className="flex items-center gap-2 rounded-lg border border-border-strong bg-subtle p-2 pl-3">
            <code
              className="min-w-0 flex-1 truncate font-mono text-[13px]"
              data-testid="new-api-key"
            >
              {created.key}
            </code>
            <CopyButton value={created.key} label="Copy API key" />
          </div>
          <div className="flex gap-2.5 rounded-lg border border-warning/30 bg-warning-soft px-3 py-2.5 text-[13px]">
            <AlertTriangle className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />
            You won&apos;t be able to see this key again. If you lose it, revoke it and create a new
            one.
          </div>
          <CodeBlock
            language="bash"
            code={`export DRIFTWISE_API_KEY="${created.key}"\ncurl -H "X-API-Key: $DRIFTWISE_API_KEY" ${window.location.origin}/api/v1/models`}
          />
        </DialogBody>
        <DialogFooter>
          <Button variant="primary" size="sm" onClick={onDone}>
            I&apos;ve saved it
          </Button>
        </DialogFooter>
      </>
    );
  }

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) {
      setError("Give the key a name so you can recognise it later.");
      return;
    }
    try {
      setCreated(await create.mutateAsync(name.trim()));
      toast.success("API key created");
    } catch (err) {
      setError(errorMessage(err));
    }
  };

  return (
    <form onSubmit={submit} noValidate>
      <DialogHeader>
        <DialogTitle>Create API key</DialogTitle>
        <DialogDescription>
          Keys authenticate machines (CI, services, notebooks) with the X-API-Key header and act
          with your role.
        </DialogDescription>
      </DialogHeader>
      <DialogBody>
        <Field
          label="Name"
          htmlFor="key-name"
          error={error ?? undefined}
          hint="e.g. ci-pipeline, fraud-service, notebook"
        >
          <Input
            id="key-name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="ci-pipeline"
            aria-invalid={!!error}
          />
        </Field>
      </DialogBody>
      <DialogFooter>
        <Button type="button" variant="secondary" size="sm" onClick={onDone}>
          Cancel
        </Button>
        <Button type="submit" variant="primary" size="sm" loading={create.isPending}>
          Create key
        </Button>
      </DialogFooter>
    </form>
  );
}

export default function ApiKeysSettings() {
  const { can, user } = useAuth();
  const keys = useApiKeys(can("api_keys"));
  const revoke = useRevokeApiKey();
  const [createOpen, setCreateOpen] = useState(false);
  const [toRevoke, setToRevoke] = useState<ApiKey | null>(null);

  if (!can("api_keys")) {
    return (
      <Card>
        <EmptyState
          icon={KeyRound}
          title="API keys need the Editor role"
          description="Viewers can browse everything but can't create keys. Ask an admin for Editor access."
        />
      </Card>
    );
  }

  return (
    <Card className="overflow-hidden">
      <CardHeader>
        <div>
          <CardTitle>API keys</CardTitle>
          <CardDescription>
            {user?.role === "admin" ? "All keys in the workspace." : "Keys you created."} Send them
            as the X-API-Key header.
          </CardDescription>
        </div>
        <PermissionGate capability="api_keys">
          <Button variant="primary" size="sm" onClick={() => setCreateOpen(true)}>
            <Plus /> Create key
          </Button>
        </PermissionGate>
      </CardHeader>
      {keys.isError ? (
        <ErrorState error={keys.error} onRetry={() => keys.refetch()} />
      ) : (
        <TableContainer>
          <Table>
            <caption className="sr-only">API keys</caption>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead>Name</TableHead>
                <TableHead>Key</TableHead>
                <TableHead>Owner</TableHead>
                <TableHead>Created</TableHead>
                <TableHead>Last used</TableHead>
                <TableHead>Status</TableHead>
                <TableHead>
                  <span className="sr-only">Actions</span>
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {keys.isPending
                ? Array.from({ length: 3 }).map((_, i) => (
                    <TableRow key={i}>
                      {Array.from({ length: 7 }).map((__, j) => (
                        <TableCell key={j}>
                          <Skeleton className="h-4 w-20" />
                        </TableCell>
                      ))}
                    </TableRow>
                  ))
                : keys.data.map((k) => (
                    <TableRow
                      key={k.id}
                      className={k.revoked_at ? "text-muted-foreground" : undefined}
                    >
                      <TableCell className="font-medium">{k.name}</TableCell>
                      <TableCell>
                        <code className="rounded bg-muted px-1.5 py-0.5 font-mono text-xs">
                          {k.prefix}…
                        </code>
                      </TableCell>
                      <TableCell className="text-muted-foreground">{k.user_email}</TableCell>
                      <TableCell className="text-muted-foreground">
                        {formatDate(k.created_at)}
                      </TableCell>
                      <TableCell className="text-muted-foreground">
                        {k.last_used_at ? <TimeAgo value={k.last_used_at} /> : "Never"}
                      </TableCell>
                      <TableCell>
                        {k.revoked_at ? (
                          <Badge variant="neutral">Revoked</Badge>
                        ) : (
                          <Badge variant="success" dot>
                            Active
                          </Badge>
                        )}
                      </TableCell>
                      <TableCell className="text-right">
                        {!k.revoked_at && (
                          <Button
                            variant="danger-ghost"
                            size="xs"
                            onClick={() => setToRevoke(k)}
                            aria-label={`Revoke ${k.name}`}
                          >
                            <Trash2 /> Revoke
                          </Button>
                        )}
                      </TableCell>
                    </TableRow>
                  ))}
            </TableBody>
          </Table>
        </TableContainer>
      )}
      {keys.data?.length === 0 && (
        <EmptyState
          icon={KeyRound}
          title="No API keys yet"
          description="Create one to call the prediction API from your services."
        />
      )}

      <Dialog open={createOpen} onOpenChange={setCreateOpen}>
        <DialogContent size="md" onInteractOutside={(e) => e.preventDefault()}>
          <CreateKeyBody onDone={() => setCreateOpen(false)} />
        </DialogContent>
      </Dialog>

      <AlertDialog open={!!toRevoke} onOpenChange={(o) => !o && setToRevoke(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Revoke “{toRevoke?.name}”?</AlertDialogTitle>
            <AlertDialogDescription>
              Requests using this key start failing with 401 immediately. This can&apos;t be undone.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogBody />
          <AlertDialogFooter>
            <AlertDialogCancel>Cancel</AlertDialogCancel>
            <AlertDialogAction
              className={buttonVariants({ variant: "danger", size: "sm" })}
              onClick={async () => {
                if (!toRevoke) return;
                try {
                  await revoke.mutateAsync(toRevoke.id);
                  toast.success(`Revoked ${toRevoke.name}`);
                } catch (err) {
                  toastError(err, { title: "Couldn't revoke the key" });
                }
              }}
            >
              Revoke key
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </Card>
  );
}
