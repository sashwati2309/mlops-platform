import { zodResolver } from "@hookform/resolvers/zod";
import { KeyRound, ShieldAlert, UserPlus, Wand2 } from "lucide-react";
import { useState } from "react";
import { Controller, useForm, useWatch } from "react-hook-form";
import { Link } from "react-router";
import { toast } from "sonner";
import { z } from "zod";
import { PasswordStrengthMeter } from "@/components/common/password-strength";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { Avatar } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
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
import { toastError } from "@/lib/notify";
import { useCreateUser, useUpdateUser, useUsers } from "@/lib/api/hooks";
import type { Role, User } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { generatePassword, MIN_PASSWORD_LENGTH } from "@/lib/password";
import { ROLE_DESCRIPTIONS, ROLE_LABELS } from "@/lib/permissions";

const schema = z.object({
  name: z.string().trim().min(1, "Name is required"),
  email: z.string().trim().email("Enter a valid email"),
  password: z.string().min(MIN_PASSWORD_LENGTH, `At least ${MIN_PASSWORD_LENGTH} characters`),
  role: z.enum(["viewer", "editor", "admin"]),
});
type Values = z.infer<typeof schema>;

function CreateUserForm({ onDone }: { onDone: () => void }) {
  const create = useCreateUser();
  const form = useForm<Values>({
    resolver: zodResolver(schema),
    defaultValues: { name: "", email: "", password: "", role: "viewer" },
  });
  const { errors } = form.formState;
  const submit = form.handleSubmit(async (values) => {
    try {
      const u = await create.mutateAsync(values);
      toast.success(`${u.name} added`, {
        description: `${ROLE_LABELS[u.role]} · share the temporary password securely.`,
      });
      onDone();
    } catch (err) {
      form.setError("root", { message: errorMessage(err) });
    }
  });
  return (
    <form onSubmit={submit} noValidate>
      <DialogHeader>
        <DialogTitle>Add user</DialogTitle>
        <DialogDescription>
          Create an account with a temporary password. They can sign in immediately.
        </DialogDescription>
      </DialogHeader>
      <DialogBody className="space-y-4">
        {errors.root && (
          <p
            role="alert"
            className="rounded-md border border-danger/30 bg-danger-soft px-3 py-2 text-[13px]"
          >
            {errors.root.message}
          </p>
        )}
        <div className="grid gap-4 sm:grid-cols-2">
          <Field label="Name" htmlFor="u-name" error={errors.name?.message}>
            <Input id="u-name" {...form.register("name")} aria-invalid={!!errors.name} />
          </Field>
          <Field label="Email" htmlFor="u-email" error={errors.email?.message}>
            <Input
              id="u-email"
              type="email"
              {...form.register("email")}
              aria-invalid={!!errors.email}
            />
          </Field>
        </div>
        <Field label="Temporary password" htmlFor="u-password" error={errors.password?.message}>
          <Input
            id="u-password"
            type="password"
            autoComplete="new-password"
            {...form.register("password")}
            aria-invalid={!!errors.password}
          />
        </Field>
        <Field label="Role" htmlFor="u-role">
          <Controller
            control={form.control}
            name="role"
            render={({ field }) => (
              <Select value={field.value} onValueChange={field.onChange}>
                <SelectTrigger id="u-role">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {(["viewer", "editor", "admin"] as Role[]).map((r) => (
                    <SelectItem key={r} value={r}>
                      {ROLE_LABELS[r]} — {ROLE_DESCRIPTIONS[r]}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
          />
        </Field>
      </DialogBody>
      <DialogFooter>
        <Button type="button" variant="secondary" size="sm" onClick={onDone}>
          Cancel
        </Button>
        <Button type="submit" variant="primary" size="sm" loading={create.isPending}>
          Add user
        </Button>
      </DialogFooter>
    </form>
  );
}

const resetSchema = z.object({
  password: z.string().min(MIN_PASSWORD_LENGTH, `At least ${MIN_PASSWORD_LENGTH} characters`),
});

/** Admin action: set a new password for another user (`PATCH /users/{id}` with `password`). */
function ResetPasswordForm({ u, onDone }: { u: User; onDone: () => void }) {
  const update = useUpdateUser();
  const [visible, setVisible] = useState(false);
  const form = useForm<{ password: string }>({
    resolver: zodResolver(resetSchema),
    defaultValues: { password: "" },
  });
  const { errors } = form.formState;
  const password = useWatch({ control: form.control, name: "password" });
  const submit = form.handleSubmit(async ({ password: pw }) => {
    try {
      await update.mutateAsync({ id: u.id, password: pw });
      toast.success(`Password reset for ${u.name}`, {
        description: "They were signed out everywhere. Share the new password securely.",
      });
      onDone();
    } catch (err) {
      form.setError("root", { message: errorMessage(err) });
    }
  });
  return (
    <form onSubmit={submit} noValidate>
      <DialogHeader>
        <DialogTitle>Reset password for {u.name}?</DialogTitle>
        <DialogDescription>
          {u.email} is signed out of every session and has to sign in with the new password. Share
          it with them securely; they can change it under Settings → Profile.
        </DialogDescription>
      </DialogHeader>
      <DialogBody className="space-y-3">
        {errors.root && (
          <p
            role="alert"
            className="rounded-md border border-danger/30 bg-danger-soft px-3 py-2 text-[13px]"
          >
            {errors.root.message}
          </p>
        )}
        <Field label="New password" htmlFor="reset-password" error={errors.password?.message}>
          <div className="flex gap-2">
            <Input
              id="reset-password"
              type={visible ? "text" : "password"}
              autoComplete="new-password"
              className="font-mono"
              aria-invalid={!!errors.password}
              aria-describedby={errors.password ? "reset-password-error" : "reset-strength"}
              {...form.register("password")}
            />
            <Button
              type="button"
              variant="secondary"
              size="md"
              onClick={() => {
                form.setValue("password", generatePassword(), { shouldValidate: true });
                setVisible(true);
              }}
            >
              <Wand2 /> Generate
            </Button>
          </div>
        </Field>
        {!errors.password && <PasswordStrengthMeter id="reset-strength" password={password} />}
      </DialogBody>
      <DialogFooter>
        <Button type="button" variant="secondary" size="sm" onClick={onDone}>
          Cancel
        </Button>
        <Button type="submit" variant="danger" size="sm" loading={update.isPending}>
          Reset password
        </Button>
      </DialogFooter>
    </form>
  );
}

function UserRow({
  u,
  self,
  onResetPassword,
}: {
  u: User;
  self: boolean;
  onResetPassword: (u: User) => void;
}) {
  const update = useUpdateUser();
  const change = async (body: Partial<Pick<User, "role" | "is_active">>, msg: string) => {
    try {
      await update.mutateAsync({ id: u.id, ...body });
      toast.success(msg);
    } catch (err) {
      toastError(err, { title: "Couldn't update the user" });
    }
  };
  return (
    <TableRow className={!u.is_active ? "text-muted-foreground" : undefined}>
      <TableCell>
        <div className="flex items-center gap-3">
          <Avatar name={u.name} />
          <div>
            <p className="font-medium">
              {u.name}{" "}
              {self && (
                <Badge variant="neutral" className="ml-1">
                  You
                </Badge>
              )}
            </p>
            <p className="text-xs text-muted-foreground">{u.email}</p>
          </div>
        </div>
      </TableCell>
      <TableCell>
        <Select
          value={u.role}
          onValueChange={(r) =>
            change({ role: r as Role }, `${u.name} is now ${ROLE_LABELS[r as Role]}`)
          }
          disabled={self}
        >
          <SelectTrigger size="sm" className="w-32" aria-label={`Role for ${u.name}`}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {(["viewer", "editor", "admin"] as Role[]).map((r) => (
              <SelectItem key={r} value={r}>
                {ROLE_LABELS[r]}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </TableCell>
      <TableCell className="text-muted-foreground">
        {u.last_login_at ? <TimeAgo value={u.last_login_at} /> : "Never"}
      </TableCell>
      <TableCell>
        <div className="flex items-center gap-2">
          <Switch
            checked={u.is_active}
            disabled={self}
            aria-label={`${u.is_active ? "Deactivate" : "Activate"} ${u.name}`}
            onCheckedChange={(v) =>
              change({ is_active: v }, v ? `${u.name} reactivated` : `${u.name} deactivated`)
            }
          />
          <span className="text-xs text-muted-foreground">
            {u.is_active ? "Active" : "Deactivated"}
          </span>
        </div>
      </TableCell>
      <TableCell className="text-right">
        {self ? (
          <Button variant="ghost" size="xs" asChild>
            <Link to="/settings/profile">
              <KeyRound /> Change yours
            </Link>
          </Button>
        ) : (
          <Button
            variant="ghost"
            size="xs"
            onClick={() => onResetPassword(u)}
            aria-label={`Reset password for ${u.name}`}
          >
            <KeyRound /> Reset password
          </Button>
        )}
      </TableCell>
    </TableRow>
  );
}

export default function UsersSettings() {
  const { user } = useAuth();
  const isAdmin = user?.role === "admin";
  const users = useUsers(isAdmin);
  const [open, setOpen] = useState(false);
  const [resetFor, setResetFor] = useState<User | null>(null);

  if (!isAdmin) {
    return (
      <Card>
        <EmptyState
          icon={ShieldAlert}
          title="Admins only"
          description="User management is restricted to workspace admins."
        />
      </Card>
    );
  }
  return (
    <Card className="overflow-hidden">
      <CardHeader>
        <div>
          <CardTitle>Users</CardTitle>
          <CardDescription>
            Manage who can access the workspace and what they can do. You can&apos;t demote or
            deactivate yourself.
          </CardDescription>
        </div>
        <Button variant="primary" size="sm" onClick={() => setOpen(true)}>
          <UserPlus /> Add user
        </Button>
      </CardHeader>
      {users.isError ? (
        <ErrorState error={users.error} onRetry={() => users.refetch()} />
      ) : (
        <TableContainer>
          <Table>
            <caption className="sr-only">Workspace users</caption>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead>User</TableHead>
                <TableHead>Role</TableHead>
                <TableHead>Last sign-in</TableHead>
                <TableHead>Access</TableHead>
                <TableHead>
                  <span className="sr-only">Actions</span>
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {users.isPending
                ? Array.from({ length: 4 }).map((_, i) => (
                    <TableRow key={i}>
                      {Array.from({ length: 5 }).map((__, j) => (
                        <TableCell key={j}>
                          <Skeleton className="h-4 w-24" />
                        </TableCell>
                      ))}
                    </TableRow>
                  ))
                : users.data.map((u) => (
                    <UserRow
                      key={u.id}
                      u={u}
                      self={u.id === user.id}
                      onResetPassword={setResetFor}
                    />
                  ))}
            </TableBody>
          </Table>
        </TableContainer>
      )}
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent size="md">
          <CreateUserForm onDone={() => setOpen(false)} />
        </DialogContent>
      </Dialog>
      <Dialog open={!!resetFor} onOpenChange={(o) => !o && setResetFor(null)}>
        <DialogContent size="md">
          {resetFor && <ResetPasswordForm u={resetFor} onDone={() => setResetFor(null)} />}
        </DialogContent>
      </Dialog>
    </Card>
  );
}
