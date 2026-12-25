import { zodResolver } from "@hookform/resolvers/zod";
import { ShieldCheck } from "lucide-react";
import { useForm, useWatch } from "react-hook-form";
import { toast } from "sonner";
import { z } from "zod";
import { PasswordStrengthMeter } from "@/components/common/password-strength";
import { TimeAgo } from "@/components/common/time-ago";
import { Avatar } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Field } from "@/components/ui/label";
import { ApiError } from "@/lib/api/client";
import { errorMessage } from "@/lib/api/errors";
import { useAuth } from "@/lib/auth";
import { formatDate } from "@/lib/format";
import { ROLE_DESCRIPTIONS, ROLE_LABELS } from "@/lib/permissions";
import type { Role } from "@/lib/api/types";
import { MIN_PASSWORD_LENGTH } from "@/lib/password";
import { cn } from "@/lib/utils";

const passwordSchema = z
  .object({
    current: z.string().min(1, "Enter your current password"),
    next: z.string().min(MIN_PASSWORD_LENGTH, `At least ${MIN_PASSWORD_LENGTH} characters`),
    confirm: z.string(),
  })
  .refine((v) => v.next !== v.current, {
    path: ["next"],
    message: "Choose a password you aren't using now",
  })
  .refine((v) => v.confirm === v.next, { path: ["confirm"], message: "Passwords don't match" });
type PasswordValues = z.infer<typeof passwordSchema>;

function ChangePasswordCard() {
  const { changePassword, user } = useAuth();
  const form = useForm<PasswordValues>({
    resolver: zodResolver(passwordSchema),
    defaultValues: { current: "", next: "", confirm: "" },
  });
  const { errors, isSubmitting } = form.formState;
  const next = useWatch({ control: form.control, name: "next" });

  const submit = form.handleSubmit(async (values) => {
    try {
      await changePassword(values.current, values.next);
      form.reset();
      toast.success("Password changed", {
        description: "You stay signed in here; other sessions were signed out.",
      });
    } catch (err) {
      if (err instanceof ApiError && err.code === "invalid_password")
        form.setError("current", { message: "That isn't your current password" });
      else form.setError("root", { message: errorMessage(err) });
    }
  });

  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Change password</CardTitle>
          <CardDescription>
            Changing it signs you out everywhere else; this session continues with a fresh token.
          </CardDescription>
        </div>
      </CardHeader>
      <CardContent>
        <form onSubmit={submit} noValidate className="grid max-w-md gap-4">
          {errors.root && (
            <p
              role="alert"
              className="rounded-md border border-danger/30 bg-danger-soft px-3 py-2 text-[13px]"
            >
              {errors.root.message}
            </p>
          )}
          {/* Lets password managers pair the new password with this account. */}
          <input
            type="email"
            name="username"
            autoComplete="username"
            value={user?.email ?? ""}
            readOnly
            hidden
          />
          <Field label="Current password" htmlFor="pw-current" error={errors.current?.message}>
            <Input
              id="pw-current"
              type="password"
              autoComplete="current-password"
              aria-invalid={!!errors.current}
              aria-describedby={errors.current ? "pw-current-error" : undefined}
              {...form.register("current")}
            />
          </Field>
          <Field label="New password" htmlFor="pw-new" error={errors.next?.message}>
            <Input
              id="pw-new"
              type="password"
              autoComplete="new-password"
              aria-invalid={!!errors.next}
              aria-describedby={errors.next ? "pw-new-error" : "pw-new-strength"}
              {...form.register("next")}
            />
          </Field>
          {!errors.next && <PasswordStrengthMeter id="pw-new-strength" password={next} />}
          <Field label="Confirm new password" htmlFor="pw-confirm" error={errors.confirm?.message}>
            <Input
              id="pw-confirm"
              type="password"
              autoComplete="new-password"
              aria-invalid={!!errors.confirm}
              aria-describedby={errors.confirm ? "pw-confirm-error" : undefined}
              {...form.register("confirm")}
            />
          </Field>
          <div>
            <Button type="submit" variant="primary" size="sm" loading={isSubmitting}>
              Change password
            </Button>
          </div>
        </form>
      </CardContent>
    </Card>
  );
}

export default function ProfileSettings() {
  const { user } = useAuth();
  if (!user) return null;
  return (
    <div className="space-y-4">
      <Card>
        <CardContent className="flex flex-col gap-5 p-6 sm:flex-row sm:items-center">
          <Avatar name={user.name} className="size-16 text-lg" />
          <div className="min-w-0 flex-1">
            <h2 className="text-lg font-semibold tracking-tight">{user.name}</h2>
            <p className="text-[13px] text-muted-foreground">{user.email}</p>
            <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
              <Badge variant="brand">
                <ShieldCheck /> {ROLE_LABELS[user.role]}
              </Badge>
              <span>Member since {formatDate(user.created_at)}</span>
              <span aria-hidden>·</span>
              <span>
                Last sign-in <TimeAgo value={user.last_login_at} />
              </span>
            </div>
          </div>
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <div>
            <CardTitle>Your role</CardTitle>
            <CardDescription>Roles are managed by workspace admins.</CardDescription>
          </div>
        </CardHeader>
        <CardContent className="grid gap-3 md:grid-cols-3">
          {(["viewer", "editor", "admin"] as Role[]).map((r) => (
            <div
              key={r}
              className={cn(
                "rounded-lg border p-4",
                r === user.role ? "border-primary bg-brand-soft" : "border-border",
              )}
              aria-current={r === user.role ? "true" : undefined}
            >
              <p className="flex items-center justify-between text-[13px] font-medium">
                {ROLE_LABELS[r]}
                {r === user.role && <Badge variant="brand">You</Badge>}
              </p>
              <p className="mt-1 text-xs text-muted-foreground">{ROLE_DESCRIPTIONS[r]}</p>
            </div>
          ))}
        </CardContent>
      </Card>
      <ChangePasswordCard />
    </div>
  );
}
