import { ShieldCheck } from "lucide-react";
import { TimeAgo } from "@/components/common/time-ago";
import { Avatar } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { useAuth } from "@/lib/auth";
import { formatDate } from "@/lib/format";
import { ROLE_DESCRIPTIONS, ROLE_LABELS } from "@/lib/permissions";
import type { Role } from "@/lib/api/types";
import { cn } from "@/lib/utils";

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
    </div>
  );
}
