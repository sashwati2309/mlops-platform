import { Lock, ToggleRight } from "lucide-react";
import { toast } from "sonner";
import { ErrorState } from "@/components/common/states";
import { TimeAgo } from "@/components/common/time-ago";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { EmptyState } from "@/components/ui/empty-state";
import { Skeleton } from "@/components/ui/skeleton";
import { Switch } from "@/components/ui/switch";
import { useFeatures, useUpdateFeature } from "@/lib/api/hooks";
import type { Feature } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";
import { toastError } from "@/lib/notify";
import { deniedReason } from "@/lib/permissions";

function FeatureRow({ feature: f }: { feature: Feature }) {
  const update = useUpdateFeature();
  const id = `feature-${f.key}`;
  const change = (enabled: boolean) =>
    update.mutate(
      { key: f.key, enabled },
      {
        onSuccess: () => toast.success(`${f.label} switched ${enabled ? "on" : "off"}`),
        onError: (err) => toastError(err, { title: `Couldn't change ${f.label}` }),
      },
    );
  return (
    <li className="flex items-start gap-4 py-3.5 first:pt-0 last:pb-0">
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-2">
          <label id={id} htmlFor={`${id}-switch`} className="text-[13px] font-medium">
            {f.label}
          </label>
          {!f.default && <Badge variant="outline">Off by default</Badge>}
          {f.locked && (
            <Badge variant="outline">
              <Lock className="size-3" aria-hidden /> Fixed by the server
            </Badge>
          )}
        </div>
        <p id={`${id}-text`} className="mt-0.5 text-[13px] text-muted-foreground">
          {f.description}
        </p>
        {f.updated_at && !f.locked && (
          <p className="mt-0.5 text-xs text-muted-foreground">
            Changed <TimeAgo value={f.updated_at} />
            {f.updated_by && ` by ${f.updated_by}`}
          </p>
        )}
      </div>
      <Switch
        id={`${id}-switch`}
        aria-labelledby={id}
        aria-describedby={`${id}-text`}
        checked={f.enabled}
        disabled={f.locked || update.isPending}
        onCheckedChange={change}
      />
    </li>
  );
}

export default function FeatureSettings() {
  const { can, user } = useAuth();
  const features = useFeatures();
  if (!can("features")) {
    return (
      <Card>
        <EmptyState
          icon={ToggleRight}
          title="Admins only"
          description={deniedReason(user?.role, "features")}
        />
      </Card>
    );
  }
  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Features</CardTitle>
          <CardDescription>
            Switch off what you don&apos;t need. A part that is off disappears for everyone; nothing
            is deleted. Models, jobs, monitoring and datasets are always on.
          </CardDescription>
        </div>
      </CardHeader>
      <CardContent>
        {features.isPending ? (
          <div className="space-y-4" aria-hidden>
            {[0, 1, 2].map((i) => (
              <Skeleton key={i} className="h-10" />
            ))}
          </div>
        ) : features.isError ? (
          <ErrorState error={features.error} onRetry={() => void features.refetch()} compact />
        ) : (
          <ul className="divide-y divide-border">
            {features.data.map((f) => (
              <FeatureRow key={f.key} feature={f} />
            ))}
          </ul>
        )}
      </CardContent>
    </Card>
  );
}
