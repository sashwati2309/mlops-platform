import { ToggleRight } from "lucide-react";
import { Link, Outlet } from "react-router";
import { Button } from "@/components/ui/button";
import { EmptyState } from "@/components/ui/empty-state";
import { useFeature, useFeatures } from "@/lib/api/hooks";
import type { FeatureKey } from "@/lib/api/types";
import { useAuth } from "@/lib/auth";

/** Route element for an optional part: its pages, or a note that it is switched off. */
export function FeatureGate({ feature }: { feature: FeatureKey }) {
  const enabled = useFeature(feature);
  const { data } = useFeatures();
  const { can } = useAuth();
  if (enabled !== false) return <Outlet />;
  const label = data?.find((f) => f.key === feature)?.label ?? "This page";
  return (
    <div className="py-10">
      <h1 className="sr-only">{label} is switched off</h1>
      <EmptyState
        icon={ToggleRight}
        title={`${label} is switched off`}
        description={
          can("features")
            ? "Switch it on under Settings → Features to use it."
            : "Ask an admin to switch it on under Settings → Features."
        }
        action={
          <Button variant="secondary" size="sm" asChild>
            {can("features") ? (
              <Link to="/settings/features">Open features</Link>
            ) : (
              <Link to="/">Back to overview</Link>
            )}
          </Button>
        }
      />
    </div>
  );
}

/** Shows its children (a button, a card, a tab) unless the optional part is switched off. */
export function IfFeature({
  feature,
  children,
  fallback = null,
}: {
  feature: FeatureKey;
  children: React.ReactNode;
  fallback?: React.ReactNode;
}) {
  return useFeature(feature) === false ? fallback : children;
}
