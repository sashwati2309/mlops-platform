import { Download } from "lucide-react";
import { useState } from "react";
import { PermissionGate } from "@/components/common/permission-gate";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api/endpoints";
import type { Job } from "@/lib/api/types";
import { formatDateTime } from "@/lib/format";
import { toastError } from "@/lib/notify";

/** Downloads the result of a finished batch, or says that it was deleted. */
export function BatchDownloadButton({ job }: { job: Job }) {
  const [loading, setLoading] = useState(false);
  // Read once: whether a result expires while the page is open does not matter.
  const [now] = useState(() => Date.now());
  const expiresAt = job.result?.expires_at;
  if (expiresAt && Date.parse(expiresAt) < now)
    return <span className="text-xs text-muted-foreground">Deleted</span>;
  const download = async () => {
    setLoading(true);
    try {
      await api.downloadBatch(job);
    } catch (err) {
      toastError(err, { title: "Couldn't download the result" });
    } finally {
      setLoading(false);
    }
  };
  return (
    <PermissionGate capability="predict">
      <Button
        size="xs"
        variant="secondary"
        onClick={download}
        loading={loading}
        title={expiresAt && `Available until ${formatDateTime(expiresAt)}`}
        aria-label={`Download the result of job ${job.id}`}
      >
        <Download /> CSV
      </Button>
    </PermissionGate>
  );
}
