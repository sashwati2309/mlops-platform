import { toast } from "sonner";
import { buttonVariants } from "@/components/ui/button";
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
} from "@/components/ui/dialog";
import type { ModelSummary } from "@/lib/api/types";
import { toastError } from "@/lib/notify";

export function ArchiveDialog({
  model,
  open,
  onOpenChange,
  onConfirm,
}: {
  model: ModelSummary;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onConfirm: () => Promise<unknown>;
}) {
  const submit = async () => {
    try {
      await onConfirm();
      toast.success(`${model.display_name} archived`);
    } catch (err) {
      toastError(err, { title: "Couldn't archive the model" });
    }
  };
  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>Archive {model.display_name}?</AlertDialogTitle>
          <AlertDialogDescription>
            {model.champion
              ? `Champion v${model.champion.version} stops serving predictions, and applications that call it get an error. `
              : ""}
            Scheduled drift checks and retraining stop. Nothing is deleted, and you can restore the
            model at any time.
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogBody />
        <AlertDialogFooter>
          <AlertDialogCancel>Cancel</AlertDialogCancel>
          <AlertDialogAction
            className={buttonVariants({ variant: "danger", size: "sm" })}
            onClick={submit}
          >
            Archive model
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
