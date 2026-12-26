import { passwordStrength } from "@/lib/password";
import { cn } from "@/lib/utils";

const TONES = ["bg-danger", "bg-danger", "bg-warning", "bg-success", "bg-success"] as const;

/** Four-segment strength meter with a label and a hint, linked to its input by `id`. */
export function PasswordStrengthMeter({ id, password }: { id: string; password: string }) {
  const s = passwordStrength(password);
  return (
    <div id={id} className="space-y-1.5" aria-live="polite">
      <div className="flex gap-1" aria-hidden>
        {[1, 2, 3, 4].map((i) => (
          <span
            key={i}
            className={cn(
              "h-1 flex-1 rounded-full transition-colors",
              password && i <= Math.max(1, s.score) ? TONES[s.score] : "bg-muted",
            )}
          />
        ))}
      </div>
      <p className="text-xs text-muted-foreground">
        {s.label && <span className="font-medium text-foreground">{s.label}. </span>}
        {s.hint}
      </p>
    </div>
  );
}
