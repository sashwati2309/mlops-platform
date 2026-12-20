import { Check, Monitor, Moon, Sun } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Segmented } from "@/components/ui/segmented";
import { useTheme, type Density, type ThemePreference } from "@/lib/theme";
import { cn } from "@/lib/utils";

function Preview({ dark }: { dark: boolean }) {
  return (
    <div
      className={cn(
        "flex h-24 overflow-hidden rounded-md border",
        dark ? "border-white/10 bg-[#15151a]" : "border-black/10 bg-[#fafafa]",
      )}
      aria-hidden
    >
      <div
        className={cn(
          "w-1/4 space-y-1.5 border-r p-2",
          dark ? "border-white/10 bg-[#18181d]" : "border-black/5 bg-[#f4f4f6]",
        )}
      >
        <div className="size-3 rounded bg-violet-500" />
        {[0, 1, 2].map((i) => (
          <div key={i} className={cn("h-1.5 rounded", dark ? "bg-white/15" : "bg-black/10")} />
        ))}
      </div>
      <div className="flex-1 space-y-2 p-2">
        <div className={cn("h-2 w-1/2 rounded", dark ? "bg-white/25" : "bg-black/20")} />
        <div className="grid grid-cols-2 gap-1.5">
          {[0, 1].map((i) => (
            <div
              key={i}
              className={cn(
                "h-8 rounded border",
                dark ? "border-white/10 bg-[#1d1d23]" : "border-black/10 bg-white",
              )}
            >
              <div className="m-1.5 h-1 w-1/2 rounded bg-violet-500/70" />
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

const THEMES: { value: ThemePreference; label: string; icon: typeof Sun }[] = [
  { value: "light", label: "Light", icon: Sun },
  { value: "dark", label: "Dark", icon: Moon },
  { value: "system", label: "System", icon: Monitor },
];

export default function AppearanceSettings() {
  const { theme, setTheme, density, setDensity } = useTheme();
  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <div>
            <CardTitle>Theme</CardTitle>
            <CardDescription>
              Saved in this browser. System follows your operating system setting.
            </CardDescription>
          </div>
        </CardHeader>
        <CardContent>
          <div role="radiogroup" aria-label="Theme" className="grid gap-3 sm:grid-cols-3">
            {THEMES.map((t) => {
              const active = theme === t.value;
              return (
                <button
                  key={t.value}
                  type="button"
                  role="radio"
                  aria-checked={active}
                  onClick={() => setTheme(t.value)}
                  className={cn(
                    "rounded-xl border p-2.5 text-left transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring",
                    active
                      ? "border-primary ring-1 ring-primary/40"
                      : "border-border hover:border-border-strong",
                  )}
                >
                  {t.value === "system" ? (
                    <div className="grid grid-cols-2 overflow-hidden rounded-md">
                      <div className="[&>div]:rounded-r-none [&>div]:border-r-0">
                        <Preview dark={false} />
                      </div>
                      <div className="[&>div]:rounded-l-none">
                        <Preview dark />
                      </div>
                    </div>
                  ) : (
                    <Preview dark={t.value === "dark"} />
                  )}
                  <span className="mt-2.5 flex items-center gap-2 px-1 text-[13px] font-medium">
                    <t.icon className="size-4 text-muted-foreground" aria-hidden /> {t.label}
                    {active && <Check className="ml-auto size-4 text-brand" aria-hidden />}
                  </span>
                </button>
              );
            })}
          </div>
        </CardContent>
      </Card>
      <Card>
        <CardHeader>
          <div>
            <CardTitle>Density</CardTitle>
            <CardDescription>
              Compact rows fit more data into tables like jobs and predictions.
            </CardDescription>
          </div>
          <Segmented<Density>
            label="Table density"
            value={density}
            onChange={setDensity}
            options={[
              { value: "comfortable", label: "Comfortable" },
              { value: "compact", label: "Compact" },
            ]}
          />
        </CardHeader>
      </Card>
    </div>
  );
}
