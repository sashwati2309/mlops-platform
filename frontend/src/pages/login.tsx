import { zodResolver } from "@hookform/resolvers/zod";
import { ArrowRight, Eye, EyeOff, Info, LockKeyhole, TimerReset } from "lucide-react";
import { motion, useReducedMotion } from "motion/react";
import { useEffect, useState } from "react";
import { useForm, useWatch } from "react-hook-form";
import { Navigate, useNavigate, useSearchParams } from "react-router";
import { z } from "zod";
import { LoopDiagram } from "@/components/common/loop-diagram";
import { Logo } from "@/components/common/logo";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Field } from "@/components/ui/label";
import { ApiError } from "@/lib/api/client";
import { errorMessage, formatWait } from "@/lib/api/errors";
import { useSystemInfo } from "@/lib/api/hooks";
import { useAuth } from "@/lib/auth";
import { pageTitle } from "@/lib/page-title";
import { APP_NAME, APP_TAGLINE, DEMO_ACCOUNTS } from "@/lib/constants";
import { formatClock, useCountdown } from "@/lib/use-countdown";
import { cn } from "@/lib/utils";

/**
 * One-line summary of what each demo role can do (see lib/permissions.ts). Kept short enough to
 * fit a third of the sign-in column without truncating.
 */
const ROLE_HINT: Record<string, string> = {
  admin: "Full access",
  editor: "Train & promote",
  viewer: "Read-only",
};

const schema = z.object({
  email: z.string().trim().min(1, "Email is required").email("Enter a valid email address"),
  password: z.string().min(1, "Password is required"),
});
type FormValues = z.infer<typeof schema>;

function safeNext(next: string | null): string {
  // Only allow same-app relative paths to avoid open redirects.
  if (!next || !next.startsWith("/") || next.startsWith("//") || next.startsWith("/login"))
    return "/";
  return next;
}

function BrandPanel() {
  const reduce = useReducedMotion();
  useEffect(() => {
    document.title = pageTitle(["Sign in"]);
  }, []);
  return (
    <div className="relative hidden overflow-hidden border-r border-white/10 bg-[oklch(0.13_0.02_285)] text-white lg:flex lg:flex-col">
      {/* Mesh gradient */}
      <div aria-hidden className="absolute inset-0">
        <div className="absolute -top-1/4 -left-1/4 size-[80%] animate-gradient rounded-full bg-[radial-gradient(circle,oklch(0.55_0.24_285/0.55),transparent_60%)] blur-2xl" />
        <div className="absolute -right-1/4 -bottom-1/3 size-[85%] animate-gradient rounded-full bg-[radial-gradient(circle,oklch(0.55_0.18_250/0.45),transparent_60%)] blur-2xl [animation-delay:-6s]" />
        <div className="absolute top-1/2 left-1/3 size-[50%] animate-gradient rounded-full bg-[radial-gradient(circle,oklch(0.65_0.2_330/0.25),transparent_65%)] blur-2xl [animation-delay:-11s]" />
        <div className="bg-grid absolute inset-0 [mask-image:linear-gradient(to_bottom,black,transparent_85%)] opacity-60 [--foreground:white]" />
      </div>
      <div className="relative flex flex-1 flex-col p-10 xl:p-14">
        <Logo className="[&_span]:text-white" />
        <div className="my-auto max-w-lg py-12">
          <motion.h2
            initial={reduce ? false : { opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, ease: [0.16, 1, 0.3, 1] }}
            className="text-4xl leading-[1.1] font-semibold tracking-tight text-balance xl:text-5xl"
          >
            Models that notice when the world changes.
          </motion.h2>
          <motion.p
            initial={reduce ? false : { opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.08, ease: [0.16, 1, 0.3, 1] }}
            className="mt-5 text-base leading-relaxed text-white/70"
          >
            {APP_TAGLINE} Drift detection, gated promotion and retraining on labelled production
            data — in one closed loop.
          </motion.p>
          <motion.div
            initial={reduce ? false : { opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7, delay: 0.18, ease: [0.16, 1, 0.3, 1] }}
            className="mt-10"
          >
            <LoopDiagram />
          </motion.div>
        </div>
        <div className="flex items-center gap-6 text-xs text-white/50">
          <span>MLflow registry · FastAPI · React</span>
          <span className="ml-auto">Self-hosted</span>
        </div>
      </div>
    </div>
  );
}

export default function LoginPage() {
  const { login, user } = useAuth();
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const info = useSystemInfo();
  const [showPassword, setShowPassword] = useState(false);
  const [serverError, setServerError] = useState<string | null>(null);
  const lockout = useCountdown();
  const [lockoutTotal, setLockoutTotal] = useState(0);
  const next = safeNext(params.get("next"));
  const expiredParam = params.get("expired");
  const revoked = expiredParam === "revoked";
  const expired = expiredParam === "1" || revoked;

  const form = useForm<FormValues>({
    resolver: zodResolver(schema),
    defaultValues: { email: "", password: "" },
  });
  const { errors, isSubmitting } = form.formState;
  const email = useWatch({ control: form.control, name: "email" });

  if (user) return <Navigate to={next} replace />;

  const onSubmit = form.handleSubmit(async (values) => {
    setServerError(null);
    try {
      await login(values);
      navigate(next, { replace: true });
    } catch (err) {
      if (err instanceof ApiError && err.code === "rate_limited" && err.retryAfter) {
        // The API paused sign-in for this account and address: count down Retry-After.
        setLockoutTotal(err.retryAfter);
        lockout.start(err.retryAfter);
        return;
      }
      setServerError(errorMessage(err));
    }
  });

  const fillDemo = (email: string, password: string) => {
    form.setValue("email", email, { shouldValidate: true });
    form.setValue("password", password, { shouldValidate: true });
    setServerError(null);
  };

  return (
    <div className="grid min-h-dvh lg:grid-cols-[1.1fr_1fr]">
      <BrandPanel />
      <div className="flex flex-col px-6 py-10 sm:px-10">
        <div className="lg:hidden">
          <Logo />
        </div>
        <div className="mx-auto flex w-full max-w-sm flex-1 flex-col justify-center py-10">
          <div className="mb-8 space-y-2">
            <h1 className="text-2xl font-semibold tracking-tight">Sign in to {APP_NAME}</h1>
            <p className="text-[13px] text-muted-foreground">
              Welcome back. Enter your workspace credentials to continue.
            </p>
          </div>

          {expired && !serverError && !lockout.active && (
            <div
              role="status"
              className="mb-5 flex gap-2.5 rounded-lg border border-warning/30 bg-warning-soft px-3 py-2.5 text-[13px] text-foreground"
            >
              <Info className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />
              {revoked
                ? "Your password was changed, so you were signed out everywhere. Sign in with the new password."
                : "Your session expired. Sign in again to pick up where you left off."}
            </div>
          )}
          {lockout.active && (
            <div
              role="alert"
              className="mb-5 flex gap-2.5 rounded-lg border border-danger/30 bg-danger-soft px-3 py-2.5 text-[13px] text-foreground"
            >
              <TimerReset className="mt-0.5 size-4 shrink-0 text-danger" aria-hidden />
              <p>
                Too many failed sign-in attempts. For your security, sign-in is paused — try again
                in{" "}
                <span aria-hidden className="tabular font-medium">
                  {formatClock(lockout.remaining)}
                </span>
                <span className="sr-only">{formatWait(lockoutTotal)}</span>.
              </p>
            </div>
          )}
          {serverError && !lockout.active && (
            <div
              role="alert"
              className="mb-5 flex gap-2.5 rounded-lg border border-danger/30 bg-danger-soft px-3 py-2.5 text-[13px] text-foreground"
            >
              <LockKeyhole className="mt-0.5 size-4 shrink-0 text-danger" aria-hidden />
              {serverError}
            </div>
          )}

          <form onSubmit={onSubmit} noValidate className="space-y-4">
            <Field label="Email" htmlFor="email" error={errors.email?.message}>
              <Input
                id="email"
                type="email"
                autoComplete="email"
                placeholder="you@company.com"
                aria-invalid={!!errors.email}
                aria-describedby={errors.email ? "email-error" : undefined}
                {...form.register("email")}
              />
            </Field>
            <Field label="Password" htmlFor="password" error={errors.password?.message}>
              <div className="relative">
                <Input
                  id="password"
                  type={showPassword ? "text" : "password"}
                  autoComplete="current-password"
                  placeholder="••••••••"
                  className="pr-10"
                  aria-invalid={!!errors.password}
                  aria-describedby={errors.password ? "password-error" : undefined}
                  {...form.register("password")}
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((s) => !s)}
                  className="absolute inset-y-0 right-0 flex w-10 items-center justify-center rounded-r-md text-muted-foreground outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
                  aria-label={showPassword ? "Hide password" : "Show password"}
                >
                  {showPassword ? <EyeOff className="size-4" /> : <Eye className="size-4" />}
                </button>
              </div>
            </Field>
            <Button
              type="submit"
              variant="primary"
              size="lg"
              className="w-full"
              loading={isSubmitting}
              disabled={lockout.active}
            >
              {lockout.active ? (
                <span className="tabular">Try again in {formatClock(lockout.remaining)}</span>
              ) : (
                <>Sign in {!isSubmitting && <ArrowRight />}</>
              )}
            </Button>
          </form>

          {info.data?.demo_mode && (
            <div className="mt-8 rounded-xl border border-border bg-card p-4 shadow-xs">
              <div className="flex items-center gap-2">
                <span className="size-1.5 rounded-full bg-warning" aria-hidden />
                <p className="text-[13px] font-medium">Demo workspace</p>
              </div>
              <p className="mt-1 text-xs text-muted-foreground">
                Pick a role to fill in its credentials. Password for every account:{" "}
                <code className="rounded bg-muted px-1 py-0.5 text-foreground">driftwise</code>
              </p>
              <div className="mt-3 grid grid-cols-3 gap-2">
                {DEMO_ACCOUNTS.map((a) => (
                  <button
                    key={a.role}
                    type="button"
                    onClick={() => fillDemo(a.email, a.password)}
                    title={a.email}
                    className={cn(
                      "rounded-lg border border-border px-2 py-2 text-left transition-colors outline-none hover:border-brand/50 hover:bg-brand-soft focus-visible:ring-2 focus-visible:ring-ring",
                      email === a.email && "border-brand/60 bg-brand-soft",
                    )}
                  >
                    <span className="block text-xs font-medium capitalize">{a.role}</span>
                    <span className="block truncate text-[11px] text-muted-foreground">
                      {ROLE_HINT[a.role]}
                    </span>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
        <p className="text-center text-xs text-muted-foreground">
          {APP_NAME} {info.data ? `v${info.data.version}` : ""} · Need access? Ask a workspace
          admin.
        </p>
      </div>
    </div>
  );
}
