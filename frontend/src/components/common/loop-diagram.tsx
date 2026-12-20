import { Activity, Brain, Radar, RefreshCcw, Rocket, type LucideIcon } from "lucide-react";
import { motion, useReducedMotion } from "motion/react";

const STAGES: { label: string; icon: LucideIcon; caption: string }[] = [
  { label: "Train", icon: Brain, caption: "reference + feedback" },
  { label: "Promote", icon: Rocket, caption: "gated by policy" },
  { label: "Serve", icon: Activity, caption: "hot-reloaded alias" },
  { label: "Monitor", icon: Radar, caption: "KS · PSI · JS" },
  { label: "Retrain", icon: RefreshCcw, caption: "on drift" },
];

/** Decorative closed-loop illustration for the login brand panel (white-on-dark). */
export function LoopDiagram() {
  const reduce = useReducedMotion();
  return (
    <div aria-hidden className="relative">
      <div className="relative grid grid-cols-5 gap-2">
        {/* connecting rail */}
        <div className="absolute top-6 right-[10%] left-[10%] h-px bg-gradient-to-r from-white/10 via-white/40 to-white/10" />
        {!reduce && (
          <motion.div
            className="absolute top-[22px] size-2 rounded-full bg-white shadow-[0_0_12px_4px_rgba(167,139,250,0.7)]"
            initial={{ left: "10%" }}
            animate={{ left: ["10%", "90%"] }}
            transition={{ duration: 4.5, repeat: Infinity, ease: "easeInOut", repeatDelay: 0.6 }}
          />
        )}
        {STAGES.map((s, i) => (
          <motion.div
            key={s.label}
            className="relative flex flex-col items-center text-center"
            initial={reduce ? false : { opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.25 + i * 0.08, duration: 0.5 }}
          >
            <div className="flex size-12 items-center justify-center rounded-xl border border-white/15 bg-white/[0.07] shadow-[inset_0_1px_0_rgba(255,255,255,0.12)] backdrop-blur">
              <s.icon className="size-5 text-violet-200" />
            </div>
            <p className="mt-2.5 text-[13px] font-medium text-white">{s.label}</p>
            <p className="mt-0.5 text-[11px] leading-tight text-white/50">{s.caption}</p>
          </motion.div>
        ))}
      </div>
      {/* return path */}
      <svg viewBox="0 0 400 40" className="mt-3 h-8 w-full" preserveAspectRatio="none">
        <defs>
          <linearGradient id="loop-return" x1="0" x2="1">
            <stop offset="0" stopColor="white" stopOpacity="0.35" />
            <stop offset="1" stopColor="white" stopOpacity="0.08" />
          </linearGradient>
        </defs>
        <path
          d="M360 4 C 360 30, 340 34, 300 34 L 100 34 C 60 34, 40 30, 40 4"
          fill="none"
          stroke="url(#loop-return)"
          strokeWidth="1.5"
          strokeDasharray="4 5"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
      <p className="-mt-1 text-center text-[11px] tracking-[0.18em] text-white/40 uppercase">
        closed loop
      </p>
    </div>
  );
}
