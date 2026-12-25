import { Check, Copy } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { cn, copyToClipboard } from "@/lib/utils";

export function CopyButton({
  value,
  label = "Copy",
  className,
}: {
  value: string;
  label?: string;
  className?: string;
}) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      onClick={async () => {
        const ok = await copyToClipboard(value);
        if (ok) {
          setCopied(true);
          setTimeout(() => setCopied(false), 1600);
        } else {
          toast.error("Couldn't copy to clipboard");
        }
      }}
      aria-label={copied ? "Copied" : label}
      className={cn(
        "inline-flex size-7 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none",
        className,
      )}
    >
      {copied ? <Check className="size-3.5 text-success" /> : <Copy className="size-3.5" />}
    </button>
  );
}

export function CodeBlock({
  code,
  language,
  className,
  title,
  wrap,
}: {
  code: string;
  language?: string;
  className?: string;
  title?: string;
  /** Wrap long lines instead of scrolling horizontally (narrow cards). */
  wrap?: boolean;
}) {
  return (
    <div
      className={cn(
        "group relative overflow-hidden rounded-lg border border-border bg-zinc-950 text-zinc-100 dark:bg-black/40",
        className,
      )}
    >
      {(title || language) && (
        <div className="flex items-center justify-between border-b border-white/10 px-3 py-1.5">
          <span className="font-mono text-[11px] tracking-wider text-zinc-400 uppercase">
            {title ?? language}
          </span>
          <CopyButton
            value={code}
            label="Copy code"
            className="text-zinc-400 hover:bg-white/10 hover:text-zinc-100"
          />
        </div>
      )}
      {!title && !language && (
        <CopyButton
          value={code}
          label="Copy code"
          className="absolute top-2 right-2 text-zinc-400 hover:bg-white/10 hover:text-zinc-100"
        />
      )}
      <pre
        // Long lines scroll horizontally, so the block must be reachable by keyboard
        // (WCAG 2.1.1 / axe scrollable-region-focusable).
        // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex
        tabIndex={0}
        className={cn(
          "outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset",
          "overflow-x-auto p-4 font-mono text-[12.5px] leading-relaxed",
          wrap && "break-all whitespace-pre-wrap",
        )}
      >
        <code>{code}</code>
      </pre>
    </div>
  );
}
