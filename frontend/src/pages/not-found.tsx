import { ArrowLeft, Compass } from "lucide-react";
import { Link } from "react-router";
import { Button } from "@/components/ui/button";
import { useCommandPalette } from "@/components/layout/command-palette";

export default function NotFoundPage() {
  const { setOpen } = useCommandPalette();
  return (
    <div className="relative flex flex-col items-center justify-center overflow-hidden py-24 text-center">
      <div
        aria-hidden
        className="bg-grid pointer-events-none absolute inset-0 [mask-image:radial-gradient(ellipse_at_center,black_20%,transparent_70%)]"
      />
      <p className="relative font-mono text-7xl font-semibold tracking-tighter text-brand/90">
        404
      </p>
      <h1 className="relative mt-4 text-xl font-semibold tracking-tight">This page drifted away</h1>
      <p className="relative mt-2 max-w-sm text-[13px] text-muted-foreground">
        The page you&apos;re looking for doesn&apos;t exist or was moved. Check the address or
        search for what you need.
      </p>
      <div className="relative mt-6 flex gap-2">
        <Button variant="primary" size="sm" asChild>
          <Link to="/">
            <ArrowLeft /> Back to overview
          </Link>
        </Button>
        <Button variant="secondary" size="sm" onClick={() => setOpen(true)}>
          <Compass /> Search
        </Button>
      </div>
    </div>
  );
}
