/**
 * Guards WCAG AA contrast (≥ 4.5:1 for text) of the design tokens in both themes.
 * Parses the OKLCH custom properties in globals.css and converts them to sRGB.
 */
import { describe, expect, it } from "vitest";
import css from "./globals.css?raw";

type RGB = [number, number, number];

function oklchToSrgb(L: number, C: number, h: number): RGB {
  const a = C * Math.cos((h * Math.PI) / 180);
  const b = C * Math.sin((h * Math.PI) / 180);
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  const lin = [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ];
  return lin.map((x) => {
    const c = Math.min(1, Math.max(0, x));
    return c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055;
  }) as RGB;
}

function tokens(selector: string): Record<string, string> {
  const start = css.indexOf(`${selector} {`);
  const block = css.slice(start, css.indexOf("}", start));
  return Object.fromEntries(
    [...block.matchAll(/--([\w-]+): (oklch\([^)]*\))/g)].map((m) => [m[1]!, m[2]!]),
  );
}

function color(value: string, background?: RGB): RGB {
  const m = /oklch\(([\d.]+) ([\d.]+) ([\d.]+)(?: \/ ([\d.]+))?\)/.exec(value)!;
  const rgb = oklchToSrgb(Number(m[1]), Number(m[2]), Number(m[3]));
  const alpha = m[4] ? Number(m[4]) : 1;
  return alpha < 1 && background
    ? (rgb.map((c, i) => alpha * c + (1 - alpha) * background[i]!) as RGB)
    : rgb;
}

function luminance([r, g, b]: RGB) {
  const lin = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  return 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
}

function contrast(a: RGB, b: RGB) {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x) as [number, number];
  return (hi + 0.05) / (lo + 0.05);
}

describe.each([
  ["light", ":root"],
  ["dark", ".dark"],
])("%s theme tokens", (_name, selector) => {
  const t = tokens(selector);
  const card = color(t.card!);
  const background = color(t.background!);

  it.each(["foreground", "muted-foreground", "brand"])(
    "%s text is AA on background and card",
    (fg) => {
      expect(contrast(color(t[fg]!), background)).toBeGreaterThanOrEqual(4.5);
      expect(contrast(color(t[fg]!), card)).toBeGreaterThanOrEqual(4.5);
    },
  );

  it.each(["success", "warning", "danger", "info"])(
    "%s badge text is AA on its soft background",
    (s) => {
      const soft = color(t[`${s}-soft`]!, card);
      expect(contrast(color(t[s]!), soft)).toBeGreaterThanOrEqual(4.5);
    },
  );

  it("primary buttons keep white text AA", () => {
    expect(contrast([1, 1, 1], color(t.primary!))).toBeGreaterThanOrEqual(4.5);
  });

  it("muted text stays AA on muted surfaces", () => {
    expect(contrast(color(t["muted-foreground"]!), color(t.muted!, card))).toBeGreaterThanOrEqual(
      4.5,
    );
  });
});
