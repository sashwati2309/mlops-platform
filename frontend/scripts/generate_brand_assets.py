"""Generate Driftwise raster brand assets (favicons, app icons, Open Graph image).

Usage (from frontend/):  python scripts/generate_brand_assets.py
Requires Pillow. Uses the Inter font if installed system-wide, otherwise Pillow's default font.
Outputs into public/: favicon-32.png, apple-touch-icon.png, icon-192.png, icon-512.png, og-image.png.
The vector source of truth for the logomark is public/favicon.svg / src/components/common/logo.tsx.
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

PUBLIC = Path(__file__).resolve().parent.parent / "public"
VIOLET = (139, 92, 246)
INDIGO = (79, 70, 229)


def lerp(a: tuple[int, ...], b: tuple[int, ...], t: float) -> tuple[int, ...]:
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def bezier(p0, p1, p2, p3, steps=40):
    for i in range(steps + 1):
        t = i / steps
        u = 1 - t
        yield (
            u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0],
            u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1],
        )


def wave_points(scale: float, dy: float = 0.0, amp: float = 5.0):
    """A logomark wave (same curves as favicon.svg) in a 32-unit box."""
    base = 15.0 + dy
    top = base - amp
    segs = [
        ((6.5, base), (9.1, base), (9.9, top), (12.7, top)),
        ((12.7, top), (15.5, top), (16.0, base), (18.8, base)),
        ((18.8, base), (21.6, base), (22.4, top), (25.5, top)),
    ]
    pts = []
    for s in segs:
        pts.extend((x * scale, y * scale) for x, y in bezier(*s))
    return pts


def stroke(layer: Image.Image, pts, width: float, rgba):
    """Round-capped stroke stamped with discs (PIL's thick polylines leave gaps at joints)."""
    d = ImageDraw.Draw(layer)
    r = width / 2
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / (r * 0.25)))
        for k in range(n + 1):
            x, y = x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n
            d.ellipse([x - r, y - r, x + r, y + r], fill=rgba)


def logomark(size: int) -> Image.Image:
    ss = 4  # supersample for anti-aliasing
    s = size * ss
    unit = s / 32
    grad = Image.new("RGBA", (s, s))
    gd = ImageDraw.Draw(grad)
    for i in range(s * 2):
        gd.line([(i, 0), (0, i)], fill=lerp(VIOLET, INDIGO, i / (s * 2)) + (255,), width=2)
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, s - 1, s - 1], radius=round(8 * unit), fill=255)
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    img.paste(grad, (0, 0), mask)
    # Overlays are drawn on their own layers and alpha-composited so translucency blends correctly.
    ring = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(ring).rounded_rectangle([unit * 0.5, unit * 0.5, s - unit * 0.5, s - unit * 0.5], radius=round(7.5 * unit), outline=(255, 255, 255, 46), width=max(1, round(unit)))
    img = Image.alpha_composite(img, ring)
    faint = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    stroke(faint, wave_points(unit, dy=6.5, amp=4.0), 2.0 * unit, (255, 255, 255, 107))
    img = Image.alpha_composite(img, faint)
    bold = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    stroke(bold, wave_points(unit), 2.6 * unit, (255, 255, 255, 255))
    img = Image.alpha_composite(img, bold)
    return img.resize((size, size), Image.LANCZOS)


def font(weight: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (f"/usr/share/fonts/opentype/inter/Inter-{weight}.otf", f"C:/Windows/Fonts/Inter-{weight}.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def og_image() -> Image.Image:
    W, H = 1200, 630
    img = Image.new("RGB", (W, H), (12, 12, 16))
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([-200, -260, 700, 520], fill=(76, 52, 170))
    gd.ellipse([700, 260, 1500, 900], fill=(40, 60, 150))
    glow = glow.filter(ImageFilter.GaussianBlur(160))
    img = Image.blend(img, glow, 0.55)
    d = ImageDraw.Draw(img, "RGBA")
    for x in range(0, W, 40):
        d.line([(x, 0), (x, H)], fill=(255, 255, 255, 10))
    for y in range(0, H, 40):
        d.line([(0, y), (W, y)], fill=(255, 255, 255, 10))

    img.paste(logomark(64), (72, 72), logomark(64))
    d.text((152, 84), "Driftwise", font=font("SemiBold", 38), fill=(244, 244, 247))
    d.text((72, 210), "Self-healing MLOps", font=font("Bold", 68), fill=(250, 250, 252))
    d.text((72, 300), "Train, ship, monitor and retrain models", font=font("Regular", 30), fill=(190, 190, 204))
    d.text((72, 342), "on autopilot.", font=font("Regular", 30), fill=(190, 190, 204))
    chips = ["Drift detection", "Gated promotion", "Live accuracy", "MLflow registry"]
    x = 72
    f = font("Medium", 20)
    for c in chips:
        tw = d.textlength(c, font=f)
        d.rounded_rectangle([x, 430, x + tw + 32, 470], radius=20, fill=(255, 255, 255, 16), outline=(255, 255, 255, 38))
        d.text((x + 16, 439), c, font=f, fill=(222, 222, 232))
        x += tw + 44

    # Mini chart: accuracy dips during drift, recovers after an automatic retrain.
    cx0, cy0, cw, ch = 760, 140, 360, 220
    d.rounded_rectangle([cx0 - 24, cy0 - 40, cx0 + cw + 24, cy0 + ch + 56], radius=18, fill=(22, 22, 30, 230), outline=(255, 255, 255, 30))
    d.text((cx0, cy0 - 26), "Live accuracy", font=font("Medium", 18), fill=(200, 200, 212))
    pts = []
    for i in range(61):
        t = i / 60
        dip = 0.32 * math.exp(-((t - 0.5) ** 2) / 0.006) if t < 0.56 else 0.32 * math.exp(-((0.56 - 0.5) ** 2) / 0.006) * math.exp(-(t - 0.56) * 40)
        y = 0.22 + dip * 1.6 + 0.012 * math.sin(i * 0.55)
        pts.append((cx0 + t * cw, cy0 + y * ch))
    d.rectangle([cx0 + 0.42 * cw, cy0, cx0 + 0.56 * cw, cy0 + ch], fill=(244, 114, 48, 26))
    d.line(pts, fill=(152, 135, 239), width=4, joint="curve")
    rx = cx0 + 0.56 * cw
    d.line([(rx, cy0), (rx, cy0 + ch)], fill=(255, 255, 255, 70), width=2)
    d.text((rx + 8, cy0 + 6), "auto-retrain", font=font("Medium", 15), fill=(214, 206, 255))
    d.text((cx0 + 0.42 * cw - 4, cy0 + ch + 12), "drift", font=font("Medium", 15), fill=(244, 160, 120))
    return img


def main() -> None:
    PUBLIC.mkdir(exist_ok=True)
    logomark(32).save(PUBLIC / "favicon-32.png")
    icon = logomark(180)
    apple = Image.new("RGBA", (180, 180), (12, 12, 16, 255))
    apple.paste(icon, (0, 0), icon)
    apple.convert("RGB").save(PUBLIC / "apple-touch-icon.png")
    logomark(192).save(PUBLIC / "icon-192.png")
    logomark(512).save(PUBLIC / "icon-512.png")
    og_image().save(PUBLIC / "og-image.png", optimize=True)
    print("wrote", ", ".join(p.name for p in sorted(PUBLIC.glob("*.png"))))


if __name__ == "__main__":
    main()
