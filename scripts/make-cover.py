#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Make the HERMETIC cover and thumbnail.

Two images, both built from the real screenshots in docs/:

    site/img/cover.png      1200x630   the social card, the Gumroad cover
    site/img/thumbnail.png  1200x1200  the square Gumroad thumbnail

Run it with the engine's own interpreter, which has Pillow:

    ./engine/.venv/bin/python scripts/make-cover.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
except ImportError:  # pragma: no cover
    print("this needs Pillow: pip install pillow", file=sys.stderr)
    raise SystemExit(1)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "site" / "img"

# The site's own palette, so the cover and the site are the same object.
BG = (11, 13, 18)
BG2 = (16, 20, 28)
PANEL = (20, 25, 36)
LINE = (35, 42, 56)
FG = (215, 221, 231)
DIM = (139, 149, 166)
GREEN = (126, 214, 145)
AMBER = (222, 190, 110)

MONO = [
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Supplemental/PTMono.ttc",
]
SANS = [
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]


def font(paths: list[str], size: int) -> ImageFont.FreeTypeFont:
    for p in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def tracked(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str,
            f: ImageFont.FreeTypeFont, fill: tuple[int, int, int],
            spacing: float) -> int:
    """Draw text with extra letter spacing. Returns the width."""
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=f, fill=fill)
        x += draw.textlength(ch, font=f) + spacing
    return x - xy[0] - spacing


def glow(size: tuple[int, int], cx: float, cy: float, radius: float,
         colour: tuple[int, int, int], strength: float) -> Image.Image:
    """A soft radial wash, the way the hero has one."""
    w, h = size
    layer = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(layer)
    steps = 44
    for i in range(steps, 0, -1):
        r = radius * i / steps
        a = int(255 * strength * (1 - i / steps) ** 1.7)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=a)
    layer = layer.filter(ImageFilter.GaussianBlur(radius / 6))
    wash = Image.new("RGB", (w, h), colour)
    return Image.composite(wash, Image.new("RGB", (w, h), BG), layer)


def rounded(image: Image.Image, radius: int, border: int) -> Image.Image:
    """A screenshot with rounded corners and a hairline border."""
    w, h = image.size
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)
    out = Image.new("RGB", (w, h), BG)
    out.paste(image, (0, 0), mask)
    d = ImageDraw.Draw(out)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, outline=border, width=1)
    return out


def build(width: int, height: int, shot: Image.Image, square: bool) -> Image.Image:
    canvas = Image.new("RGB", (width, height), BG)
    canvas = Image.blend(canvas, glow((width, height), width * 0.16, -height * 0.16,
                                       width * 0.62, GREEN, 0.16), 1.0)
    d = ImageDraw.Draw(canvas)

    mark = font(MONO, 54 if not square else 62)
    headline = font(SANS, 30 if not square else 36)
    small = font(MONO, 16 if not square else 19)
    tiny = font(MONO, 15 if not square else 18)

    pad = 64 if not square else 76
    top = 92 if not square else 108

    # ── the mark ──
    tracked(d, (pad, top), "HERMETIC", mark, FG, 7.5)

    # ── a green rule under it ──
    rule_y = top + (70 if not square else 82)
    d.rectangle([pad, rule_y, pad + 78, rule_y + 3], fill=GREEN)

    # ── the headline ──
    y = rule_y + 34
    lines = ["A terminal where every model",
             "you load is hereticed first."]
    if square:
        lines = ["A terminal where every", "model you load is", "hereticed first."]
    for line in lines:
        d.text((pad, y), line, font=headline, fill=(198, 206, 219))
        y += 42 if not square else 50

    # ── the facts ──
    y += 22 if not square else 30
    facts = [("48 refusals", "4 refusals", GREEN), ("", "AGPL-3.0", DIM), ("", "macOS", DIM)]
    x = pad
    for head, tail, colour in facts:
        if head:
            d.text((x, y), head, font=small, fill=FG)
            x += d.textlength(head, font=small) + 18
        d.text((x, y), tail, font=small, fill=colour)
        x += d.textlength(tail, font=small) + 18

    # ── the screenshot ──
    pad_r = pad
    if square:
        shot_h = height - 2 * (top + 150)
        shot_h = min(shot_h, 430)
    else:
        shot_h = height - 2 * 62
    ratio = shot.height / shot.width
    shot_w = int(shot_h / ratio)
    if shot_w > width * 0.46:
        shot_w = int(width * 0.46)
        shot_h = int(shot_w * ratio)
    shot = shot.resize((shot_w, shot_h), Image.LANCZOS)
    shot = rounded(shot, 12, LINE)
    x0 = width - pad_r - shot_w
    y0 = (height - shot_h) // 2 if not square else top + 120
    canvas.paste(shot, (x0, y0))
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([x0, y0, x0 + shot_w - 1, y0 + shot_h - 1],
                        radius=12, outline=LINE, width=1)

    # ── the price, bottom right ──
    price = font(MONO, 26 if not square else 30)
    label = "£5"
    w_lab = d.textlength(label, font=price)
    bx1 = width - pad_r
    bx0 = int(bx1 - w_lab - 34)
    by1 = height - (52 if not square else 64)
    by0 = by1 - 44
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=9, fill=GREEN)
    d.text((bx0 + 17, by0 + 8), label, font=price, fill=BG)

    cap = "source + binaries"
    cf = tiny
    cw = d.textlength(cap, font=cf)
    d.text((bx0 - cw - 14, by0 + 14), cap, font=cf, fill=DIM)

    return canvas


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    shot_path = ROOT / "docs" / "loaded.png"
    if not shot_path.exists():
        shot_path = ROOT / "docs" / "panel.png"
    shot = Image.open(shot_path).convert("RGB")

    cover = build(1200, 630, shot, square=False)
    cover.save(OUT / "cover.png", optimize=True)
    print("wrote", OUT / "cover.png", cover.size)

    thumb = build(1200, 1200, shot, square=True)
    thumb.save(OUT / "thumbnail.png", optimize=True)
    print("wrote", OUT / "thumbnail.png", thumb.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
