"""Draws the LASDA logo (the page's brand mark: a blue rounded square with three bars) as app icons.
Writes icon.png, icon.icns (Mac) and icon.ico (Windows) next to this file. Run by the build scripts."""
from pathlib import Path

from PIL import Image, ImageDraw

BLUE, WHITE, LIGHT = (35, 70, 196, 255), (255, 255, 255, 255), (185, 203, 245, 255)


def logo(size, margin=0.1):
    """The 32-unit SVG mark scaled to `size`, with a margin like other macOS app icons."""
    s = size * 4                       # draw large, then shrink, for smooth edges
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    m = int(s * margin)
    u = (s - 2 * m) / 32               # one SVG unit
    d.rounded_rectangle([m, m, s - m, s - m], radius=9 * u, fill=BLUE)
    for x, y, color in ((7, 17, WHITE), (14, 12, WHITE), (21, 8, LIGHT)):
        d.rounded_rectangle([m + x * u, m + y * u, m + (x + 4) * u, m + 25 * u], radius=1 * u, fill=color)
    return img.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    here = Path(__file__).parent
    big = logo(1024)
    big.save(here / "icon.png")
    big.save(here / "icon.icns", sizes=[(s, s) for s in (16, 32, 64, 128, 256, 512, 1024)])
    logo(256, margin=0.02).save(here / "icon.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    print("icon.png, icon.icns, icon.ico written")
