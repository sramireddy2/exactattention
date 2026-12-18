"""Draw the README's speed chart as two static SVGs (light and dark), with no dependencies.

    python scripts/readme_figures.py

Edit RUN and ROWS when a new benchmark run replaces the numbers; the README table holds the
same values. Colors are the reference data-viz palette's first two categorical slots, validated
for both modes (CVD and normal-vision separation); every bar carries a direct value label.
"""
import os

RUN = "1148"
# (goal, shape, FlashInfer ms, exact ms at the default config). FlashInfer's times come from the
# benchmark's GB/s column, which keeps more digits than its ms column.
ROWS = [
    ("decode", "B=1, 64K", 0.1869, 0.324),
    ("decode", "B=8, 16K", 0.3586, 0.634),
    ("decode", "B=32, 4K", 0.3589, 0.688),
    ("decode", "B=32, 16K", 1.4054, 2.449),
    ("verify", "B=1, 4K", 0.0124, 0.060),
    ("verify", "B=1, 16K", 0.0208, 0.226),
    ("verify", "B=8, 4K", 0.0344, 0.426),
    ("verify", "B=8, 16K", 0.3635, 1.425),
]
GOAL = {"decode": 2.0, "verify": 5.0}
TITLE = {"decode": "Decode  ·  1 token", "verify": "Verify  ·  8 draft tokens"}

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  decode="#257de0", verify="#f47230"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
                 decode="#338ced", verify="#e76624"),
}

W, LEFT, RIGHT = 820, 118, 170          # canvas width, label column, value column
XMAX = 14.0
ROW, BAR, HEAD, GAP = 30, 18, 34, 18    # row pitch, bar thickness, group header, gap between groups
TOP = 92
FONT = 'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"'


def x(v):
    return LEFT + (W - LEFT - RIGHT) * v / XMAX


def bar_path(x0, x1, y, h, r=4):
    """A bar anchored square at the baseline, rounded at the data end."""
    r = min(r, (x1 - x0) / 2, h / 2)
    return (f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} "
            f"V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z")


def svg(theme):
    c = THEMES[theme]
    out, y = [], TOP
    groups = ["decode", "verify"]
    bands = {}
    for g in groups:
        y += HEAD
        y0 = y
        for goal, shape, fi, ex in ROWS:
            if goal != g:
                continue
            r = ex / fi
            met = r <= GOAL[g]
            by = y + (ROW - BAR) / 2
            out.append(f'<text x="{LEFT - 12}" y="{by + BAR / 2 + 4.5:.1f}" text-anchor="end" font-size="13" '
                       f'fill="{c["ink"]}" {FONT}>{shape}</text>')
            out.append(f'<path d="{bar_path(x(0), x(r), by, BAR)}" fill="{c[g]}">'
                       f'<title>{g} {shape}: {ex:.3f} ms vs FlashInfer {fi:.3f} ms = {r:.1f}x</title></path>')
            vx = x(XMAX) + 70
            out.append(f'<text x="{vx:.1f}" y="{by + BAR / 2 + 4.5:.1f}" text-anchor="end" font-size="13" '
                       f'font-weight="600" fill="{c["ink"]}" {FONT}>{r:.1f}×</text>')
            out.append(f'<text x="{vx + 10:.1f}" y="{by + BAR / 2 + 4.5:.1f}" font-size="13" '
                       f'fill="{c["ink2"]}" {FONT}>{"✓ met" if met else "✗ missed"}</text>')
            y += ROW
        bands[g] = (y0, y)
        y += GAP
    bottom = y - GAP + 6
    H = bottom + 64

    grid = []
    for v in range(0, int(XMAX) + 1, 2):
        grid.append(f'<line x1="{x(v):.1f}" y1="{TOP + 22}" x2="{x(v):.1f}" y2="{bottom}" stroke="{c["grid"]}" '
                    f'stroke-width="1"/>')
        grid.append(f'<text x="{x(v):.1f}" y="{bottom + 18}" text-anchor="middle" font-size="12" '
                    f'fill="{c["ink2"]}" {FONT}>{v}×</text>')
    grid.append(f'<line x1="{x(0):.1f}" y1="{TOP + 22}" x2="{x(0):.1f}" y2="{bottom}" stroke="{c["axis"]}" '
                f'stroke-width="1"/>')
    grid.append(f'<text x="{x(XMAX / 2):.1f}" y="{bottom + 40}" text-anchor="middle" font-size="12" '
                f'fill="{c["ink2"]}" {FONT}>exact step time ÷ FlashInfer step time  (lower is better)</text>')

    heads = [f'<text x="{x(XMAX) + 70:.1f}" y="{TOP + 12}" text-anchor="end" font-size="11.5" '
             f'fill="{c["ink2"]}" {FONT}>ratio</text>']
    for g in groups:
        y0, y1 = bands[g]
        heads.append(f'<rect x="{LEFT - 110}" y="{y0 - 24}" width="12" height="12" rx="3" fill="{c[g]}"/>')
        heads.append(f'<text x="{LEFT - 92}" y="{y0 - 13.5}" font-size="13.5" font-weight="600" '
                     f'fill="{c["ink"]}" {FONT}>{TITLE[g]}</text>')
        gx = x(GOAL[g])
        heads.insert(0, f'<rect x="{x(0):.1f}" y="{y0 - 4}" width="{gx - x(0):.1f}" height="{y1 - y0 + 6}" '
                        f'fill="{c[g]}" fill-opacity="0.09"/>')
        heads.append(f'<line x1="{gx:.1f}" y1="{y0 - 4}" x2="{gx:.1f}" y2="{y1 + 2}" stroke="{c["ink"]}" '
                     f'stroke-width="1.5" stroke-dasharray="5 4"/>')
        heads.append(f'<text x="{gx + 5:.1f}" y="{y0 - 6}" font-size="11.5" fill="{c["ink2"]}" {FONT}>'
                     f'goal {GOAL[g]:g}×</text>')

    title = [
        f'<text x="24" y="36" font-size="19" font-weight="700" fill="{c["ink"]}" {FONT}>'
        f'Exact attention vs FlashInfer on an RTX PRO 6000 Blackwell</text>',
        f'<text x="24" y="60" font-size="13" fill="{c["ink2"]}" {FONT}>bf16 · d = 128 · 16 query / 8 KV heads · '
        f'every row certified bit-exact · run {RUN}, CUDA graphs, FlashInfer 0.7.4</text>',
    ]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            f'role="img" aria-label="Step time ratio of exact attention to FlashInfer, by shape">'
            f'<rect width="{W}" height="{H}" rx="12" fill="{c["surface"]}"/>'
            + "".join(title + grid + heads + out) + "</svg>\n")


def main():
    d = os.path.join(os.path.dirname(__file__), "..", "docs", "img")
    os.makedirs(d, exist_ok=True)
    for theme in THEMES:
        with open(os.path.join(d, f"speed-{theme}.svg"), "w", encoding="utf-8", newline="\n") as f:
            f.write(svg(theme))


if __name__ == "__main__":
    main()
