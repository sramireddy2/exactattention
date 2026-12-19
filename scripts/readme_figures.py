"""Draw the README's charts and diagrams as static SVGs (light and dark), no dependencies.

    python scripts/readme_figures.py

Edit RUN and ROWS when a new benchmark run replaces the numbers; the README table holds the
same values. Colors are the reference data-viz palette's first two categorical slots, validated
for both modes (CVD and normal-vision separation); every bar carries a direct value label.
"""
import os

RUN = "1146"
# (goal, shape, FlashInfer ms, exact ms at the default config). FlashInfer's times come from the
# benchmark's GB/s column, which keeps more digits than its ms column.
ROWS = [
    ("decode", "B=1, 64K", 0.18706, 0.337),
    ("decode", "B=8, 16K", 0.35887, 0.649),
    ("decode", "B=32, 4K", 0.35959, 0.706),
    ("decode", "B=32, 16K", 1.40727, 2.448),
    ("verify", "B=1, 4K", 0.01251, 0.060),
    ("verify", "B=1, 16K", 0.02118, 0.202),
    ("verify", "B=8, 4K", 0.03473, 0.400),
    ("verify", "B=8, 16K", 0.36250, 1.356),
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
XMAX = 12.0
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
                       f'<title>{g} {shape}: {ex:.3f} ms vs FlashInfer {fi:.3f} ms = {r:.2f}x</title></path>')
            vx = x(XMAX) + 70
            out.append(f'<text x="{vx:.1f}" y="{by + BAR / 2 + 4.5:.1f}" text-anchor="end" font-size="13" '
                       f'font-weight="600" fill="{c["ink"]}" {FONT}>{r:.2f}×</text>')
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

# Diagrams. Box colors by role: blue input, green tensor cores, purple exact integer, orange rare.
ROLE = {"input": "#257de0", "tc": "#76b900", "int": "#6a4ce2", "rare": "#f47230", "check": "#f2a600",
        "good": "#0aac23", "bad": "#ec4647", "std": "#9c9c9c"}


def box(c, bx, by, w, h, role, lines, dashed=False):
    """A tinted, outlined box with centered lines; the first line is bold."""
    col = ROLE[role]
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    out = [f'<rect x="{bx}" y="{by}" width="{w}" height="{h}" rx="9" fill="{col}" fill-opacity="0.16" '
           f'stroke="{col}" stroke-width="2"{dash}/>']
    ty = by + h / 2 - (len(lines) - 1) * 9 + 4.5
    for i, t in enumerate(lines):
        out.append(f'<text x="{bx + w / 2}" y="{ty + 18 * i:.1f}" text-anchor="middle" font-size="13" '
                   f'font-weight="{700 if i == 0 else 400}" fill="{c["ink"]}" {FONT}>{t}</text>')
    return "".join(out)


def panel(c, bx, by, w, h, title):
    return (f'<rect x="{bx}" y="{by}" width="{w}" height="{h}" rx="12" fill="none" stroke="{c["axis"]}" '
            f'stroke-width="1.5"/><text x="{bx + 16}" y="{by + 25}" font-size="14" font-weight="700" '
            f'fill="{c["ink"]}" {FONT}>{title}</text>')


def arrow(c, d, dashed=False, label=None, at=None, anchor="middle"):
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    s = f'<path d="{d}" fill="none" stroke="{c["ink2"]}" stroke-width="1.8"{dash} marker-end="url(#a)"/>'
    if label:
        s += (f'<text x="{at[0]}" y="{at[1]}" text-anchor="{anchor}" font-size="12" fill="{c["ink2"]}" '
              f'{FONT}>{label}</text>')
    return s


def frame(c, h, label, parts):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" '
            f'role="img" aria-label="{label}"><defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c["ink2"]}"/>'
            f'</marker></defs><rect width="{W}" height="{h}" rx="12" fill="{c["surface"]}"/>'
            + "".join(parts) + "</svg>\n")


def problem(theme):
    c = THEMES[theme]
    return frame(c, 340, "Standard attention gives different bits per reduction order; ExactAttention gives one", [
        box(c, 20, 135, 170, 70, "input", ["Same query", "same keys and values"]),
        panel(c, 250, 16, 550, 180, "Standard attention"),
        box(c, 280, 54, 200, 54, "std", ["1 KV split", "sequential merge"]),
        box(c, 280, 126, 200, 54, "std", ["8 KV splits", "tree merge"]),
        box(c, 560, 54, 215, 54, "bad", ["output bits A"]),
        box(c, 560, 126, 215, 54, "bad", ["output bits B ≠ A"]),
        panel(c, 250, 212, 550, 112, "ExactAttention"),
        box(c, 280, 250, 200, 58, "int", ["Any split or batch", "any draft tree or GPU"]),
        box(c, 560, 250, 215, 58, "good", ["One answer", "the exact result, rounded once"]),
        arrow(c, "M190,155 C235,155 235,81 278,81"), arrow(c, "M190,170 C230,170 240,153 278,153"),
        arrow(c, "M190,185 C235,185 235,279 278,279"),
        arrow(c, "M480,81 H558"), arrow(c, "M480,153 H558"), arrow(c, "M480,279 H558"),
    ])


def kernel(theme):
    c = THEMES[theme]
    return frame(c, 500, "The kernel: tensor-core scores, integer weights, tensor-core P·V, then certify and combine", [
        panel(c, 16, 16, 788, 222, "① Tier 1: one fused Triton kernel per KV split"),
        box(c, 36, 54, 150, 74, "input", ["Query + KV cache", "int8 digit planes"]),
        box(c, 232, 54, 150, 74, "tc", ["Scores", "int8 tensor cores", "exact int32 sums"]),
        box(c, 432, 54, 150, 74, "int", ["Weights 2^t", "integer exp2", "proven bound"]),
        box(c, 634, 54, 150, 74, "tc", ["P·V", "int8 tensor cores", "anchored per split"]),
        arrow(c, "M186,91 H230"), arrow(c, "M382,91 H430"), arrow(c, "M582,91 H632"),
        box(c, 322, 170, 170, 52, "rare", ["Windowed recompute", "of that key column"], True),
        box(c, 524, 170, 170, 52, "rare", ["float64 exp2", "where too close to call"], True),
        arrow(c, "M345,128 V168", True, "rare", (337, 153), "end"), arrow(c, "M470,170 V130", True),
        arrow(c, "M547,128 V168", True, "≈ 2⁻¹⁴", (539, 153), "end"), arrow(c, "M672,170 V130", True),
        arrow(c, "M410,238 V266"),
        panel(c, 16, 268, 788, 216, "② Certify and combine"),
        box(c, 36, 306, 190, 64, "check", ["Certified?", "bounds decide the rounding"]),
        box(c, 346, 306, 170, 64, "int", ["Combine splits", "one final rounding"]),
        box(c, 614, 306, 170, 64, "good", ["bf16 output", "= the exact spec"]),
        arrow(c, "M226,338 H344", False, "yes: almost all", (285, 330)), arrow(c, "M516,338 H612"),
        box(c, 346, 414, 170, 54, "rare", ["Tier 2", "int64 recompute on GPU"], True),
        arrow(c, "M131,370 V441 H344", True, "no: a few pairs", (237, 433)), arrow(c, "M431,414 V372", True),
    ])


def text(c, tx, ty, s, size=13, bold=False, soft=False, anchor="start", mono=False):
    font = 'font-family="ui-monospace, SFMono-Regular, Consolas, Menlo, monospace"' if mono else FONT
    return (f'<text x="{tx}" y="{ty}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" fill="{c["ink2" if soft else "ink"]}" {font}>{s}</text>')


def order(theme):
    """Why bits change: the same three numbers, added in two orders. Any Python prompt prints these."""
    c = THEMES[theme]
    parts = [text(c, 24, 36, "Same three numbers, two orders, two answers", 19, True),
             text(c, 24, 58, "Computers round after every addition. Paste either line into Python to see it.", soft=True)]
    for y, a, b, mid, res, role in (
            (78, "(0.1 + 0.2)", " + 0.3", "0.1 + 0.2 first", "0.6000000000000001", "bad"),
            (146, "0.1 + ", "(0.2 + 0.3)", "0.2 + 0.3 first", "0.6", "std")):
        parts += [box(c, 24, y, 220, 52, "input", []), text(c, 134, y + 31, a + b, 15, True, anchor="middle", mono=True),
                  arrow(c, f"M244,{y + 26} H300"), box(c, 302, y, 190, 52, "std", [mid, "round, then add the rest"]),
                  arrow(c, f"M492,{y + 26} H548"), box(c, 550, y, 246, 52, role, []),
                  text(c, 673, y + 31, res, 15, True, anchor="middle", mono=True)]
    parts.append(text(c, 410, 226, "An attention kernel does this with thousands of numbers, in an order the GPU and the batch decide.",
                      soft=True, anchor="middle"))
    return frame(c, 246, "0.1 + 0.2 + 0.3 gives 0.6000000000000001 or 0.6 depending on the order of addition", parts)


def certify(theme):
    """The certificate: an error range inside one rounding cell decides the answer; one across a line does not."""
    c = THEMES[theme]
    parts = [text(c, 24, 36, "Fast math, plus a check that it cannot have changed the answer", 19, True),
             text(c, 24, 58, "Dashed lines are where rounding flips from one output value to the next.", soft=True)]
    for y, name, sub, lo, hi, role, verdict, then in (
            (84, "Almost always", "the range fits", 352, 416, "good", "Only one answer possible", "keep it"),
            (184, "Rarely", "the range crosses a line", 432, 496, "rare", "Two answers possible", "recompute exactly")):
        x0, x1, ly = 210, 560, y + 52
        parts += [text(c, 24, y + 44, name, 14, True), text(c, 24, y + 63, sub, soft=True),
                  f'<line x1="{x0}" y1="{ly}" x2="{x1}" y2="{ly}" stroke="{c["ink2"]}" stroke-width="1.8"/>']
        for tx in (306, 464):
            parts.append(f'<line x1="{tx}" y1="{ly - 30}" x2="{tx}" y2="{ly + 22}" stroke="{c["ink2"]}" '
                         f'stroke-width="1.5" stroke-dasharray="4 4"/>')
        for tx in (227, 385, 543):
            parts.append(f'<circle cx="{tx}" cy="{ly}" r="5" fill="{c["ink"]}"/>')
        parts.append(f'<rect x="{lo}" y="{ly - 13}" width="{hi - lo}" height="26" rx="6" fill="{ROLE[role]}" '
                     f'fill-opacity="0.35" stroke="{ROLE[role]}" stroke-width="2"/>')
        parts.append(text(c, (lo + hi) / 2, ly - 36, "error range", 12, soft=True, anchor="middle"))
        parts += [arrow(c, f"M572,{ly} H598"), box(c, 600, ly - 29, 196, 58, role, [verdict, then], role == "rare")]
    parts.append(text(c, 385, 276, "dots: the values the output format can hold", 12, soft=True, anchor="middle"))
    return frame(c, 292, "If the error range lies between two rounding lines the answer is certain; if it crosses one it is recomputed", parts)


# (group title, [(label, changed, total, shown value, is ExactAttention)]). Sources:
# results/cross_device_qwen3-0.6b.md and results/spec_decode_qwen3-0.6b.md.
CHANGED = [
    ("Same inputs on a CPU and on an Intel GPU  ·  6,144 attention rows", [
        ("Standard, bf16", 6062, 6144, "98.7%", False), ("Standard, fp32", 594, 6144, "9.7%", False),
        ("ExactAttention", 0, 6144, "0", True)]),
    ("Draft tokens checked together or decoded one by one  ·  48 tokens", [
        ("Standard", 47, 48, "47 of 48", False), ("Standard attention,", 47, 48, "47 of 48", False),
        ("ExactAttention,", 0, 48, "0 of 48", True)]),
]
NOTE = {(1, 1): "row-invariant linears", (1, 2): "row-invariant linears"}   # second label line


def results(theme):
    c = THEMES[theme]
    left, width = 176, 520
    parts = [text(c, 24, 36, "How many results change when they should not?", 19, True),
             text(c, 24, 58, "Share of rows with at least one different bit, Qwen3-0.6B. Shorter is better.", soft=True)]
    y = 88
    for g, (title, rows) in enumerate(CHANGED):
        parts.append(text(c, 24, y + 4, title, 13.5, True))
        y += 18
        y0 = y
        for r, (label, n, total, shown, ours) in enumerate(rows):
            cy = y + 18
            note = NOTE.get((g, r))
            parts.append(text(c, left - 12, cy + (-2 if note else 4.5), label, 13, ours, anchor="end"))
            if note:
                parts.append(text(c, left - 12, cy + 13, note, 11.5, soft=True, anchor="end"))
            end = left + width * n / total
            if n:
                parts.append(f'<path d="{bar_path(left, end, cy - 9, 18)}" fill="{ROLE["std"]}"/>')
            else:
                parts.append(f'<circle cx="{left}" cy="{cy}" r="5.5" fill="{c["decode"]}"/>')
            parts.append(text(c, end + 12, cy + 4.5, shown, 13, True))
            y += 36
        parts.append(f'<line x1="{left}" y1="{y0}" x2="{left}" y2="{y}" stroke="{c["axis"]}" stroke-width="1"/>')
        y += 26
    return frame(c, y - 6, "Share of rows that change: standard attention 98.7%, 9.7% and 47 of 48; ExactAttention 0", parts)


def main():
    d = os.path.join(os.path.dirname(__file__), "..", "docs", "img")
    os.makedirs(d, exist_ok=True)
    for name, draw in (("speed", svg), ("problem", problem), ("kernel", kernel), ("order", order),
                       ("certify", certify), ("results", results)):
        for theme in THEMES:
            with open(os.path.join(d, f"{name}-{theme}.svg"), "w", encoding="utf-8", newline="\n") as f:
                f.write(draw(theme))


if __name__ == "__main__":
    main()
