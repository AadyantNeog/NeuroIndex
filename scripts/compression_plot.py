"""Draw docs/compression.svg, memory against recall, from the saved results."""

from __future__ import annotations

import json
import math

from neuroindex.evaluation.record import ROOT

WIDTH, HEIGHT, TOP, BOTTOM, PLOT = 920, 480, 130, 410, 350
INK, SOFT, GRID, ALONE, RESCORED = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230"
PANELS = (("recall@10", "Of the true top 10 papers, how many are found", 70),
          ("recall@100", "Of the true top 100 papers, how many are found", 530))


def points() -> list[tuple[str, bool, dict, tuple[int, int, str]]]:
    """(label, rescored, result, label offset and anchor)"""
    scale = json.loads((ROOT / "results" / "compression_scale.json").read_text())["results"]
    sweep = json.loads((ROOT / "results" / "compression_sweep.json").read_text())["results"]
    small = scale["binary"]["memory_mb"]
    return [("Full size", False, scale["float32"], (8, -12, "end")),
            ("int8", False, scale["int8"], (0, -12, "middle")),
            ("Binary", False, scale["binary"], (13, 5, "start")),
            ("Binary, exact query", True, scale["binary + bits"], (13, 5, "start")),
            ("400 rechecked", True, scale["binary + int8"], (13, 14, "start")),
            ("4,000 rechecked", True, {**sweep["40"], "memory_mb": small}, (13, 3, "start"))]


def main() -> None:
    def text(x, y, content, size=13, fill=INK, anchor="start", weight=400) -> str:
        return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
                f'text-anchor="{anchor}" font-weight="{weight}">{content}</text>')

    def y_of(value: float) -> float:
        return BOTTOM - value * (BOTTOM - TOP)

    out = [(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
           'aria-label="Memory against recall for compressed embeddings at 500,000 papers. The same '
           'numbers are in the README table." font-family="Segoe UI, Helvetica, Arial, sans-serif">'),
           f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
           text(20, 32, "Binary vectors need 32 times less memory, and rechecking a shortlist "
                        "recovers the quality", 18, weight=600)]
    for x, colour, label in ((26, ALONE, "Compressed vectors alone"),
                             (232, RESCORED, "Shortlist rechecked with better vectors")):
        out += [f'<circle cx="{x}" cy="56" r="5" fill="{colour}"/>', text(x + 12, 61, label, 13, SOFT)]
    low, high = math.log10(16), math.log10(1100)
    for key, title, left in PANELS:
        def x_of(memory: float, left=left) -> float:
            return left + (math.log10(memory) - low) / (high - low) * PLOT

        out.append(text(left - 44, 92, title, 14, weight=600))
        for share in (0, 0.25, 0.5, 0.75, 1):
            y = y_of(share)
            out += [f'<line x1="{left}" x2="{left + PLOT}" y1="{y}" y2="{y}" stroke="{GRID}"/>',
                    text(left - 8, y + 4, f"{share:.0%}", 12, SOFT, "end")]
        for memory in (24, 192, 768):
            out.append(text(x_of(memory), BOTTOM + 20, f"{memory} MB", 12, SOFT, "middle"))
        out.append(text(left + PLOT / 2, BOTTOM + 42, "Memory for 500,000 papers (log scale)", 12, SOFT,
                        "middle"))
        for label, rescored, result, (dx, dy, anchor) in points():
            x, y = x_of(result["memory_mb"]), y_of(result[key])
            out += [(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" '
                    f'fill="{RESCORED if rescored else ALONE}" stroke="#ffffff" stroke-width="2"/>'),
                    text(x + dx, y + dy, f"{label} {result[key]:.0%}", 12, INK, anchor)]
    out.append("</svg>")
    path = ROOT / "docs" / "compression.svg"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
