"""Regenerate the Bitcoin article's two SVGs from the published figure data.

Run python scripts/render-bitcoin-figures.py from the website repository.
Only the Python standard library is needed.
"""
from datetime import date
from html import escape
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "editorial/data/bitcoin-backtest-summary.json").read_text())
OUT = ROOT / "src/assets"
PAPER, INK, MUTED, BLUE, LINE = (
    "#fafaf8", "#222724", "#626864", "#324d83", "#dedfd9"
)


def chart(name, height, title, desc, items, width=540):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="690" height="{round(690 * height / width)}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(desc)}</desc>',
        f'<rect width="{width}" height="{height}" fill="{PAPER}"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif">',
        *items, '</g>', '</svg>', ''
    ]
    (OUT / f"bitcoin-{name}.svg").write_text("\n".join(svg), encoding="utf-8")


def label(x, y, text, size=15, color=INK, anchor="start", bold=False, angle=0):
    rotate = f' transform="rotate({angle} {x} {y})"' if angle else ""
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="{color}" font-weight="{700 if bold else 400}"{rotate}>{escape(text)}</text>')


def rule(x, y, x2, y2, color=LINE, dashed=False):
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    return f'<path d="M{x} {y}L{x2} {y2}" fill="none" stroke="{color}"{dash}/>'


def counted_months(signs):
    """Recover the six selected months when their signs uniquely determine the set."""
    losses = [i for i, s in enumerate(signs) if s == "-"]
    flat = [i for i, s in enumerate(signs) if s == "0"]
    if len(losses) > 6 or len(losses) + len(flat) < 6:
        raise ValueError("Monthly amounts are needed to rank gains or losses within this row.")
    # The selector takes the earliest month first when two amounts are equal.
    return sorted(losses + flat[:6 - len(losses)])


def cell(x, y, sign, counted):
    fill = BLUE if counted else "#e9ece9"
    mark = {"+": "+", "-": "−", "0": "·"}[sign]
    color = PAPER if counted else (INK if sign != "0" else MUTED)
    return (f'<rect x="{x-8}" y="{y}" width="16" height="21" rx="2" fill="{fill}"/>'
            + label(x, y+16, mark, 16, color, "middle", True))


def amount(value):
    return (f"{value:+,.2f}" if value else "0.00").replace("-", "−")


def monthly():
    rows = DATA["monthly_comparison"]
    assert [r["monthly_signs"].count("+") for r in rows] == [1, 18, 0]
    assert all(len(r["monthly_signs"]) == 24 for r in rows)
    assert [counted_months(r["monthly_signs"]) for r in rows] == [
        list(range(6)), [2, 10, 15, 20, 22, 23], list(range(6))
    ]
    start = date.fromisoformat(DATA["start"])
    assert start.isoformat() == "2023-11-01" and DATA["end_inclusive"] == "2025-10-31"
    title = "Why cash tied for first"
    marks = [label(12, 24, title, 19, bold=True),
             label(465, 24, "USDT after costs", 14, MUTED, "end"),
             label(12, 50, "The score averages profit in the six worst months.", 15, MUTED),
             rule(12, 66, 465, 66),
             label(12, 89, "Rule", 14, MUTED),
             label(309, 89, "Net profit", 14, MUTED, "end"),
             label(465, 89, "Weak-month score", 14, BLUE, "end")]
    names = ["1 profitable month", "18 profitable months", "Cash"]
    for i, row in enumerate(rows):
        y = 116 + i*66
        selected = counted_months(row["monthly_signs"])
        marks += [label(12, y, names[i], 15, bold=True),
                  label(309, y, amount(row["net_usdt"]), 16, INK, "end"),
                  label(465, y, amount(row["weak_month_score_usdt"]), 16, BLUE, "end", True)]
        for j, sign in enumerate(row["monthly_signs"]):
            marks.append(cell(20 + j*19, y+10, sign, j in selected))
    for j in (0, 6, 12, 18, 23):
        x = 20 + j*19
        year, month = divmod(start.month - 1 + j, 12)
        tick = date(start.year+year, month+1, 1).strftime("%b ’%y")
        anchor = {0: "start", 23: "end"}.get(j, "middle")
        marks += [rule(x, 282, x, 288, MUTED),
                  label({0: 12, 23: 465}.get(j, x), 304, tick, 14, MUTED, anchor)]
    marks += [rule(12, 321, 465, 321),
              f'<rect x="12" y="337" width="16" height="16" rx="2" fill="{BLUE}"/>',
              label(35, 350, "Counted in score", 14, BLUE, bold=True)]
    for x, mark, word in [(217, "+", "Gain"), (311, "−", "Loss"), (405, "·", "Flat")]:
        marks += [label(x, 351, mark, 17, INK, "middle", True), label(x+13, 350, word, 14)]
    chart("months", 368, title,
          "Monthly outcomes from November 2023 through October 2025. The one-day rule made "
          "130.96 USDT in August 2024. Its six worst months were flat, just like cash. "
          "The rule with 18 profitable months made 24,358.59 USDT overall. Its six losses "
          "averaged 2,665.19 USDT. Blue marks the six months used in each score.", marks, 477)


def training():
    data = DATA["training"]
    pairs = data["different_choice_pairs"]
    assert len(pairs) == data["different_choices"] == 30
    assert data["single_choice"] + data["same_choice_among_multiple"] + len(pairs) == data["prompts"]
    assert all(0 <= y < x <= 235000 for x, y in pairs)
    assert [round(median(v)) for v in zip(*pairs)] == [161906, 57970]
    title = "When the two scores chose different edits"
    marks = [label(16, 26, title, 19, bold=True),
             label(16, 52, "Average bitcoin holdings in thousands of USDT", 15, MUTED)]
    left, bottom, side = 97, 453, 376
    scale = side / 235000
    for tick in (0, 50, 100, 150, 200):
        x, y = left + round(1000*tick*scale), bottom - round(1000*tick*scale)
        marks += [rule(x, bottom-side, x, bottom), rule(left, y, left+side, y),
                  label(x, bottom+22, str(tick), 14, MUTED, "middle"),
                  label(left-12, y+5, str(tick), 14, MUTED, "end")]
    marks += [rule(left, bottom, left+side, bottom-side, MUTED, True),
              label(218, 315, "Equal holdings", 15, MUTED, "middle", angle=-45),
              label(left+side//2, 505, "Edit chosen by total profit", 16, INK, "middle", True),
              label(29, bottom-side//2, "Edit chosen by weak months", 16, INK, "middle", True, -90)]
    for x, y in pairs:
        marks.append(f'<circle cx="{left+x*scale:.3f}" cy="{bottom-y*scale:.3f}" r="4.6" '
                     f'fill="{BLUE}" fill-opacity=".78" stroke="{PAPER}" stroke-width=".8"/>')
    chart("training-edits", 520, title,
          "Each dot compares two edits to the same formula. All 30 lie below the equal-holdings line. "
          "The weak-month choice held less bitcoin in each comparison.", marks)


if __name__ == "__main__":
    monthly()
    training()
