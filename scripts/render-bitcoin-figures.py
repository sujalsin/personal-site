"""Regenerate the Bitcoin article's two SVGs from the published figure data.

Run python scripts/render-bitcoin-figures.py from the website repository.
Only the Python standard library is needed.
"""
from html import escape
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "editorial/data/bitcoin-backtest-summary.json").read_text())
OUT = ROOT / "src/assets"
PAPER, INK, MUTED, BLUE, TEAL, LINE = (
    "#fafaf8", "#222724", "#626864", "#324d83", "#477567", "#dedfd9"
)


def chart(name, height, title, desc, items):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 {height}" width="690" height="{round(690 * height / 540)}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="desc">{escape(desc)}</desc>',
        f'<rect width="540" height="{height}" fill="{PAPER}"/>',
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


def cell(x, y, sign):
    color = {"+": BLUE, "-": TEAL, "0": "#e9ebe6"}[sign]
    mark = {"+": "+", "-": "−", "0": "·"}[sign]
    return (f'<rect x="{x}" y="{y}" width="18" height="22" rx="2" fill="{color}"/>'
            + label(x+9, y+16, mark, 16, MUTED if sign == "0" else PAPER, "middle", True))


def monthly():
    rows = DATA["monthly_comparison"]
    assert [r["monthly_signs"].count("+") for r in rows] == [1, 18, 0]
    assert all(len(r["monthly_signs"]) == 24 for r in rows)
    title = "Which months counted?"
    marks = [label(16, 25, title, 19, bold=True),
             label(16, 51, "November 2023 to October 2025", 14, MUTED)]
    for i, (sign, word) in enumerate([("+", "Gain"), ("-", "Loss"), ("0", "Flat")]):
        x = 291 + i*82
        marks.extend([cell(x, 34, sign), label(x+24, 50, word, 14)])
    marks.append(rule(16, 68, 524, 68))
    for i, row in enumerate(rows):
        y = 94 + i*67
        score = f'{row["weak_month_score_usdt"]:,.2f}'.replace("-", "−")
        marks.append(label(16, y, row["label"], 15, bold=True))
        marks.append(label(524, y, f"Score   {score} USDT", 15, BLUE, "end"))
        for j, sign in enumerate(row["monthly_signs"]):
            marks.append(cell(16 + j*21 + 3*(j >= 2) + 4*(j >= 14), y+10, sign))
    marks.extend([rule(16, 276, 524, 276),
                  label(16, 300, "Each score averages the six worst months after costs.", 14, MUTED)])
    chart("months", 313, title,
          "The one-day rule gained only in August 2024. Its score was zero, tied with cash. "
          "The other rule gained in 18 of 24 months and scored minus 2,665.19 USDT.", marks)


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
