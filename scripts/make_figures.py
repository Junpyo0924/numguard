"""README figure from the result files: how many errors the aligner catches, planted versus real.

python scripts/make_figures.py   → docs/figures/aligner_recall.svg
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

from numguard.models.primary import exact_ci

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "artifacts/results"
SURFACE, INK, MUTED, GRID, MARK = "#ffffff", "#191919", "#666666", "#e7e7e7", "#257de0"


def main() -> None:
    plt.rcParams |= {"font.family": "sans-serif", "svg.hashsalt": "numguard", "font.size": 11}
    m = json.loads((RES / "mutation_test.json").read_text())["overall"]
    held = json.loads((RES / "ref_eval_batch2_heldout.json").read_text())
    dev = json.loads((RES / "ref_eval_batch2_main.json").read_text())
    planted = exact_ci(round(m["aligner_span_recall"] * m["n"]), m["n"])
    rows = [
        (f"Planted digit, unit, sign and date errors\n({m['n']:,} errors, development filings)", planted),
        ("Real errors, development filings\n(four models)", dev["primary"]["aligner"]["recall"]),
        ("Real errors, held-out filings\n(two models, four prompts)", held["primary"]["aligner"]["recall"]),
        (
            "Same, after reviewing every span\nthe three models disagreed on",
            held["with_extended_review"]["primary"]["aligner"]["recall"],
        ),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 3.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for y, (_, r) in enumerate(rows):
        ax.plot([r["lo"] * 100, r["hi"] * 100], [y, y], color=MARK, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(r["estimate"] * 100, y, "o", ms=10, color=MARK, mec=SURFACE, mew=2, zorder=3)
        ax.text(r["estimate"] * 100, y - 0.22, f"{r['estimate']:.0%}", ha="center", va="bottom", color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
    ax.set_ylim(len(rows) - 0.5, -0.65)
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)], color=MUTED)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Share of errors the aligner flags, with 95% interval", color=MUTED)
    fig.tight_layout()
    out = ROOT / "docs/figures/aligner_recall.svg"
    fig.savefig(out, facecolor=SURFACE, metadata={"Date": None})
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
