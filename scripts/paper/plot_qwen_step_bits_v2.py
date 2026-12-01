"""Plot the manuscript's Fig. 2 in the Matter Lab green style from real run data.

Replaces paper/figures/qwen_step_bits_v2.pdf (the traced redraw) with a plot
generated from the cached-scalar run reports, validated the same way as
plot_qwen_step_bits.py. The page size matches the manuscript inclusion exactly.

uv run --locked python -m scripts.paper.plot_qwen_step_bits_v2
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "paper" / "figures"
sys.path.insert(0, str(FIGURES))

from palette import palette  # noqa: E402

from scripts.paper.plot_qwen_step_bits import load_series  # noqa: E402

GREEN = palette("green")
SCALE = 1e12

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "font.size": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.color": GREEN["Ink"],
        "axes.edgecolor": GREEN["Ink"],
        "axes.labelcolor": GREEN["Ink"],
        "xtick.color": GREEN["Ink"],
        "ytick.color": GREEN["Ink"],
    }
)

# Page size of the traced qwen_step_bits_v2.pdf, so the inclusion is unchanged.
PAGE_W = 510.236 / 72.0
PAGE_H = 166.535 / 72.0

PANELS = {
    "7b": dict(
        rect=(0.075, 0.24, 0.36, 0.55),
        title="Qwen2.5-7B",
        letter="a",
        xticks=(8, 16, 24),
        xlim=(1, 24),
        yticks=(10, 20, 30),
        ylim=(0, 40),
    ),
    "27b": dict(
        rect=(0.565, 0.24, 0.36, 0.55),
        title="Qwen3.8-27B",
        letter="b",
        xticks=(1, 22, 44, 66),
        xlim=(1, 66),
        yticks=(50, 100, 150),
        ylim=(0, 190),
    ),
}


def main():
    fig = plt.figure(figsize=(PAGE_W, PAGE_H))
    for i, size in enumerate(("7b", "27b")):
        cfg = PANELS[size]
        ax = fig.add_axes(cfg["rect"])
        steps, total, differing = load_series(size)
        ax.plot(
            steps,
            [value / SCALE for value in total],
            color=GREEN["Terracotta"],
            linewidth=2.0,
            solid_capstyle="round",
        )
        ax.plot(
            steps,
            [value / SCALE for value in differing],
            color=GREEN["Plum"],
            linewidth=1.6,
            linestyle=(0, (4, 2.2)),
            solid_capstyle="round",
        )
        last_x = steps[-1]
        last_total = total[-1] / SCALE
        last_differing = differing[-1] / SCALE
        headroom = cfg["ylim"][1] - last_total
        ax.text(
            last_x + 0.8,
            last_total + 0.35 * headroom,
            "Total per\nbranch",
            fontsize=7.5,
            ha="left",
            va="center",
            clip_on=False,
        )
        ax.text(
            last_x + 0.8,
            last_differing,
            "Differing\nrecords",
            fontsize=7.5,
            ha="left",
            va="center",
            clip_on=False,
        )
        ax.set_xlim(*cfg["xlim"])
        ax.set_ylim(*cfg["ylim"])
        ax.set_xticks(cfg["xticks"])
        ax.set_yticks(cfg["yticks"])
        ax.tick_params(labelsize=7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_linewidth(0.9)
        ax.set_xlabel("Generation step", fontsize=7.5)
        if i == 0:
            ax.set_ylabel(r"Qubits ($10^{12}$)", fontsize=7.5)
        ax.set_title(
            cfg["title"],
            loc="left",
            fontsize=8.5,
            fontweight="bold",
            pad=7,
        )
        ax.text(
            -0.155,
            1.045,
            cfg["letter"],
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
    target = FIGURES / "qwen_step_bits_v2.pdf"
    fig.savefig(target)
    print(target)
    preview = Path("/tmp/qwen_step_bits_v2_preview.png")
    fig.savefig(preview, dpi=220)
    print(preview)


if __name__ == "__main__":
    main()
