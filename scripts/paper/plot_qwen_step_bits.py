"""Plot accumulated cached Qwen inference registers for the spin-readout pair.

uv run --locked python -m scripts.paper.plot_qwen_step_bits
"""

import json
from itertools import accumulate
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]


def load_series(size):
    inputs = json.loads((ROOT / "results/paper_inputs.json").read_text())
    path = ROOT / inputs["qwen"][size]
    report = json.loads(path.read_text())
    assert report["cache_mode"] and report["counted"]
    assert report["prompt_style"] == "experimentalist"
    assert "spin up" in report["prompt_pair"][0]
    assert "spin down" in report["prompt_pair"][1]
    steps = report["steps"]
    assert [row["step"] for row in steps] == list(range(len(steps)))
    assert [row["query_tokens"] for row in steps[1:]] == [1] * (len(steps) - 1)
    total = [row["retained_bits"] for row in steps]
    differing = [row["differing_bits"] for row in steps]
    assert sum(total) == report["cumulative_retained_bits"]
    assert sum(differing) == report["cumulative_differing_bits"]
    assert all(0 < different <= allocated for different, allocated in zip(differing, total))
    return list(range(1, len(steps) + 1)), list(accumulate(total)), list(accumulate(differing))


def main():
    plt.style.use("default")
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.0))
    for ax, size, title in zip(axes, ("7b", "27b"), ("Qwen2.5-7B", "Qwen3.8-27B")):
        steps, total, differing = load_series(size)
        scale = 1e12
        markers = sorted(set(range(0, len(steps), max(1, len(steps) // 6))) |
                         {len(steps) - 1})
        # Equal-length prompts allocate identical register widths.
        ax.plot(steps, [value / scale for value in total], color="C0", linewidth=2.2,
                label="Spin up")
        ax.plot(steps, [value / scale for value in total], color="C2", linewidth=1.1,
                linestyle="--", marker="*", markersize=7, markevery=markers,
                label="Spin down")
        ax.plot(steps, [value / scale for value in differing], color="C1", linewidth=2,
                label="Differing")
        ax.set_title(title, fontsize=8)
        ax.set_xlim(1, len(steps))
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=8)
        ax.grid(True, axis="y", alpha=0.25)
        ax.set_xlabel("Generation step", fontsize=8)
    axes[0].set_ylabel(r"Qubits ($10^{12}$)", fontsize=8)
    fig.suptitle("Ancilla qubits in inference", y=0.98, fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.01), fontsize=8)
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.35, top=0.79, wspace=0.35)
    base = ROOT / "paper"
    targets = (
        base / "output/pdf/qwen_step_bits.pdf",
        base / "figures/qwen_step_bits.svg",
        base / "figures/qwen_step_bits.png",
    )
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=220, bbox_inches="tight", pad_inches=0.04)
        print(target)
    plt.close(fig)


if __name__ == "__main__":
    main()
