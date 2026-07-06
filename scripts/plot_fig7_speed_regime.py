from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


METHOD_COLORS = {
    "CMEMS": "#4C78A8",
    "No reliability weighting": "#F58518",
    "Proposed method": "#2F9E68",
}


def parse_stats(path: Path) -> dict[str, dict[str, dict[str, float | tuple[float, float]]]]:
    text = path.read_text(encoding="utf-8")
    result: dict[str, dict[str, dict[str, float | tuple[float, float]]]] = {}
    current_subset: str | None = None
    current_method: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        subset_match = re.match(r"\[(Q\d+\+)\]", line)
        if subset_match:
            current_subset = subset_match.group(1)
            result[current_subset] = {}
            current_method = None
            continue
        if current_subset and line in METHOD_COLORS:
            current_method = line
            result[current_subset][current_method] = {}
            continue
        if not current_subset or not current_method:
            continue
        value_match = re.match(r"(weighted_rmse|median_line)\s*=\s*([0-9.]+)", line)
        if value_match:
            result[current_subset][current_method][value_match.group(1)] = float(value_match.group(2))
            continue
        pair_match = re.match(r"(box|whisker)\s*=\s*\[([0-9.]+),\s*([0-9.]+)\]", line)
        if pair_match:
            result[current_subset][current_method][pair_match.group(1)] = (
                float(pair_match.group(2)),
                float(pair_match.group(3)),
            )
    return result


def draw_box(ax: plt.Axes, x: float, stats: dict[str, float | tuple[float, float]], color: str) -> None:
    q1, q3 = stats["box"]  # type: ignore[misc]
    w1, w2 = stats["whisker"]  # type: ignore[misc]
    median = float(stats["median_line"])
    rmse = float(stats["weighted_rmse"])

    ax.vlines(x, w1, w2, color=color, linewidth=1.5, alpha=0.85)
    ax.hlines([w1, w2], x - 0.08, x + 0.08, color=color, linewidth=1.5)
    ax.add_patch(Rectangle((x - 0.18, q1), 0.36, q3 - q1, facecolor=color, edgecolor=color, alpha=0.20))
    ax.hlines(median, x - 0.18, x + 0.18, color=color, linewidth=2.0)
    ax.scatter([x], [rmse], marker="D", s=42, color=color, edgecolor="white", linewidth=0.7, zorder=4)


def main() -> None:
    data_path = Path("examples/fig7_speed_regime/fig7_speed_regime_analysis_data.txt")
    out_dir = Path("examples/fig7_speed_regime/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = parse_stats(data_path)

    subsets = ["Q80+", "Q90+", "Q95+"]
    methods = ["CMEMS", "No reliability weighting", "Proposed method"]
    fig, ax = plt.subplots(figsize=(7.2, 3.5), constrained_layout=True)

    offsets = [-0.25, 0.0, 0.25]
    for i, subset in enumerate(subsets):
        for offset, method in zip(offsets, methods):
            draw_box(ax, i + offset, stats[subset][method], METHOD_COLORS[method])

    ax.set_xlim(-0.65, len(subsets) - 0.35)
    ax.set_ylim(0.0, 1.45)
    ax.set_xticks(range(len(subsets)), subsets)
    ax.set_ylabel("Vector error (m s$^{-1}$)")
    ax.grid(axis="y", color="#d0d0d0", linewidth=0.6, alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)

    handles = [
        Rectangle((0, 0), 1, 1, facecolor=METHOD_COLORS[m], edgecolor=METHOD_COLORS[m], alpha=0.25)
        for m in methods
    ]
    ax.legend(handles, methods, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    ax.text(0.02, 0.96, "diamond: weighted RMSE", transform=ax.transAxes, va="top", fontsize=8.5)

    fig.savefig(out_dir / "fig7_speed_regime.png", dpi=300)
    fig.savefig(out_dir / "fig7_speed_regime.pdf")
    print(f"Wrote {out_dir / 'fig7_speed_regime.png'}")
    print(f"Wrote {out_dir / 'fig7_speed_regime.pdf'}")


if __name__ == "__main__":
    main()
