"""Bar chart: number of studies covering each disease category."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Data read from the chart
data = {
    "Kidney disease": 6,
    "Heart/cardiovascular": 5,
    "Diabetes": 3,
    "Breast cancer": 2,
    "Lung cancer": 2,
}
categories = list(data)
counts = list(data.values())

BAR_COLORS = ["#4f8ef7", "#f2874b", "#3dbf8f", "#e05a8a", "#8e6bd6"]  # one color per bar
BG_COLOR = "#fcfcfc"


def main(output="disease_chart.png"):
    fig, ax = plt.subplots(figsize=(9.7, 5.0), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    width = 0.62
    for i, value in enumerate(counts):
        # Rounded-corner bars
        bar = FancyBboxPatch(
            (i - width / 2, 0), width, value,
            boxstyle="round,pad=0,rounding_size=0.06",
            mutation_aspect=4,
            linewidth=0, facecolor=BAR_COLORS[i % len(BAR_COLORS)],
        )
        ax.add_patch(bar)
        ax.text(i, value + 0.2, str(value), ha="center", va="bottom",
                fontsize=11, fontweight="bold", color="#333333")

    ax.set_xlim(-0.5, len(categories) - 0.5)
    ax.set_ylim(0, 10)
    ax.set_yticks([0, 2.5, 5, 7.5, 10])
    ax.set_yticklabels(["0", "2.5", "5", "7.5", "10"])
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories)

    # Light dashed horizontal grid, no frame
    ax.yaxis.grid(True, linestyle="--", linewidth=0.8, color="#e8e8e8")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", length=0, colors="#555555", labelsize=10)

    # Title and subtitle, left-aligned above the plot
    fig.text(0.01, 0.95, "Number_of_studies covering each disease category",
             fontsize=14, fontweight="bold", color="#111111", va="top")
    fig.text(0.01, 0.89, "Counts derived from the disease scopes listed in the comparison table.",
             fontsize=11, color="#666666", va="top")

    fig.subplots_adjust(left=0.05, right=0.99, top=0.80, bottom=0.10)
    fig.savefig(output, dpi=150, facecolor=BG_COLOR)
    print(f"Saved {output}")
    plt.show()


if __name__ == "__main__":
    main()
