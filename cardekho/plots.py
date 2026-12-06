"""Plot the development age and annual-use comparisons for the price report."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from .data import OUTPUT_DIR, TARGET, load_study


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data, _, train, _ = load_study()
    development = data.iloc[train]
    by_age = development.groupby("vehicle_age")[TARGET]
    counts = by_age.size()
    prices = by_age.quantile([0.25, 0.5, 0.75]).unstack() / 100_000
    prices = prices.loc[counts >= 50]

    fig, ax = plt.subplots(figsize=(8, 3.15), layout="constrained")
    fig.patch.set_facecolor("#ffffff")
    ages = prices.index.to_numpy()
    ax.fill_between(ages, prices[0.25], prices[0.75], color="#d6ebe7",
                    label="Middle 50% of prices")
    ax.plot(ages, prices[0.5], color="#126760", lw=2.4, marker="o",
            markersize=4, label="Median price")
    ax.set_xlabel("Recorded vehicle age (years)", color="#31484d")
    ax.set_ylabel("Selling price (â‚¹ lakh)", color="#31484d")
    ax.set_xticks(ages)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b7c9c7")
    ax.tick_params(axis="both", length=0, pad=5, colors="#31484d")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5eae9")
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(OUTPUT_DIR / "cardekho_age_price.png", dpi=180, facecolor="white")
    plt.close(fig)

    stats = json.loads((OUTPUT_DIR / "insights_stats.json").read_text(encoding="utf-8"))
    lower, higher = stats["annual_use_bands"][1:3]
    matched = stats["matched_annual_use"]
    example = matched["example"]
    values = [(higher["median_price"] - lower["median_price"]) / 1000,
              matched["median_gap_rupees"] / 1000,
              (example["higher_median"] - example["lower_median"]) / 1000]
    labels = ["All listings in the two bands", "Typical matched group", "Seven-year-old Swift example"]
    fig, ax = plt.subplots(figsize=(8.5, 2.65), layout="constrained")
    ax.barh(labels, values, height=0.48, color=["#be8335", "#126760", "#4c8c86"])
    ax.axvline(0, color="#425d60", lw=1)
    for row, amount in enumerate(values):
        right = amount > 0
        ax.text(amount + (3 if right else -3), row,
                f"{amount:+.0f}", ha="left" if right else "right", va="center")
    ax.invert_yaxis()
    ax.set_xlim(-60, 112)
    ax.set_xlabel("Price gap for the higher-use band (â‚¹ thousands)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="both", length=0, colors="#31484d")
    fig.savefig(OUTPUT_DIR / "cardekho_usage_price.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

