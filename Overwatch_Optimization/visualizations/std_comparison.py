from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# Load data
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"
FIGURES = OUTPUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

stats = pd.read_csv(OUTPUT / "synergy_weight_statistics.csv")

stats_dict = dict(zip(stats["statistic"], stats["value"]))

sigma_I = stats_dict["individual_standard_deviation"]
sigma_T = stats_dict["synergy_standard_deviation"]
a_final = stats_dict["final_synergy_weight"]
weighted_sigma_T = stats_dict["final_weighted_synergy_standard_deviation"]

labels = [
    r"$\sigma_I$",
    r"$\sigma_T$",
    r"$\sigma_I$ (reference)",
    r"$a\sigma_T$"
]

values = [sigma_I, sigma_T, sigma_I, weighted_sigma_T]

# Create grouped bar chart
fig, ax = plt.subplots(figsize=(9, 6))

x = [0, 1]
width = 0.30

individual_bars = ax.bar(
    [i - width / 2 for i in x],
    [sigma_I, sigma_I],
    width,
    label="Individual contribution"
)

synergy_bars = ax.bar(
    [i + width / 2 for i in x],
    [sigma_T, weighted_sigma_T],
    width,
    label="Synergy contribution"
)

# Add value labels
ax.bar_label(individual_bars, fmt="%.6f", padding=4)
ax.bar_label(synergy_bars, fmt="%.6f", padding=4)

# Formatting
ax.set_title("Standard Deviation Comparison")
ax.set_ylabel("Standard deviation")

ax.set_xticks(x)
ax.set_xticklabels([
    "Before weighting (a = 1)",
    "After weighting (a = 0.5)"
])

ax.set_ylim(0, 1.15 * sigma_T)

ax.legend()
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    FIGURES / "std_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()