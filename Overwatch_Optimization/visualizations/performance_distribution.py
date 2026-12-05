from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Locate project directories
ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

# Load previously exported results
results = pd.read_csv(
    OUTPUT / "team_performance_scores.csv"
)

summary = pd.read_csv(
    OUTPUT / "optimization_summary.csv"
)

scores = results["performance_score"]

# Create histogram
fig, ax = plt.subplots(figsize=(10, 6))

ax.hist(
    scores,
    bins=80,
    color="#b6c7d8",
    edgecolor="white",
    linewidth=0.35,
    label="All feasible teams"
)

# Assign colors to optimization methods
colors = {
    "Individual-only": "#b45309",
    "Exhaustive": "#227447",
    "Greedy": "#2459a6"
}

# Mark each optimization result
for row in summary.itertuples(index=False):

    ax.axvline(
        row.performance_score,
        color=colors[row.method],
        linestyle="--",
        linewidth=2,
        label=f"{row.method}: {row.performance_score:.6f}"
    )

# Format figure
ax.set_title("Distribution of Team Performance Scores")

ax.set_xlabel(r"Performance score $P(\mathbf{x})$")
ax.set_ylabel("Number of team compositions")

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
ax.legend(loc="upper left", fontsize=9)

fig.tight_layout()

# Save figure
fig.savefig(
    FIGURES / "performance_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()