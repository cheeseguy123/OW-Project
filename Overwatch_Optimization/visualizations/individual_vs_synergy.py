from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Locate project directories
ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

# Load exported results
results = pd.read_csv(
    OUTPUT / "team_performance_scores.csv"
)

summary = pd.read_csv(
    OUTPUT / "optimization_summary.csv"
)

# Extract individual and synergy contributions
I = results["individual_performance"]
T = results["unweighted_synergy"]

# Calculate Pearson correlation coefficient
r = I.corr(T)

# Create hexagonal density plot
fig, ax = plt.subplots(figsize=(10, 6))

density = ax.hexbin(
    I,
    T,
    gridsize=65,
    mincnt=1,
    bins="log",
    cmap="Blues"
)

fig.colorbar(
    density,
    ax=ax,
    label="Number of team compositions (log scale)"
)

# Assign colors to optimization methods
colors = {
    "Individual-only": "#b45309",
    "Exhaustive": "#227447",
    "Greedy": "#2459a6"
}

# Mark the three optimization results
for row in summary.itertuples(index=False):

    ax.scatter(
        row.individual_performance,
        row.unweighted_synergy,
        color=colors[row.method],
        edgecolor="white",
        linewidth=1.2,
        s=110,
        zorder=5,
        label=row.method
    )

# Format figure
ax.set_title("Individual Performance vs. Pairwise Synergy")

ax.set_xlabel(r"Individual performance $I(\mathbf{x})$")
ax.set_ylabel(r"Unweighted synergy $T(\mathbf{x})$")

# Display correlation coefficient
ax.text(
    0.03,
    0.05,
    f"Pearson r = {r:.5f}",
    transform=ax.transAxes,
    bbox=dict(
        facecolor="white",
        edgecolor="lightgray",
        alpha=0.95
    )
)

ax.legend(loc="upper right")
ax.grid(alpha=0.15)
ax.set_axisbelow(True)

fig.tight_layout()

# Save figure
fig.savefig(
    FIGURES / "individual_vs_synergy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()