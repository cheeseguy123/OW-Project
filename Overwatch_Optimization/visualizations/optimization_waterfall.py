from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------
# Load data
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

summary = pd.read_csv(OUTPUT / "optimization_summary.csv")

# Ensure consistent order
method_order = ["Individual-only", "Exhaustive", "Greedy"]
summary["method"] = pd.Categorical(
    summary["method"],
    categories=method_order,
    ordered=True
)
summary = summary.sort_values("method")

methods = summary["method"].tolist()
individual = summary["individual_performance"].to_numpy()
synergy = summary["weighted_synergy"].to_numpy()
performance = summary["performance_score"].to_numpy()

# --------------------------------------------------
# Create waterfall-style chart
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

group_centers = np.arange(len(methods)) * 4.0
bar_width = 0.8

x_individual = group_centers - 0.9
x_synergy = group_centers
x_final = group_centers + 0.9

# Individual contribution bars
bars_individual = ax.bar(
    x_individual,
    individual,
    width=bar_width,
    label="Individual contribution"
)

# Synergy adjustment bars
bars_synergy = ax.bar(
    x_synergy,
    synergy,
    width=bar_width,
    bottom=individual,
    label="Synergy adjustment"
)

# Final performance bars
bars_final = ax.bar(
    x_final,
    performance,
    width=bar_width,
    label="Final performance"
)

# --------------------------------------------------
# Add connector lines
# --------------------------------------------------

for xi, xs, xf, ind, syn, perf in zip(
    x_individual, x_synergy, x_final,
    individual, synergy, performance
):
    # top of individual bar to start of synergy bar
    ax.plot(
        [xi + bar_width / 2, xs - bar_width / 2],
        [ind, ind],
        linestyle="--",
        linewidth=1
    )

    # end of synergy adjustment to final bar
    ax.plot(
        [xs + bar_width / 2, xf - bar_width / 2],
        [perf, perf],
        linestyle="--",
        linewidth=1
    )

# --------------------------------------------------
# Add value labels
# --------------------------------------------------

for x, value in zip(x_individual, individual):
    ax.text(
        x,
        value + 0.03,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=9
    )

for x, ind, syn in zip(x_synergy, individual, synergy):
    if syn >= 0:
        ax.text(
            x,
            ind + syn + 0.02,
            f"{syn:+.4f}",
            ha="center",
            va="bottom",
            fontsize=9
        )
    else:
        ax.text(
            x,
            ind + syn - 0.04,
            f"{syn:+.4f}",
            ha="center",
            va="top",
            fontsize=9
        )

for x, value in zip(x_final, performance):
    ax.text(
        x,
        value + 0.03,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=9
    )

# --------------------------------------------------
# Formatting
# --------------------------------------------------

tick_positions = []
tick_labels = []

for center, method in zip(group_centers, methods):
    tick_positions.extend([center - 0.9, center, center + 0.9])
    tick_labels.extend(["Individual", "Synergy", "Final"])

ax.set_xticks(tick_positions)
ax.set_xticklabels(tick_labels, rotation=0)

# Group labels underneath
for center, method in zip(group_centers, methods):
    ax.text(
        center,
        -0.10,
        method,
        ha="center",
        va="top",
        fontsize=10,
        transform=ax.get_xaxis_transform()
    )

ax.set_title("Optimization Method Comparison")
ax.set_ylabel("Score contribution")
ax.axhline(0, linewidth=1)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

ax.set_ylim(-0.4, 2.95)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=3
)

fig.tight_layout()
fig.subplots_adjust(bottom=0.20)

# --------------------------------------------------
# Save figure
# --------------------------------------------------

fig.savefig(
    FIGURES / "optimization_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()