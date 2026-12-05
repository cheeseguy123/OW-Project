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

greedy = pd.read_csv(OUTPUT / "greedy_iterations.csv")

# Extract greedy optimization results
iterations = greedy["iteration"]
performance = greedy["current_performance"]
heroes = greedy["hero"]
marginal = greedy["marginal_improvement"]

# Include initial empty team at iteration zero
plot_iterations = [0] + iterations.tolist()
plot_performance = [0.0] + performance.tolist()

# --------------------------------------------------
# Create line plot
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    plot_iterations,
    plot_performance,
    marker="o",
    linewidth=2,
    color="#1f77b4"
)

# Annotate each selected hero and marginal improvement
for x, y, hero, gain in zip(
    iterations, performance, heroes, marginal
):
    ax.annotate(
        f"{hero}\n+{gain:.3f}",
        (x, y),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center",
        fontsize=9
    )

# --------------------------------------------------
# Formatting
# --------------------------------------------------

ax.set_title("Greedy Optimization Progression")

ax.set_xlabel("Iteration")
ax.set_ylabel(r"Current performance score $P(\mathbf{x})$")

ax.set_xticks(range(6))
ax.set_ylim(0, 2.85)
ax.set_xlim(-0.25, 5.25)

ax.grid(alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()

# --------------------------------------------------
# Save figure
# --------------------------------------------------

fig.savefig(
    FIGURES / "greedy_progression.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()