from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==================================================
# 1. Define file paths
# ==================================================

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

# ==================================================
# 2. Import the constructed synergy matrix
# ==================================================

S = pd.read_csv(
    OUTPUT / "synergy_matrix.csv",
    index_col=0
).to_numpy(dtype=float)

assert S.shape == (54, 54)

# ==================================================
# 3. Create the synergy heatmap
# ==================================================

limit = np.max(np.abs(S))

fig, ax = plt.subplots(figsize=(10, 9))

heatmap = ax.imshow(
    S,
    cmap="RdBu",
    vmin=-limit,
    vmax=limit,
    interpolation="nearest",
    extent=[0.5, 54.5, 54.5, 0.5]
)

# Add colorbar
fig.colorbar(
    heatmap,
    ax=ax,
    label="Pairwise Synergy Value"
)

# Separate hero roles
for boundary in [15.5, 38.5]:
    ax.axhline(boundary, color="black", linewidth=1)
    ax.axvline(boundary, color="black", linewidth=1)

# Label hero indices


# Label axes
ax.set_xlabel("Hero Index (j)")
ax.set_ylabel("Hero Index (i)")
ax.set_title("Hero Synergy Matrix")

plt.tight_layout()

# ==================================================
# 4. Save and display the heatmap
# ==================================================

plt.savefig(
    FIGURES / "synergy_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

print("Heatmap saved to:", FIGURES / "synergy_heatmap.png")

plt.show()