from pathlib import Path
import unicodedata
import itertools
import numpy as np
import pandas as pd

# ==================================================
# 1. Define file paths
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data"
OUTPUT = ROOT / "output"

OUTPUT.mkdir(parents=True, exist_ok=True)

# ==================================================
# 2. Import datasets
# ==================================================

individual = pd.read_csv(DATA / "hero_win_rates.csv")
pairs = pd.read_csv(DATA / "counterwatch_pairs_all.csv")

# ==================================================
# 3. Normalize hero names
# ==================================================

def normalize_name(name):
    name = unicodedata.normalize("NFKD", name)
    name = name.encode("ascii", "ignore").decode("ascii")
    return "".join(c for c in name.lower() if c.isalnum())

# ==================================================
# 4. Establish hero indexing
# ==================================================

role_order = ["Tank", "Damage", "Support"]

individual["role"] = pd.Categorical(
    individual["role"],
    categories=role_order,
    ordered=True
)

individual = individual.sort_values(
    ["role", "hero"]
).reset_index(drop=True)

heroes = individual["hero"].tolist()
roles = individual["role"].tolist()

n = len(heroes)

idx = {
    normalize_name(hero): i
    for i, hero in enumerate(heroes)
}

# ==================================================
# 5. Construct individual performance vector b
# ==================================================

b = individual["win_rate"].to_numpy(dtype=float)

# ==================================================
# 6. Construct pairwise win rate matrix W
# ==================================================

W = np.zeros((n, n))

observed = np.zeros((n, n), dtype=bool)

for row in pairs.itertuples(index=False):

    i = idx[normalize_name(row.hero_1)]
    j = idx[normalize_name(row.hero_2)]

    if i == j or observed[i, j]:
        raise ValueError("Invalid or duplicate hero pairing.")

    W[i, j] = row.shrunk_win_rate
    W[j, i] = row.shrunk_win_rate

    observed[i, j] = True
    observed[j, i] = True

# ==================================================
# 7. Construct synergy matrix S
# ==================================================

S = np.zeros((n, n))

for i in range(n):
    for j in range(i + 1, n):

        synergy = W[i, j] - (b[i] + b[j]) / 2

        S[i, j] = synergy
        S[j, i] = synergy

# ==================================================
# 8. Define role index sets
# ==================================================

T = [i for i in range(n) if roles[i] == "Tank"]
D = [i for i in range(n) if roles[i] == "Damage"]
H = [i for i in range(n) if roles[i] == "Support"]

# ==================================================
# 9. Validate vector and matrices
# ==================================================

assert n == 54
assert len(idx) == 54

assert len(T) == 15
assert len(D) == 23
assert len(H) == 16

assert b.shape == (54,)
assert W.shape == (54, 54)
assert S.shape == (54, 54)

assert np.all((b >= 0) & (b <= 1))
assert np.all((W >= 0) & (W <= 1))

assert observed.sum() // 2 == 1431

assert np.allclose(W, W.T)
assert np.allclose(S, S.T)

assert np.allclose(np.diag(S), 0)

# ==================================================
# 10. Export mathematical quantities
# ==================================================

individual["index"] = np.arange(1, n + 1)

individual[["index", "hero", "role", "win_rate"]].to_csv(
    OUTPUT / "individual_performance_vector.csv",
    index=False
)

pd.DataFrame(
    W, index=heroes, columns=heroes
).to_csv(OUTPUT / "pairwise_winrate_matrix.csv")

pd.DataFrame(
    S, index=heroes, columns=heroes
).to_csv(OUTPUT / "synergy_matrix.csv")

# ==================================================
# 11. Display results
# ==================================================

print("Number of heroes:", n)

print("\nRole counts:")
print("Tank:", len(T))
print("Damage:", len(D))
print("Support:", len(H))

print("\nDimensions:")
print("b:", b.shape)
print("W:", W.shape)
print("S:", S.shape)

print("\nIndividual performance vector:")
print(b)

print("\nSynergy matrix:")
print(S)

print("\nS is symmetric:", np.allclose(S, S.T))
print("S has zero diagonal:", np.allclose(np.diag(S), 0))

print("\nAll validation checks passed.")
print("Files saved to:", OUTPUT)

# ==================================================
# 12. Define objective function P(x)
# ==================================================

def P(x, a = 1.0):
    individual = b.T @ x
    synergy = (a / 2) * x.T @ S @ x

    return individual + synergy

# ==================================================
# 13. Evaluate an example team composition
# ==================================================

team = ["Reinhardt", "Reaper", "Genji", "Ana", "Mercy"]

# Construct binary selection vector x
x = np.zeros(n, dtype=int)

for hero in team:
    i = idx[normalize_name(hero)]
    x[i] = 1

# Verify role constraints
assert sum(x[T]) == 1
assert sum(x[D]) == 2
assert sum(x[H]) == 2

# Calculate unweighted contributions
individual_score = b.T @ x
synergy_score = 0.5 * x.T @ S @ x

# Display selected team
print("\n--- Example Team Composition ---")

for hero in team:
    print(hero)

print("\nSelection vector x:")
print(x)

print(f"\nIndividual contribution: {individual_score:.6f}")
print(f"Unweighted synergy:      {synergy_score:.6f}")

# Evaluate performance for different values of a
a_values = [0, 0.5, 1, 2, 5, 10]

print("\n--- Effect of Synergy Constant ---")

for a in a_values:

    weighted_synergy = a * synergy_score
    total_score = P(x, a)

    print(
        f"a = {a:5.1f} | "
        f"Individual = {individual_score:.6f} | "
        f"Synergy = {weighted_synergy:+.6f} | "
        f"P(x) = {total_score:.6f}"
    )
    
# ==================================================
# 14. Determine synergy constant a using
#     the standard deviation method
# ==================================================

# Store all feasible team compositions
teams = []

# Store individual and synergy contributions
B_values = []
C_values = []

# --------------------------------------------------
# 14.1 Enumerate all feasible teams
# --------------------------------------------------

for tank in T:
    for damage in itertools.combinations(D, 2):
        for support in itertools.combinations(H, 2):

            team = (tank, *damage, *support)

            # Individual contribution: b^T x
            B = sum(b[i] for i in team)

            # Synergy contribution: (1/2) x^T S x
            C = sum(
                S[i, j]
                for i, j in itertools.combinations(team, 2)
            )

            # Store results
            teams.append(team)
            B_values.append(B)
            C_values.append(C)

# Convert results into NumPy arrays
teams = np.array(teams, dtype=int)
B_values = np.array(B_values)
C_values = np.array(C_values)

# Verify number of feasible compositions
assert len(teams) == 455400

# --------------------------------------------------
# 14.2 Calculate population standard deviations
# --------------------------------------------------

sigma_B = np.std(B_values)
sigma_C = np.std(C_values)

# Prevent division by zero
if sigma_C == 0:
    raise ValueError("Synergy standard deviation is zero.")

# --------------------------------------------------
# 14.3 Determine synergy constant
# --------------------------------------------------

a_star = sigma_B / sigma_C

# --------------------------------------------------
# 14.4 Verify weighted standard deviation
# --------------------------------------------------

sigma_weighted_C = np.std(a_star * C_values)

assert np.isclose(sigma_B, sigma_weighted_C)

# --------------------------------------------------
# 14.5 Display results
# --------------------------------------------------

print("\n--- Synergy Constant Investigation ---")

print(f"Feasible teams: {len(teams):,}")

print("\nIndividual contribution statistics:")
print(f"Mean:               {np.mean(B_values):.6f}")
print(f"Minimum:            {np.min(B_values):.6f}")
print(f"Maximum:            {np.max(B_values):.6f}")
print(f"Standard deviation: {sigma_B:.6f}")

print("\nSynergy contribution statistics:")
print(f"Mean:               {np.mean(C_values):.6f}")
print(f"Minimum:            {np.min(C_values):.6f}")
print(f"Maximum:            {np.max(C_values):.6f}")
print(f"Standard deviation: {sigma_C:.6f}")

print("\nCalculated synergy constant:")
print(f"a = {a_star:.6f}")

print("\nStandard deviation verification:")
print(f"Individual:       {sigma_B:.6f}")
print(f"Weighted synergy: {sigma_weighted_C:.6f}")

print("\nStandard deviation method completed.")
