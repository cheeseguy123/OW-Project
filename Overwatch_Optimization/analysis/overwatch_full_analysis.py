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

def P(x, a = 0.5):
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

# --------------------------------------------------
# 14.6 Final selected synergy weight
# --------------------------------------------------

a_final = 0.5

print(f"\nCalculated synergy weight: {a_star:.6f}")
print(f"\nFinal synergy weight: {a_final:.6f}")

# ==================================================
# 15. Individual-only optimization
# ==================================================

# Select heroes with the highest individual win rates
best_tank = sorted(T, key=lambda i: b[i], reverse=True)[:1]
best_damage = sorted(D, key=lambda i: b[i], reverse=True)[:2]
best_support = sorted(H, key=lambda i: b[i], reverse=True)[:2]

# Construct optimal individual-only team
individual_team = best_tank + best_damage + best_support

# Construct corresponding selection vector
x_individual = np.zeros(n, dtype=int)
x_individual[individual_team] = 1

# Verify role constraints
assert sum(x_individual[T]) == 1
assert sum(x_individual[D]) == 2
assert sum(x_individual[H]) == 2

# Calculate performance contributions
I_individual = b.T @ x_individual
T_individual = 0.5 * x_individual.T @ S @ x_individual

# Evaluate using finalized objective function
P_individual = P(x_individual, a_final)

# Verify global optimality for individual-only performance
assert np.isclose(I_individual, np.max(B_values))

# Display results
print("\n--- Individual-Only Optimization ---")

for i in individual_team:
    print(f"{roles[i]:8s} | {heroes[i]:15s} | {b[i]:.4f}")

print("\nOptimal selection vector:")
print(x_individual)

print("\nPerformance contributions:")
print(f"Individual contribution: {I_individual:.6f}")
print(f"Unweighted synergy:      {T_individual:.6f}")
print(f"Weighted synergy:        {a_final * T_individual:.6f}")
print(f"Final performance score: {P_individual:.6f}")

# ==================================================
# 16. Exhaustive search optimization
# ==================================================

# Calculate objective function for every feasible team
P_values = B_values + a_final * C_values

# Sort teams by performance score, highest to lowest
ranked_indices = np.argsort(-P_values, kind="stable")

# Identify the globally optimal composition
best_index = ranked_indices[0]
optimal_team = teams[best_index]

# Construct optimal selection vector
x_optimal = np.zeros(n, dtype=int)
x_optimal[optimal_team] = 1

# Verify role constraints
assert sum(x_optimal[T]) == 1
assert sum(x_optimal[D]) == 2
assert sum(x_optimal[H]) == 2

# Calculate optimal performance contributions
I_optimal = b.T @ x_optimal
T_optimal = 0.5 * x_optimal.T @ S @ x_optimal
P_optimal = P(x_optimal, a_final)

# Verify objective function calculation
assert np.isclose(P_optimal, np.max(P_values))

# Display globally optimal composition
print("\n--- Exhaustive Search Optimization ---")

print(f"Feasible teams evaluated: {len(teams):,}")

print("\nGlobally optimal team:")

for i in optimal_team:
    print(f"{roles[i]:8s} | {heroes[i]:15s} | {b[i]:.4f}")

print("\nOptimal selection vector:")
print(x_optimal)

print("\nPerformance contributions:")
print(f"Individual contribution: {I_optimal:.6f}")
print(f"Unweighted synergy:      {T_optimal:.6f}")
print(f"Weighted synergy:        {a_final * T_optimal:.6f}")
print(f"Final performance score: {P_optimal:.6f}")

# --------------------------------------------------
# 16.1 Display five highest-performing compositions
# --------------------------------------------------

print("\n--- Top 5 Team Compositions ---")

for rank, team_index in enumerate(ranked_indices[:5], start=1):

    current_team = teams[team_index]

    print(f"\nRank {rank}")

    for i in current_team:
        print(f"{roles[i]:8s} | {heroes[i]}")

    print(f"Individual contribution: {B_values[team_index]:.6f}")
    print(f"Unweighted synergy:      {C_values[team_index]:.6f}")
    print(f"Weighted synergy:        {a_final * C_values[team_index]:.6f}")
    print(f"Final performance score: {P_values[team_index]:.6f}")

# ==================================================
# 17. Compare individual-only and exhaustive results
# ==================================================

# Calculate differences in performance contributions
delta_I = I_optimal - I_individual
delta_T = T_optimal - T_individual
delta_P = P_optimal - P_individual

# Calculate percentage improvement
percent_improvement = 100 * delta_P / P_individual

# Identify shared and replaced heroes
shared_heroes = sorted(
    set(individual_team) & set(optimal_team)
)

removed_heroes = sorted(
    set(individual_team) - set(optimal_team)
)

added_heroes = sorted(
    set(optimal_team) - set(individual_team)
)

# Verify performance difference
assert np.isclose(delta_P, delta_I + a_final * delta_T)
assert P_optimal >= P_individual - 1e-10

# Display comparison
print("\n--- Optimization Comparison ---")

print(f"{'Contribution':<25}"
      f"{'Individual-only':>18}"
      f"{'Exhaustive':>15}"
      f"{'Difference':>15}")

print("-" * 73)

print(f"{'Individual':<25}"
      f"{I_individual:>18.6f}"
      f"{I_optimal:>15.6f}"
      f"{delta_I:>+15.6f}")

print(f"{'Unweighted synergy':<25}"
      f"{T_individual:>18.6f}"
      f"{T_optimal:>15.6f}"
      f"{delta_T:>+15.6f}")

print(f"{'Weighted synergy':<25}"
      f"{a_final * T_individual:>18.6f}"
      f"{a_final * T_optimal:>15.6f}"
      f"{a_final * delta_T:>+15.6f}")

print(f"{'Final performance':<25}"
      f"{P_individual:>18.6f}"
      f"{P_optimal:>15.6f}"
      f"{delta_P:>+15.6f}")

print(f"\nPerformance improvement: "
      f"{percent_improvement:.4f}%")

print(f"Heroes retained: {len(shared_heroes)}")
print(f"Heroes replaced: {len(removed_heroes)}")

print("\nShared heroes:")
for i in shared_heroes:
    print(heroes[i])

print("\nRemoved heroes:")
for i in removed_heroes:
    print(heroes[i])

print("\nAdded heroes:")
for i in added_heroes:
    print(heroes[i])

# ==================================================
# 18. Greedy optimization
# ==================================================

# Initialize empty selection vector
x_greedy = np.zeros(n, dtype=int)

# Store heroes in the order they are selected
greedy_team = []

# Define maximum number of heroes for each role
role_limits = {
    "Tank": 1,
    "Damage": 2,
    "Support": 2
}

# Track the number of selected heroes in each role
role_counts = {
    "Tank": 0,
    "Damage": 0,
    "Support": 0
}

# Track candidate evaluations
greedy_evaluations = 0

print("\n--- Greedy Optimization ---")

# Construct team one hero at a time
for k in range(5):

    best_hero = None
    best_gain = -np.inf

    # Evaluate every eligible hero
    for i in range(n):

        # Skip heroes already selected
        if x_greedy[i] == 1:
            continue

        # Skip heroes whose role is already full
        if role_counts[roles[i]] >= role_limits[roles[i]]:
            continue

        # Calculate marginal improvement
        gain = b[i] + a_final * (S[i, :] @ x_greedy)

        greedy_evaluations += 1

        # Retain hero with greatest improvement
        if gain > best_gain:
            best_gain = gain
            best_hero = i

    # Verify that a feasible hero was found
    assert best_hero is not None

    # Add selected hero to the team
    x_greedy[best_hero] = 1
    greedy_team.append(best_hero)

    # Update role counts
    role_counts[roles[best_hero]] += 1

    # Display current iteration
    print(f"\nIteration {k + 1}")
    print(f"Selected hero: {heroes[best_hero]}")
    print(f"Role: {roles[best_hero]}")
    print(f"Marginal improvement: {best_gain:.6f}")
    print(f"Current performance:  {P(x_greedy, a_final):.6f}")

# Verify final team constraints
assert sum(x_greedy) == 5
assert sum(x_greedy[T]) == 1
assert sum(x_greedy[D]) == 2
assert sum(x_greedy[H]) == 2

# Calculate final performance contributions
I_greedy = b.T @ x_greedy
T_greedy = 0.5 * x_greedy.T @ S @ x_greedy
P_greedy = P(x_greedy, a_final)

# Display final greedy composition
print("\n--- Final Greedy Composition ---")

for i in sorted(greedy_team):
    print(f"{roles[i]:8s} | {heroes[i]:15s} | {b[i]:.4f}")

print("\nGreedy selection vector:")
print(x_greedy)

print("\nPerformance contributions:")
print(f"Individual contribution: {I_greedy:.6f}")
print(f"Unweighted synergy:      {T_greedy:.6f}")
print(f"Weighted synergy:        {a_final * T_greedy:.6f}")
print(f"Final performance score: {P_greedy:.6f}")

print(f"\nCandidate evaluations: {greedy_evaluations}")

# ==================================================
# 19. Compare greedy and exhaustive optimization
# ==================================================

# Calculate optimality gap
greedy_gap = P_optimal - P_greedy

# Calculate relative optimality gap
greedy_gap_percent = 100 * greedy_gap / P_optimal

# Calculate percentage of global optimum achieved
greedy_optimality = 100 * P_greedy / P_optimal

# Calculate improvement over individual-only optimization
greedy_improvement = P_greedy - P_individual

greedy_improvement_percent = (
    100 * greedy_improvement / P_individual
)

# Identify shared heroes
greedy_shared = sorted(
    set(greedy_team) & set(optimal_team)
)

# Determine greedy team's rank among all feasible teams
greedy_rank = 1 + np.count_nonzero(
    P_values > P_greedy + 1e-10
)

# Percentage of teams with strictly lower performance
greedy_percentile = 100 * np.count_nonzero(
    P_values < P_greedy - 1e-10
) / len(teams)

# Verify comparison
assert P_greedy <= P_optimal + 1e-10

# Verify greedy team exists in exhaustive search
greedy_match = np.all(
    teams == np.array(sorted(greedy_team)),
    axis=1
)

assert np.count_nonzero(greedy_match) == 1

assert np.isclose(
    P_values[greedy_match][0],
    P_greedy
)

# Display comparison
print("\n--- Greedy vs. Exhaustive Optimization ---")

print(f"Global optimum:        {P_optimal:.6f}")
print(f"Greedy performance:    {P_greedy:.6f}")

print(f"\nAbsolute optimality gap: {greedy_gap:.6f}")
print(f"Relative optimality gap: {greedy_gap_percent:.4f}%")
print(f"Percentage of optimum:   {greedy_optimality:.4f}%")

print(f"\nImprovement over individual-only: "
      f"{greedy_improvement:.6f}")

print(f"Percentage improvement: "
      f"{greedy_improvement_percent:.4f}%")

print(f"\nGreedy team rank: {greedy_rank:,} / {len(teams):,}")
print(f"Greedy percentile: {greedy_percentile:.4f}%")

print(f"\nShared heroes with global optimum: "
      f"{len(greedy_shared)}")

for i in greedy_shared:
    print(heroes[i])

# Compare number of evaluations
print("\n--- Computational Comparison ---")

print(f"Exhaustive complete-team evaluations: {len(teams):,}")
print(f"Greedy marginal candidate evaluations: {greedy_evaluations:,}")

# --------------------------------------------------
# 19.1 Final comparison of all optimization methods
# --------------------------------------------------

print("\n--- Final Optimization Comparison ---")

print(f"{'Contribution':<25}"
      f"{'Individual-only':>18}"
      f"{'Exhaustive':>15}"
      f"{'Greedy':>15}")

print("-" * 73)

print(f"{'Individual':<25}"
      f"{I_individual:>18.6f}"
      f"{I_optimal:>15.6f}"
      f"{I_greedy:>15.6f}")

print(f"{'Unweighted synergy':<25}"
      f"{T_individual:>18.6f}"
      f"{T_optimal:>15.6f}"
      f"{T_greedy:>15.6f}")

print(f"{'Weighted synergy':<25}"
      f"{a_final * T_individual:>18.6f}"
      f"{a_final * T_optimal:>15.6f}"
      f"{a_final * T_greedy:>15.6f}")

print(f"{'Final performance':<25}"
      f"{P_individual:>18.6f}"
      f"{P_optimal:>15.6f}"
      f"{P_greedy:>15.6f}")

# ==================================================
# 20. Export final numerical results
# ==================================================

# --------------------------------------------------
# 20.1 Optimization summary
# --------------------------------------------------

summary = pd.DataFrame({
    "method": [
        "Individual-only",
        "Exhaustive",
        "Greedy"
    ],
    "individual_performance": [
        I_individual,
        I_optimal,
        I_greedy
    ],
    "unweighted_synergy": [
        T_individual,
        T_optimal,
        T_greedy
    ],
    "weighted_synergy": [
        a_final * T_individual,
        a_final * T_optimal,
        a_final * T_greedy
    ],
    "performance_score": [
        P_individual,
        P_optimal,
        P_greedy
    ]
})

summary.to_csv(
    OUTPUT / "optimization_summary.csv",
    index=False
)

# --------------------------------------------------
# 20.2 Optimal team compositions
# --------------------------------------------------

composition_rows = []

methods = {
    "Individual-only": individual_team,
    "Exhaustive": optimal_team,
    "Greedy": greedy_team
}

for method, selected_team in methods.items():

    for i in sorted(selected_team):

        composition_rows.append({
            "method": method,
            "hero_index": i + 1,
            "hero": heroes[i],
            "role": roles[i],
            "individual_win_rate": b[i]
        })

pd.DataFrame(composition_rows).to_csv(
    OUTPUT / "optimal_team_compositions.csv",
    index=False
)

# --------------------------------------------------
# 20.3 Optimal selection vectors
# --------------------------------------------------

selection_vectors = pd.DataFrame({
    "hero_index": np.arange(1, n + 1),
    "hero": heroes,
    "role": roles,
    "individual_only": x_individual,
    "exhaustive": x_optimal,
    "greedy": x_greedy
})

selection_vectors.to_csv(
    OUTPUT / "optimal_selection_vectors.csv",
    index=False
)

# --------------------------------------------------
# 20.4 Top five exhaustive search compositions
# --------------------------------------------------

top_team_rows = []

for rank, team_index in enumerate(
    ranked_indices[:5], start=1
):

    selected_team = teams[team_index]

    top_team_rows.append({
        "rank": rank,
        "tank": heroes[selected_team[0]],
        "damage_1": heroes[selected_team[1]],
        "damage_2": heroes[selected_team[2]],
        "support_1": heroes[selected_team[3]],
        "support_2": heroes[selected_team[4]],
        "individual_performance": B_values[team_index],
        "unweighted_synergy": C_values[team_index],
        "weighted_synergy": a_final * C_values[team_index],
        "performance_score": P_values[team_index]
    })

pd.DataFrame(top_team_rows).to_csv(
    OUTPUT / "top_5_compositions.csv",
    index=False
)

# --------------------------------------------------
# 20.5 Greedy optimization iterations
# --------------------------------------------------

greedy_rows = []

x_partial = np.zeros(n, dtype=int)

for k, i in enumerate(greedy_team, start=1):

    previous_score = P(x_partial, a_final)

    x_partial[i] = 1

    current_score = P(x_partial, a_final)

    greedy_rows.append({
        "iteration": k,
        "hero": heroes[i],
        "role": roles[i],
        "marginal_improvement": (
            current_score - previous_score
        ),
        "current_performance": current_score
    })

pd.DataFrame(greedy_rows).to_csv(
    OUTPUT / "greedy_iterations.csv",
    index=False
)

# --------------------------------------------------
# 20.6 Performance scores for all feasible teams
# --------------------------------------------------

all_results = pd.DataFrame({
    "tank_index": teams[:, 0] + 1,
    "damage_1_index": teams[:, 1] + 1,
    "damage_2_index": teams[:, 2] + 1,
    "support_1_index": teams[:, 3] + 1,
    "support_2_index": teams[:, 4] + 1,
    "individual_performance": B_values,
    "unweighted_synergy": C_values,
    "weighted_synergy": a_final * C_values,
    "performance_score": P_values
})

all_results.to_csv(
    OUTPUT / "team_performance_scores.csv",
    index=False
)

# --------------------------------------------------
# 20.7 Optimization statistics
# --------------------------------------------------

optimization_statistics = {
    "feasible_teams": len(teams),
    "exhaustive_improvement_percent": percent_improvement,
    "greedy_improvement_percent": greedy_improvement_percent,
    "greedy_absolute_gap": greedy_gap,
    "greedy_relative_gap_percent": greedy_gap_percent,
    "greedy_percentage_of_optimum": greedy_optimality,
    "greedy_rank": greedy_rank,
    "greedy_percentile": greedy_percentile,
    "greedy_candidate_evaluations": greedy_evaluations,
    "exhaustive_team_evaluations": len(teams),
    "individual_exhaustive_shared_heroes": len(shared_heroes),
    "greedy_exhaustive_shared_heroes": len(greedy_shared)
}

pd.DataFrame(
    optimization_statistics.items(),
    columns=["statistic", "value"]
).to_csv(
    OUTPUT / "optimization_statistics.csv",
    index=False
)

# --------------------------------------------------
# 20.8 Synergy weight statistics
# --------------------------------------------------

synergy_statistics = {
    "individual_mean": np.mean(B_values),
    "individual_minimum": np.min(B_values),
    "individual_maximum": np.max(B_values),
    "individual_standard_deviation": sigma_B,
    "synergy_mean": np.mean(C_values),
    "synergy_minimum": np.min(C_values),
    "synergy_maximum": np.max(C_values),
    "synergy_standard_deviation": sigma_C,
    "calculated_synergy_weight": a_star,
    "final_synergy_weight": a_final,
    "final_weighted_synergy_standard_deviation": (
        a_final * sigma_C
    )
}

pd.DataFrame(
    synergy_statistics.items(),
    columns=["statistic", "value"]
).to_csv(
    OUTPUT / "synergy_weight_statistics.csv",
    index=False
)

# --------------------------------------------------
# 20.9 Completion message
# --------------------------------------------------

print("\n--- Final Results Export ---")

print("All optimization results successfully exported.")
print("Output directory:", OUTPUT)

print("\nAnalysis completed successfully.")