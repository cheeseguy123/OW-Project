# Overwatch Team Composition Optimization

## Project Overview

This project was developed for APPM 3310 (Matrix Methods) at the University of Colorado Boulder. The objective is to investigate how individual hero performance and pairwise hero synergy can be incorporated into a mathematical model for optimizing Overwatch team compositions.

Using individual and pairwise hero win rate data, we construct a performance vector and a synergy matrix to evaluate feasible team compositions. We investigate and compare three optimization methods:

- Individual-only optimization
- Exhaustive search optimization
- Greedy optimization

## Mathematical Model

The model considers 54 heroes across three roles:

| Role | Number of Heroes | Heroes per Team |
|---|---:|---:|
| Tank | 15 | 1 |
| Damage | 23 | 2 |
| Support | 16 | 2 |
| Total | 54 | 5 |

These role constraints produce 455,400 feasible team compositions.

The objective function is:

$$P(x)=b^Tx+\frac{a}{2}x^TSx$$

where:

- $x$ is a binary hero selection vector.
- $b$ is the individual hero performance vector.
- $S$ is the symmetric pairwise synergy matrix.
- $a$ is the synergy weight.

The synergy matrix is constructed using individual hero win rates and adjusted pairwise win rates.

A standard deviation matching method was used to investigate an appropriate synergy weight. The calculated weight was approximately 0.489903, and the final selected weight was 0.5.

The finalized objective function is therefore:

$$P(x)=b^Tx+\frac{1}{4}x^TSx$$

## Data Source

The individual and pairwise hero statistics used in this project were obtained from [Counterwatch](https://www.counterwatch.gg/).

The original input datasets are located in the `data/` directory:

- `hero_win_rates.csv`: Individual hero win rates and roles.
- `counterwatch_pairs_all.csv`: Pairwise hero statistics, including adjusted pairwise win rates.

The analysis uses a fixed snapshot of these datasets to ensure reproducibility.

The analysis specifically utilizes the `shrunk_win_rate` column
from the pairwise hero dataset.

## Optimization Methods

### Individual-Only Optimization

Selects the heroes with the highest individual win rates while satisfying the team role constraints. This method serves as a baseline for comparison.

### Exhaustive Search

Evaluates all 455,400 feasible team compositions using the finalized objective function to identify a globally optimal composition.

### Greedy Optimization

Constructs a team one hero at a time by selecting the eligible hero that produces the greatest marginal increase in the objective function.

The resulting composition is compared against the global optimum obtained through exhaustive search.

## Key Results

| Method | Individual Contribution | Weighted Synergy | Final Performance |
|---|---:|---:|---:|
| Individual-only | 2.723000 | -0.234055 | 2.488945 |
| Exhaustive | 2.563000 | -0.010684 | 2.552316 |
| Greedy | 2.663000 | -0.130546 | 2.532454 |

The exhaustive search method improved the objective function score by approximately 2.55% relative to the individual-only baseline.

The greedy method achieved approximately 99.22% of the globally optimal objective function score and ranked 535th among all 455,400 feasible team compositions.

These performance scores are mathematical evaluation metrics rather than predicted win probabilities.

## Repository Structure

- `Overwatch_Optimization/`
  - `analysis/` — Main mathematical analysis and optimization program.
  - `data/` — Original input datasets.
  - `scraper/` — Data collection code.
  - `visualizations/` — Programs for generating figures.
  - `output/` — Numerical results, vectors, and matrices.
    - `figures/` — Generated visualizations.
  - `libReqs.txt` — Required Python libraries.

## Installation

Clone the repository:

```bash
git clone https://github.com/cheeseguy123/OW-Project.git
cd OW-Project/Overwatch_Optimization
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
pip install -r libReqs.txt
```

## Running the Analysis

From the `Overwatch_Optimization` directory, run:

```bash
python analysis/overwatch_full_analysis.py
```

The program constructs the mathematical quantities, determines the synergy weight, executes the optimization methods, compares their results, and exports the numerical results to the `output/` directory.

The provided input datasets should be retained to reproduce the original project results. Running the scraper may replace the original individual win rate dataset with updated statistics.

## Generating Visualizations

Close each displayed figure window to return control to the terminal.

The visualization programs can be executed individually after running the main analysis program:

```bash
python visualizations/synergy_heatmap.py
python visualizations/std_comparison.py
python visualizations/performance_distribution.py
python visualizations/individual_vs_synergy.py
python visualizations/optimization_waterfall.py
python visualizations/greedy_progression.py
```

All generated figures are saved in `output/figures/`.

## Numerical Outputs

| Output File | Description |
|---|---|
| individual_performance_vector.csv | Individual hero performance vector and indexing |
| pairwise_winrate_matrix.csv | Pairwise win rate matrix |
| synergy_matrix.csv | Constructed synergy matrix |
| synergy_weight_statistics.csv | Standard deviation and synergy weight statistics |
| optimization_summary.csv | Performance contributions for each optimization method |
| optimal_team_compositions.csv | Selected heroes for each method |
| optimal_selection_vectors.csv | Corresponding binary selection vectors |
| top_5_compositions.csv | Five highest-scoring feasible compositions |
| greedy_iterations.csv | Hero selection order and marginal improvements |
| optimization_statistics.csv | Numerical comparisons between optimization methods |
| team_performance_scores.csv | Performance contributions and scores for all feasible teams |

Hero indices in the exported CSV files use one-based indexing.

## Limitations

The objective function provides a simplified mathematical representation of team performance. It does not account for all factors affecting actual Overwatch matches, including player skill, map selection, opposing team compositions, and higher-order interactions between heroes.

The results should therefore be interpreted within the assumptions of the proposed model and the collected dataset.

## Project Information

Course: APPM 3310 — Matrix Methods

Institution: University of Colorado Boulder

Semester: Fall 2026