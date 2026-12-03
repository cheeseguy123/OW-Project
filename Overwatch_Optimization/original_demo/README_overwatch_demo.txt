APPM 3310 Overwatch Project — Illustrative Complete Workflow

IMPORTANT: This is a worked demonstration, not a final validated research submission.
The calculated scores are model indices, not real five-player win probabilities.
Source hero roles are used verbatim (Sombra appears as Support in the provided CSV).

Files:
- overwatch_project_demo.pdf: compiled 10-page worked report example.
- overwatch_project_demo.tex: editable Overleaf/LaTeX report.
- overwatch_full_analysis.py: reproducible calculations and figures.
- counterwatch_pairs_all.csv: provided pair data.
- ow_pairwise_winrates.csv: symmetric W.
- ow_estimated_synergy.csv: symmetric estimated residual S.
- ow_hero_effects.csv: fitted additive hero effects.
- ow_sensitivity.csv: best lineups by gamma.
- ow_analysis_results.json: detailed numbers.
- ow_fig_*.pdf: vector plots embedded in TeX.

To rerun Python:
    python -m pip install numpy pandas matplotlib
    python overwatch_full_analysis.py

To compile TeX:
    pdflatex overwatch_project_demo.tex
    pdflatex overwatch_project_demo.tex

The assignment requests 10–15 pages excluding appendices; check main-text pagination and expand or revise if necessary. Add actual group attribution, independently verify current roles, pursue full-team validation, and document modeling limitations before submission.
