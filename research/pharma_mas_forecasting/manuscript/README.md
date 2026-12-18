# Manuscript: Robust Supply-Chain Disruption Forecasting under Partial Observability

Contents: `main_manuscript.tex` (+ compiled `main_manuscript.pdf`), `references.bib`, `figures/` (PDF+PNG, generated), `tables/` (generated .tex + `results_numbers.json`), `scripts/`, internal notes `MANUSCRIPT_EVIDENCE_AUDIT.md` and `LITERATURE_REVIEW_NOTES.md`.

Regenerate (from the repository root; needs the stored score files under `research/pharma_mas_forecasting/PLAN_B/`):
```bash
python -W ignore research/pharma_mas_forecasting/manuscript/scripts/make_figures.py
python -W ignore research/pharma_mas_forecasting/manuscript/scripts/make_tables.py
python -W ignore research/pharma_mas_forecasting/manuscript/scripts/verify_numbers.py
```
Compile (needs TeX Live with `IEEEtran.bst`, e.g. `texlive-publishers`):
```bash
cd research/pharma_mas_forecasting/manuscript && latexmk -pdf main_manuscript.tex
```
All figures and tables are produced from stored per-network score arrays; the scripts do not train models. Author names and affiliations are placeholders in the .tex file.
