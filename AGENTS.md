# AGENTS.md — LP_europe

> Project-specific notes only. The **generic** working protocol (rules of engagement,
> scientific-production standards, backup/versioning, Zotero MCP) lives in the private
> `ai-config` repo (`global/AGENTS.global.md`) and is applied automatically from the user-level
> agent config. This file overrides the global protocol where they differ.

## 0. Project snapshot

- **Purpose:** paper "Measuring Environmental Fiscal Multipliers: Heterogeneity in European Countries" (Bordenave & Ciaffi).
- **Key question / goal:** macro effects (GDP, private investment, employment, labour productivity) of public environmental spending (COFOG GF05; total, investment, consumption) in 30 European countries, 1995–2022, and whether they differ by income group.
- **Method / stack:** panel local projections, country + year fixed effects, Driscoll–Kraay s.e. Originally Stata (`xtscc`); **R is now the working language** (`R/`). Python is used only for building the dataset and descriptive figures.
- **Status:** active. Desk-rejected at Oxford Economic Papers (OEP-D-26-00488); revising for a new submission. See `docs/revision_plan.md`.

## 1. Repo-specific rules

- **R pipeline is the source of truth for every number.** Run from the repo root: `Rscript R/01_replicate_submitted.R`, then `Rscript R/02_figures.R`, then `R/03_iv_multipliers.R` (new baseline), `R/04_shock_diagnostics.R`, `R/05_robustness.R`, `R/06_heterogeneity.R`, `R/07_gap_checks.R`. Outputs go to `output/` and are regenerated, never hand-edited.
- **Data:** `data/eurostat_green_panel_full.xlsx` is the estimation panel (built by `dataset_builder.py`). Do not edit it by hand; UK is dropped in estimation; `long_int` = `long_rate_filled_estonia_full`.
- **Legacy Stata material is read-only:** `green/green/*.do` and `green/green/full_folder_coauthor/` (coauthor's Dropbox folder). Keep as reference for what the submitted paper did; do not modify.
- **Two variants are kept on purpose** in `R/01_replicate_submitted.R`: `submitted` reproduces the manuscript as coded (including the GC→GDP scaling slip), `corrected` fixes it. New work builds on `corrected`.
- **Estimator convention:** `xtscc()` in `R/lp_functions.R` mirrors Stata `xtscc, fe lag(m)` (Bartlett kernel, no small-sample correction). Any change of estimator or inference is a modelling decision: ask first.
- **Confidential:** referee reports (`green/green/reviews/`) and unpublished drafts must not be shared outside the repo. The repo should be private.
- R packages available without CRAN: `data.table`, `readxl`, `ggplot2`, `plm`, `sandwich`, `lmtest`, `patchwork` (no `fixest`).

## 2. Repository map

```
LP_europe/
├── AGENTS.md, CLAUDE.md, CHANGELOG.md
├── R/                      ← estimation code (lp_functions.R, 01_replicate_submitted.R, 02_figures.R)
├── data/                   ← estimation panel + raw inputs (Eurostat, OECD Economic Outlook)
├── output/replication/     ← irf_all.csv, comparison_with_submitted_paper.csv
├── output/baseline/, diagnostics/, robustness/, heterogeneity/, gap_checks/ ← new-baseline results (generated)
├── output/figures/         ← IRF figures (generated)
├── docs/                   ← revision_plan.md and working documents
├── green/green/            ← legacy Stata .do files, reviews/, text.docx (coauthors' to-do), full_folder_coauthor/
├── dataset_builder.py, import oecd.py           ← dataset construction (Python)
├── *_classification*.py, classification_income/ ← income-group classification and plots
├── figure/, maps/          ← older descriptive figures and maps
└── *.pdf, *.docx           ← older drafts (2020 sample); not the submitted version
```

## 3. Active workstream

| # | Task | Priority | Status |
|---|---|---|---|
| 1 | Reproduce submitted Stata results in R | P1 | done (149/180 table cells exact; rest explained or minor, see CHANGELOG) |
| 2 | Decide revision strategy from referee reports + `text.docx` | P1 | proposed in `docs/revision_plan.md`, awaiting authors |
| 3 | New estimations | P1 | batches 1–4 done (`R/03`–`07`, `docs/results_batch1.md`–`4.md`, summary in `docs/note_for_coauthor.md`); both framings kept (per environmental euro and per total public euro); new-data items and narrative shock check todo |
| 4 | Reorganise legacy folders | P2 | proposed, not applied |

## 4. Working documents

- Live in `docs/` (`.md` for notes, `.qmd` for documents with live data and figures).
- Setup and conventions: ai-config README, section 9 (not yet installed in this repo).

## 5. Change log

Kept in `CHANGELOG.md`.
