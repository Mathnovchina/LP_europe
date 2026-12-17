# Changelog - LP_europe

| Date | Task ref | Files | Backup | Description | Status |
|---|---|---|---|---|---|
| 2026-12-17 | Init | `AGENTS.md`, `CHANGELOG.md`, `CLAUDE.md`, `.claude/settings.json` | n/a | Created from the ai-config template (`init-repo.ps1 -Claude` equivalent, done by hand on Linux). | Done |
| 2026-12-17 | 1 | `R/lp_functions.R`, `R/01_replicate_submitted.R`, `R/02_figures.R`, `output/` | git | R port of the Stata local projections; hand-coded Driscoll–Kraay estimator matching `xtscc`. Tables 4–9 of the submitted paper compared cell by cell: 149/180 exact. | Done |
| 2026-12-17 | 1 | `data/eurostat_green_panel_full.xlsx` | git (moved, identical to coauthor copy) | Estimation panel moved from `green/green/` to `data/`. | Done |
| 2026-12-17 | 1 | — | n/a | Finding: Table 6 GDP row (GC, 4.38…9.91) comes from scaling the consumption shock by the *investment*/GDP ratio (`cons_inv_new dataset.do`, l. 346–347). With own scaling: 1.57, 2.43, 2.78, 2.25, 1.82. The income-group Table 9 used the correct scaling. | To discuss |
| 2026-12-17 | 1 | — | n/a | Finding: Table 5 GDP row (GI) equals the ex-2020–22 row of Table 10; full-sample values are 1.80, 1.86, 2.07, 2.17, 1.94. | To discuss |
| 2026-12-17 | 1 | — | n/a | Open: small unexplained differences (≤0.5) in private-investment multipliers by income group for GI and GC (Tables 8–9). | Open |
| 2026-12-17 | 2 | `docs/revision_plan.md` | n/a | Referee points mapped to actions and to `text.docx`. | Proposed |
| 2026-12-17 | 3 | `R/03_iv_multipliers.R`, `R/lp_functions.R` (`xtscc_iv`), `output/baseline/`, `docs/results_batch1.md` | git | Batch 1: exact lagged-GDP scaling, one-step IV cumulative multipliers with DK s.e., non-environmental comparison, response of total public spending. Finding: an environmental euro coincides with ~1.7–2.6 euros of other public spending; per euro of total spending the GDP multiplier is 1.0–1.4. | Done, to discuss |
| 2026-12-17 | 3 | `R/04_shock_diagnostics.R`, `R/05_robustness.R`, `R/lp_functions.R` (`build_iv_vars`, `fe_resid`, `xtscc_iv` options), `output/diagnostics/`, `output/robustness/`, `docs/results_batch2.md` | git | Batch 2: shock series and largest episodes, predictability tests, specification checks, leave-one-year/country-out. Finding: 5 countries (BG, MT, SK, HU, LT) supply 62% of shock variance; sign of GDP response robust, magnitude not (trimming raises multipliers to 5–20; controlling for same-year non-env. spending halves them). | Done, to discuss |
