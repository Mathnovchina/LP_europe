# Revision plan after the OEP desk rejection (OEP-D-26-00488)

Status: **proposal, nothing below is decided.** Sources: the two referee reports in
`green/green/reviews/`, the coauthors' to-do list `green/green/text.docx`, and the R replication
(`output/replication/`). Every number quoted here comes from `output/replication/irf_all.csv`
or `comparison_with_submitted_paper.csv`.

Referee labels: **R1** = structured report with numbered points (1.1–5.2); **R2** = report with five
major and seven minor comments.

## 1. What the replication changes before we touch the referee points

The R port reproduces Tables 4–9 of the submitted paper: 149 of 180 cells to the printed digit.
The cells that do not match are informative.

| Finding | Evidence | Consequence |
|---|---|---|
| **Table 6, GDP row (GC) is a coding slip.** The consumption shock was scaled by the *investment*/GDP ratio. | `cons_inv_new dataset.do` l. 346–347. R reproduces 4.38, 7.36, 9.91, 9.73, 9.43 with that scaling. With the consumption/GDP ratio: 1.57, 2.43, 2.78, 2.25, 1.82. | The "multiplier close to 10" that both referees single out (R1 1.3, R2 major 3) disappears. GC and GI multipliers are of similar size (GI: 1.80–2.17). The claim that consumption effects are larger than investment effects no longer holds for GDP. |
| The income-group table for GC (Table 9) used the correct scaling. | R matches Table 9 GDP rows only under the corrected scaling (low: 0.77–2.40; high: 4.35–5.64). | The submitted paper was internally inconsistent: a pooled 9.9 against group values of 2.4 and 5.6. |
| **Table 5, GDP row (GI) is the ex-COVID row.** | It equals the GI row of Table 10 (1.83, 1.77, 1.97, 2.10, 1.88). Full sample: 1.80, 1.86, 2.07, 2.17, 1.94. | Small numerically, but it is one of the table inconsistencies R1 4.4 and R2 minor 6–7 point to. |
| Precision is weak beyond impact. | t-statistics of the GDP coefficient, h = 0…4: G 3.69, 1.80, 1.55, 1.12, 0.37; GI 3.72, 1.13, 0.90, 0.80, 0.32; GC (corrected) 1.73, 1.32, 1.01, 0.15, 0.00. | At 90–95% (R1 4.1) only the impact GDP response of G and GI is significant. The corrected GC response is not significant at 90% at any horizon. |
| Not resolved: private-investment multipliers by income group for GI and GC differ from Tables 8–9 by up to ~0.5. | `comparison_with_submitted_paper.csv`. | Minor; these tables will be re-estimated anyway. |

These t-statistics are for horizon-by-horizon coefficients. The paper's cumulative multipliers are
ratios of sums and currently have no standard errors at all (R1 2.2).

## 2. Referee points mapped to actions

Effort: S = hours, M = a day or two, L = needs new data or substantial writing.

### A. Multiplier construction (R1 2.1–2.4, R2 major 2–3) — do first

| Action | Addresses | In `text.docx`? | Effort |
|---|---|---|---|
| A1. Replace the log approximation by exact Hall–Barro–Redlick variables: (G_t+h − G_t−1)/Y_t−1 and (Y_t+h − Y_t−1)/Y_t−1; same for private investment. | R1 2.1, R2 major 2 | no | S |
| A2. Estimate cumulative multipliers in one step by IV (Ramey–Zubairy): cumulative outcome on cumulative spending, instrumented by the time-t shock. Gives standard errors and first-stage F. | R1 2.2, R1 1.3 | item 2 | S–M |
| A3. Report multipliers only for GDP and private investment; IRFs only for employment and productivity, with a separate derivation of units per outcome. | R1 2.3, R2 major 2 | no | S |
| A4. Report 90% and 95% bands next to 68%. | R1 4.1 | no | S (figures already do this) |
| A5. Rebuild every table from code; fix Mean/Peak definitions. | R1 4.4, R2 minor 6–7 | no | S |

A1 + A2 are a change of baseline estimator: **authors' decision**. Recommendation: adopt both;
they are standard, answer the largest block of criticism, and the code base is ready for them.

### B. Identification (R1 1.1–1.3, R2 major 1) — the reason for rejection

| Action | Addresses | In `text.docx`? | Effort |
|---|---|---|---|
| B1. Plot the shock series; table of the 10 largest positive and negative innovations per spending type (country, year, size in % of GDP), then a narrative check of each (policy vs. reclassification, privatisation, one-offs). | R1 1.1, 4.3 | item 3 | S for the table, L for the narrative |
| B2. Predictability test: regress the shock on lagged macro information / common factors (Forni–Gambetti) and on professional forecasts if available. | R1 1.2, R2 major 1 | item 1 (with doubts) | M |
| B3. Response of total and non-environmental government spending to the environmental shock; if it moves, multiplier relative to total spending by IV. | R1 1.3 | no | S |
| B4. Control for the OECD Environmental Policy Stringency index (regulatory reforms as confounder). | R2 major 1 | item 1 | M (new data; EPS does not cover all 30 countries) |
| B5. EU-funds confounder: control for or split by structural/cohesion fund intensity. | R2 major 1, R1 3.2 | item 4 | L (new data) |

On the doubt in `text.docx` ("è una questione teorica, non una cosa che va testata"): the exclusion
restriction is indeed untestable, but *predictability* of the shock is testable and R1 asks for it by
name. A failed test would be informative for us too. Recommendation: run B1–B3 first, they need
no new data; decide on B4–B5 after seeing them.

### C. Is it environmental, or just government spending? (R2 major 4)

| Action | In `text.docx`? | Effort |
|---|---|---|
| C1. Same specification for non-environmental public consumption and investment (total minus GF05), reported side by side. | item 1 | S |

This is the cheapest way to give the paper a contribution that survives the corrected numbers:
the question becomes whether environmental spending differs from other spending of the same
economic type.

### D. Heterogeneity (R1 3.1–3.3, R2 major 5)

| Action | In `text.docx`? | Effort |
|---|---|---|
| D1. Lag the income dummy; state the Gonçalves et al. caveat. | no | S |
| D2. Move the formal difference tests into the main text, on the IV multipliers from A2. | no | S |
| D3. Rewrite abstract and section: none of the 60 tests is significant at 10% except one. | no | S |
| D4. Alternative splits: import share, EU-funds intensity, EPS. | item 4 | M–L |
| D5. Alternative inference to Driscoll–Kraay (30 countries, ~26 years): country-clustered, wild cluster bootstrap. | item 4 | M |

Decision needed: keep heterogeneity as a main contribution, or demote it to a section that
reports honest nulls? With the current evidence the second is easier to defend.

### E. Robustness and transparency (R1 4.2–4.3, 5.1–5.2, R2 minors)

| Action | In `text.docx`? | Effort |
|---|---|---|
| E1. Leave-one-year-out; drop top/bottom 1% of shocks. | item 3 | S |
| E2. Longer lag lengths (2, 3 lags of controls). | no | S |
| E3. Country fixed effects only (no year effects), framed as showing how much comes from removing the common European component; interpret baseline as *relative* multipliers (Nakamura–Steinsson). | item 5, R1 2.4 | S |
| E4. Data section: what GF05 consumption contains (depreciation, user fees), sources, classification table; axis units and normalisation in every caption. | R1 4.3, R2 minors 2–5 | M (writing) |

## 3. Proposed order

1. A1–A5 (new baseline) and C1. One batch, no new data.
2. B1–B3 and E1–E3. One batch, no new data.
3. Authors read the results and decide on framing (section 4) before any text is rewritten.
4. D1–D3, then the data-dependent items (B4, B5, D4) only if the framing needs them.

## 4. Decisions for the authors

1. **Baseline estimator:** move to exact lagged-GDP scaling + one-step IV cumulative multipliers (A1–A2)?
2. **Contribution:** with GC ≈ GI ≈ 2 and weak precision, what is the headline? Candidates: (a) environmental vs. non-environmental spending (C1); (b) composition, with honest uncertainty; (c) a more modest measurement paper.
3. **Heterogeneity:** main result or secondary section?
4. **New data:** is it worth collecting EPS and EU-funds series now, or only after steps 1–2?
5. **Target journal:** depends on 2. Not addressed here.
6. **The scaling slip:** the coauthor should confirm the reading of `cons_inv_new dataset.do` before anything is rewritten around it.
