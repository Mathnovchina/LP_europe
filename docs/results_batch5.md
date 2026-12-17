# Batch 5: does the multiplier differ with environmental policy stringency?

Date: 2026-12-17. Script: `R/08_stringency.R`. Data: `stringency_builder.py` → `data/stringency/` (sources in `data/stringency/SOURCES.md`). Output: `output/stringency/`.

## Question

Replace the income-group dummy by a low/high environmental-policy-stringency dummy and test whether multipliers differ.

## Data

- **OECD Environmental Policy Stringency (EPS) index**, 0–6, 1990–2020: overall index and its three pillars (market-based, non-market-based, technology support). Covers 23 of the 30 panel countries. Missing: BG, CY, HR, LT, LV, MT, RO.
- **Eurostat environmental tax revenue, % of GDP** (`env_ac_tax`): all 30 countries. A full-coverage alternative, but a weaker measure of stringency: revenue depends on the tax base as well as on rates.
- The ETS itself cannot be used: it is common to all EU members, so its EPS sub-indicator has no cross-country variation.

## Method

Same estimator as the income split (`R/06_heterogeneity.R`): one-step IV cumulative multipliers, country and year effects, Driscoll–Kraay lag 5, spending and instrument split by state, all controls interacted with the state, test of high − low. Also run with country-clustered errors.

Two definitions of "high stringency" for each measure:

- **yearly**: the measure is above the cross-country median of that year, lagged one year (as for income). Because the EPS ends in 2020, estimation years end in 2021.
- **fixed**: the country's average within-year rank is above the median country. Time-invariant groups; for the overall EPS the high group is CH, DE, DK, EE, FI, FR, IT, LU, NL, NO, SE.

Grid per measure and definition: 3 spending items × 2 outcomes (GDP, private investment) × 2 denominators (per environmental euro, per total public euro) × 5 horizons = 60 tests. Five measures × two definitions = 600 tests. No multiple-testing adjustment is applied; counts are reported against the 10% expected by chance.

## Evidence

Differences significant at 10% (out of 60 each):

| Measure | Definition | Driscoll–Kraay | Country clustering |
|---|---|---|---|
| EPS overall | yearly | 28 | 25 |
| EPS overall | fixed | 38 | 37 |
| EPS market-based | yearly | 0 | 0 |
| EPS market-based | fixed | 0 | 1 |
| EPS non-market | yearly | 10 | 3 |
| EPS non-market | fixed | 2 | 2 |
| EPS technology support | yearly | 6 | 2 |
| EPS technology support | fixed | 18 | 8 |
| Environmental taxes, % GDP | yearly | 13 | 1 |
| Environmental taxes, % GDP | fixed | 11 | 0 |

Overall EPS, yearly definition, total environmental spending (s.e. in parentheses):

| Outcome | Denominator | h | Low stringency | High stringency | High − low | p (DK) | p (cluster) |
|---|---|---|---|---|---|---|---|
| GDP | environmental euro | 0 | 2.12 (1.23) | 7.53 (2.62) | 5.41 (2.98) | 0.070 | 0.031 |
| GDP | environmental euro | 2 | 2.29 (2.42) | 9.98 (3.63) | 7.69 (3.93) | 0.050 | 0.077 |
| GDP | total public euro | 0 | 0.68 (0.33) | 1.57 (0.63) | 0.90 (0.70) | 0.200 | 0.098 |
| GDP | total public euro | 2 | 0.79 (0.62) | 2.23 (0.57) | 1.43 (0.89) | 0.108 | 0.038 |
| GDP | total public euro | 4 | 0.75 (0.83) | 1.76 (0.69) | 1.01 (1.13) | 0.370 | 0.167 |
| Private investment | total public euro | 0 | −0.28 (0.28) | 0.85 (0.68) | 1.12 (0.52) | 0.031 | 0.096 |
| Private investment | total public euro | 2 | −0.34 (0.36) | 1.42 (0.52) | 1.76 (0.39) | 0.000 | 0.030 |
| Private investment | total public euro | 4 | −0.32 (0.39) | 1.10 (0.53) | 1.42 (0.42) | 0.001 | 0.027 |

- With the overall EPS the point estimate is higher in the high-stringency group in 118 of 120 tests.
- The difference is strongest and most stable for private investment (significant at every horizon for total spending, both denominators, both inference methods). For GDP per total public euro it is significant in some horizons and with one inference method at a time.
- It comes from total and consumption spending; for investment spending the GDP difference is not significant with clustering at any horizon.
- Shock s.d. (total environmental spending, % of GDP): 0.105 in the low group, 0.058 in the high group.
- Share of low-income observations: 55% in the low-stringency group, 16% in the high group.

Checks (`output/stringency/income_vs_stringency_checks.csv`, 60 tests each):

| Check | Sig. at 10%, DK | Sig. at 10%, cluster |
|---|---|---|
| Income split on the same 23-country sample | 0 | 4 |
| EPS yearly split within high-income observations only | 0 | 13 |
| EPS fixed split within high-income observations only | 5 | 8 |
| EPS yearly split excluding SK and HU | 21 | 15 |

## Interpretation

- There **is** a statistical difference by overall EPS, unlike by income: multipliers are larger where environmental policy is more stringent. Income alone does not reproduce it on the same sample.
- It is not robust enough to be a headline result:
  - no single EPS pillar shows it, and the full-coverage tax measure does not show it with clustered errors;
  - within high-income observations the EPS split mostly disappears (yearly definition: 0 of 60 with Driscoll–Kraay errors; with clustering 3 of 30 for GDP and 10 of 30 for private investment), and the estimates are imprecise, so the contrast is largely between low-stringency, mostly lower-income observations (fixed definition: AT, BE, CZ, EL, ES, HU, IE, IS, PL, PT, SI, SK) and the rest;
  - multipliers of 7 to 14 per environmental euro in the high group are not credible magnitudes. They show the same pattern as the trimming checks in batch 2: where environmental shocks are small, the ratio is inflated. The per-total-euro figures (about 0.7 against 1.6 to 2.2) are the ones to read;
  - seven countries, including three of the five that dominate the shock variance, are outside the EPS sample;
  - 600 tests were run without adjustment.
- A reading consistent with the evidence: public environmental spending is followed by more private investment where regulation is stringent, i.e. spending and regulation may be complements. This is a hypothesis the split suggests; the design does not establish it.

## Decisions taken without asking (to confirm)

- Threshold: yearly cross-country median, lagged one year (mirrors the income state).
- EPS not extrapolated beyond 2020.
- Environmental tax revenue used as the "equivalent" full-coverage measure.
