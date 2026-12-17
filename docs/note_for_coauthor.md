# Note for Giovanna: where the paper stands after the R re-estimation

17 December 2026. Written from the two OEP referee reports (re-read in full for this note), your
list in `text.docx`, and the R re-estimation. Every number is produced by the scripts in `R/` and
stored in `output/`; details are in `docs/results_batch1.md`, `2.md`, `3.md`. Referees: **R1** is
the report with numbered points 1.1–5.2, **R2** the one with five major and seven minor comments.

## 1. Two things to check in the Stata files first

The R code reproduces Tables 4–9 of the submitted paper (149 of 180 cells to the printed digit).
Two rows only reproduce under a specific reading of the code. Could you confirm both?

1. **Table 6, GDP row (environmental consumption: 4.38, 7.36, 9.91, 9.73, 9.43).** In
   `cons_inv_new dataset.do`, lines 346–347, the consumption shock is multiplied by
   `env_investment_const_2015/gdp_const_2015` instead of the consumption share. R reproduces the
   printed row exactly with that line, and gives **1.57, 2.43, 2.78, 2.25, 1.82** with the
   consumption share. Table 9 (by income group) was run with the correct share.
2. **Table 5, GDP row (environmental investment: 1.83, 1.77, 1.97, 2.10, 1.88).** It is identical
   to the ex-2020–22 row of Table 10. The full-sample values are 1.80, 1.86, 2.07, 2.17, 1.94.

If the first is right, the multiplier "close to 10" that both referees stress (R1 1.3, R2 major 3)
was never a result, and the ranking consumption > investment goes with it.

## 2. What the new estimates say

New baseline, as R1 2.1–2.2 ask: exact changes scaled by lagged GDP, cumulative multipliers
estimated in one step by IV (Ramey–Zubairy), same controls and fixed effects as before,
Driscoll–Kraay standard errors.

| Cumulative GDP multiplier (s.e.) | Year 0 | Year 2 | Year 4 |
|---|---|---|---|
| Environmental, total | 2.73 (0.80) | 4.68 (1.91) | 4.76 (2.44) |
| Environmental, investment | 3.25 (0.63) | 4.85 (2.26) | 5.02 (3.13) |
| Environmental, consumption | 2.43 (1.16) | 4.85 (2.77) | 6.51 (3.35) |
| Non-environmental public spending, total | 0.87 (0.23) | 1.15 (0.30) | 1.14 (0.35) |
| **Per euro of total public spending, environmental shock as instrument** | **1.01 (0.29)** | **1.29 (0.42)** | **1.33 (0.46)** |

Four results, in order of importance:

1. **An environmental euro does not come alone.** One extra euro of environmental spending
   coincides with 2.7 euros of total public spending on impact and about 3.6 over four years. This
   is R1 1.3 and R2 major 1. Measured per euro of total public spending, as R1 asks, the GDP
   multiplier is 1.0–1.4, the same as for non-environmental spending.
2. **The sign is robust, the size is not.** The GDP response is positive in every check
   (leave-one-year-out, leave-one-country-out, two lags, no year effects, ex-COVID, clustering).
   But the per-environmental-euro multiplier ranges from 1.3 (controlling for same-year
   non-environmental spending) to 7.6 (dropping five countries) on impact.
3. **The identifying variation is narrow.** Bulgaria, Malta, Slovakia, Hungary and Lithuania
   supply 62% of the shock variance. The largest episodes are spikes and reversals (MT 2015/2016,
   HU 2013/2016, BG 2005–2008) or level breaks (SK consumption +100% in 2003, AT investment −88% in
   1997). Unverified guess: EU programming-period closures, accession, and reclassifications. This
   is your item 3 and R1 1.1/4.3: the table of the 20 largest shocks per spending type is in
   `output/diagnostics/largest_shocks.csv`, ready for the narrative check.
4. **No income-group difference.** With a lagged income dummy and a direct test, none of 60
   low-versus-high differences (GDP and private investment, both framings) has p < 0.10. Per euro of
   total spending the two groups are equal in point estimates (about 1.0 on impact).

Also: total and investment shocks are not predictable from lagged macro variables (p = 0.45,
0.90); consumption is borderline (p = 0.009 with Driscoll–Kraay, 0.36 clustered).

## 3. Referee points: status after re-reading both reports

| Point | Asked for | Status |
|---|---|---|
| R1 1.1 | Plot shocks, discuss largest episodes | Plot and table done; **narrative discussion not done** |
| R1 1.2 | Predictability test (Forni–Gambetti) | Simple lagged-variable test done; **factor version not done** |
| R1 1.3 | Response of total spending; multiplier relative to total, by IV | Done for total, investment, consumption (consumption weakly identified, F ≈ 3) |
| R1 2.1 | Exact lagged-GDP scaling | Done |
| R1 2.2 | One-step IV multipliers as baseline | Done |
| R1 2.3 | Multipliers only for GDP and private investment; IRFs for employment and productivity | Multipliers done; **employment and productivity IRFs not yet re-estimated in the new baseline** |
| R1 2.4 | Interpret as relative effects | Country-FE-only comparison done (larger without year effects); text not written |
| R1 3.1 | Group multipliers and differences in main text, revise abstract | Estimates done; text not written |
| R1 3.2 | Income split may proxy EU membership, EU funds, exchange-rate regime | **Not done** (acknowledgement in text; alternative splits need data) |
| R1 3.3 | Lagged state; acknowledge Gonçalves et al. | Lagged state done; text not written |
| R1 4.1 | 90/95% intervals | Done in all new output |
| R1 4.2 | Leave-one-year-out, longer lags | Done |
| R1 4.3 | What GF05 consumption contains (depreciation, user fees); accounting breaks | **Not done**; the shock table suggests accounting breaks are real |
| R1 4.4 | Table/text consistency | Two errors found (section 1); all tables now generated by code |
| R1 5.1–5.2 | Interpretation, caution | Text |
| R2 major 1 | Orthogonality; regulatory reform and EU-funded programmes as confounders; anticipation | Same-year other spending as control done; **EPS and EU-funds controls not done; no anticipation / pre-trend test yet** |
| R2 major 2 | Units; separate derivation per outcome (productivity elasticity) | GDP and investment done; **employment and productivity derivations not done** |
| R2 major 3 | Multipliers near 10 | Explained by section 1, point 1 |
| R2 major 4 | Comparable non-environmental multipliers | Done; no formal test of the difference yet |
| R2 major 5 | Heterogeneity evidence overstated | Confirmed and strengthened; **my 60 tests cover GDP and investment under two framings, not employment and productivity as in Tables 11–13** |
| R2 minor 1 | Abstract: investment vs consumption and productivity | Text; depends on productivity IRFs above |
| R2 minor 2–5 | Logs vs levels (interest rates), Figure 1 bands, notation, axis units | Text and figures |
| R2 minor 6–7 | Mean and Peak columns inconsistent | Confirmed; propose dropping both columns |

Gaps this re-reading added to the list, none needing new data:

- employment and productivity responses in the new baseline, with explicit units for each;
- heterogeneity tests for employment and productivity;
- a pre-trend test for anticipation (do private investment and employment move in the year
  before the shock?), which is R2's specific worry about investment programmes;
- a formal test of environmental against non-environmental multipliers.

## 4. Your `text.docx` items

| Item | Status |
|---|---|
| 1. Non-environmental spending as comparison; predictability; EPS as control | Comparison and a predictability test done; EPS needs data |
| 2. Cumulative IV as in Ramey–Zubairy | Done, now the baseline |
| 3. Ten largest positive and negative shocks; leave-one-year-out; drop 1% extremes | All done; the institutional explanation column is empty |
| 4. Alternative to Driscoll–Kraay; rethink heterogeneity (imports, EU funds, EPS) | Country clustering done as a check; alternative splits need data |
| 5. Country fixed effects only | Done |

On your doubt under item 1 (predictability as "una questione teorica"): the exclusion restriction
cannot be tested, but R1 asks for the predictability test by name, and the result is favourable
for total and investment spending, so it is worth reporting.

## 5. Framing: what the evidence can carry

Matthieu's choice is to carry both multipliers. A way to do that honestly:

- **Headline:** environmental spending shocks are followed by higher GDP and private investment;
  per euro of total public spending the multiplier is about 1.0–1.4 and indistinguishable from
  other public spending.
- **Second result:** the per-environmental-euro multiplier (2.7 on impact) is reported with the
  explicit warning that environmental spending moves with the rest of the budget, so it is an
  upper bound on the effect of the environmental euro itself.
- **Heterogeneity:** reported as an honest null, in the main text.
- **Dropped:** consumption > investment; high-income > low-income; multipliers near 10.

This is a more modest paper than the one submitted. Its contribution would be measurement and
the comparison with non-environmental spending (R2 major 4), not a large green multiplier.

## 6. Questions for you

1. Are the two readings in section 1 correct?
2. Do you agree with the baseline (exact scaling, one-step IV, same controls)? Driscoll–Kraay
   with lag 5 is inherited from the Stata files; lag 2 gives similar standard errors.
3. Should the environmental shock be made orthogonal to same-year non-environmental spending
   in the baseline, or kept as a robustness row? It changes the identification assumption.
4. Can you take the narrative check of the largest shocks (section 2, point 3)? You know the
   national accounts sources better.
5. Is it worth collecting EU-funds and EPS data now, given result 1?

## 7. Update after the gap checks (same day)

The four gaps listed in section 3 are now run; full tables in `docs/results_batch4.md`.

- **Employment and productivity** are re-estimated with explicit units. Productivity rises after
  environmental shocks (significant from year 2) and not after other public spending; investment
  and consumption do not differ. Employment is significant only for consumption, years 0–1.
- **Heterogeneity for employment and productivity:** 1 of 30 tests has p < 0.10 (employment,
  total, year 4), none with country clustering. Over all 90 tests: 1.
- **Anticipation:** no pre-trend before investment shocks. Consumption shocks are preceded by
  higher GDP (3.20, s.e. 0.96) and private investment (2.64, s.e. 1.31) in the year before.
- **Environmental against non-environmental, estimated jointly:** holding other public spending
  fixed, the environmental GDP multiplier is 1.29 (0.67) on impact and not different from the
  non-environmental one (p = 0.53). Private investment responds more to environmental spending
  (about 2 against 0.2 after two to four years, p < 0.01), driven by consumption, which is the
  component with the pre-trend.

Effect on the framing in section 5: the joint estimate gives a third, cleaner GDP number (1.3,
other spending held fixed) that agrees with the per-total-euro one. The only candidate for a
distinctive environmental result is private-investment crowding-in, and it needs the pre-trend
caveat.
