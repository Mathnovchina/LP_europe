# Gap checks from the second reading of the referee reports (no new data):
#  1. employment and productivity responses in the new baseline, explicit units (R1 2.3, R2 major 2)
#  2. income-group tests for employment and productivity (R2 major 5)
#  3. anticipation: do outcomes move BEFORE the shock? (R2 major 1)
#  4. formal test environmental vs non-environmental multipliers (R2 major 4)
source("R/lp_functions.R")
d <- build_iv_vars(); OUT <- "output/gap_checks"; dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
d[, L_low := tlag(d, "low")]
options(width = 220)
st <- function(b, s) sprintf("%.2f (%.2f)%s", b, s, fifelse(abs(b / s) > 1.96, "**", fifelse(abs(b / s) > 1.645, "*", "")))
ols <- function(dd, y, x, w, ...) iv_multi(dd, y, x, x, w, ...)       # OLS = IV with Z = X
env <- c("G", "GI", "GC"); H <- 4

# ---- 1. employment and productivity IRFs ----------------------------------------------------
# shock: change in spending / lagged GDP.  Outcomes at t+h relative to t-1:
#  emp_jobs : (E_{t+h}-E_{t-1}) / Y_{t-1} * 100  -> jobs per EUR 100,000 of the initial shock
#             (E in thousand persons, Y in million EUR)
#  emp_pct, prod_pct : 100 * log change           -> % response to a shock of 1% of GDP
#  prod_elast : log change on (G_t - G_{t-1})/G_{t-1} -> elasticity w.r.t. a proportional spending change
d[, L_E := tlag(d, "workers_thousands")]
for (h in 0:H) d[, paste0("jobs", h) := 100 * (tlag(d, "workers_thousands", -h) - L_E) / L_Y]
for (g in c(env, "N")) d[, paste0("prop_", g) := get(g) / get(paste0("L_", g)) - 1]
irf <- rbindlist(lapply(c(env, "N"), function(g) rbindlist(lapply(0:H, function(h) {
  w <- IV_CTL[[g]]; z <- paste0("shock_", g)
  f <- function(y, x, extra) { r <- ols(d, y, x, c(w, extra)); data.table(b = r$b, se = sqrt(r$V[1, 1]), N = r$N) }
  rbind(cbind(measure = "Employment, jobs per EUR 100,000", f(paste0("jobs", h), z, "L_d_emp")),
        cbind(measure = "Employment, % per 1% of GDP",      f(paste0("c_emp", h), z, "L_d_emp")),
        cbind(measure = "Productivity, % per 1% of GDP",    f(paste0("c_prod", h), z, "L_d_prod")),
        cbind(measure = "Productivity, elasticity",         f(paste0("c_prod", h), paste0("prop_", g), "L_d_prod")))[, `:=`(h = h, spend = g)]
}))))
irf[, label := factor(IV_LAB[spend], IV_LAB)]
fwrite(irf, file.path(OUT, "irf_employment_productivity.csv"))
cat("\n1. Employment and productivity responses (non-cumulated, level at t+h vs t-1)\n")
for (m in unique(irf$measure)) { cat("\n", m, "\n"); print(dcast(irf[measure == m][, cell := if (grepl("elast", m)) sprintf("%.3f (%.3f)%s", b, se, fifelse(abs(b/se) > 1.96, "**", fifelse(abs(b/se) > 1.645, "*", ""))) else st(b, se)], label ~ h, value.var = "cell")) }

# ---- 2. income-group tests for employment and productivity ------------------------------------
het <- rbindlist(lapply(env, function(g) rbindlist(lapply(0:H, function(h) rbindlist(lapply(
  list(c("Employment, jobs per EUR 100,000", paste0("jobs", h), "L_d_emp"), c("Productivity, % per 1% of GDP", paste0("c_prod", h), "L_d_prod")),
  function(s) rbindlist(lapply(c("dk", "cluster"), function(v) {
    dd <- copy(d); w <- c(IV_CTL[[g]], s[3]); z <- dd[[paste0("shock_", g)]]
    dd[, `:=`(z_low = z * L_low, z_high = z * (1 - L_low))]; for (x in w) dd[, paste0("lo_", x) := get(x) * L_low]
    r <- ols(dd, s[2], c("z_low", "z_high"), c(w, paste0("lo_", w), "L_low"), vce = v)
    dif <- r$b[1] - r$b[2]; sed <- sqrt(r$V[1, 1] + r$V[2, 2] - 2 * r$V[1, 2])
    data.table(spend = g, h = h, measure = s[1], vce = v, low = r$b[1], se_low = sqrt(r$V[1, 1]), high = r$b[2], se_high = sqrt(r$V[2, 2]),
               diff = dif, se_diff = sed, p = 2 * pnorm(-abs(dif / sed)))
  }))))))))
fwrite(het, file.path(OUT, "heterogeneity_employment_productivity.csv"))
cat("\n2. Income-group differences, employment and productivity (h = 0, 2, 4; DK)\n")
print(het[vce == "dk" & h %in% c(0, 2, 4), .(spend, measure, h, low = st(low, se_low), high = st(high, se_high), diff = st(diff, se_diff), p = round(p, 2))])
cat("Tests with p < 0.10:", het[vce == "dk", sum(p < .1)], "of", het[vce == "dk", .N], "(DK);", het[vce == "cluster", sum(p < .1)], "(cluster)\n")
print(het[p < .1, .(spend, measure, h, vce, diff = round(diff, 2), p = round(p, 3))])

# ---- 3. anticipation / pre-trends ------------------------------------------------------------
# outcome change over the year(s) BEFORE the shock, regressed on the shock at t;
# controls dated t-2 (second lags) so that they do not absorb the pre-shock year itself.
d[, L2_Y := tlag(d, "Y", 2)]; d[, L3_Y := tlag(d, "Y", 3)]
pre <- function(x, k) (tlag(d, x, 1) - tlag(d, x, 1 + k)) / tlag(d, "Y", 1 + k)
for (k in 1:2) { d[, paste0("pre_Y", k) := pre("Y", k)]; d[, paste0("pre_PINV", k) := pre("PINV", k)]
  d[, paste0("pre_jobs", k) := 100 * pre("workers_thousands", k)]; d[, paste0("pre_peci", k) := pre("peci", k)] }
ant <- rbindlist(lapply(env, function(g) rbindlist(lapply(1:2, function(k) rbindlist(lapply(
  c(GDP = "pre_Y", `Private investment` = "pre_PINV", `Employment (jobs per EUR 100,000)` = "pre_jobs", `Total public spending` = "pre_peci"),
  function(y) { w <- sub("^L_", "L2_", IV_CTL[[g]]); if (k == 2) w <- character(0)
    r <- ols(d, paste0(y, k), paste0("shock_", g), w); data.table(b = r$b, se = sqrt(r$V[1, 1]), N = r$N) }), idcol = "outcome")[, `:=`(spend = g, window = k)]))))
ant[, t := b / se]; fwrite(ant, file.path(OUT, "anticipation_pretrends.csv"))
cat("\n3. Pre-shock changes per euro of the shock at t (window 1: t-2 to t-1; window 2: t-3 to t-1)\n")
print(dcast(ant[, cell := st(b, se)], outcome + window ~ factor(spend, env), value.var = "cell"))

# ---- 4. environmental vs non-environmental, estimated jointly ---------------------------------
# cumulative GDP on cumulative environmental AND non-environmental spending, each instrumented by
# its own time-t change: the environmental multiplier holding the path of other spending fixed.
joint <- rbindlist(lapply(c("Y", "PINV"), function(o) rbindlist(lapply(0:H, function(h) {
  a <- iv_multi(d, paste0("cum_", o, h), paste0("cum_", c("G", "N"), h), paste0("shock_", c("G", "N")), c("L_d_G", "L_d_N", "L_d_gdp", "L_long_int"))
  k <- c("GI", "GC", "NI", "NC")
  b <- iv_multi(d, paste0("cum_", o, h), paste0("cum_", k, h), paste0("shock_", k), c(paste0("L_d_", k), "L_d_gdp", "L_long_int"))
  pd <- function(r, i, j) { dv <- r$b[i] - r$b[j]; s <- sqrt(r$V[i, i] + r$V[j, j] - 2 * r$V[i, j]); c(dv, s, 2 * pnorm(-abs(dv / s))) }
  mk <- function(r, i, j, nm) { x <- pd(r, i, j); data.table(pair = nm, env = r$b[i], se_env = sqrt(r$V[i, i]), nonenv = r$b[j], se_nonenv = sqrt(r$V[j, j]),
                                                             diff = x[1], se_diff = x[2], p = x[3], F_env = r$F1[i], F_nonenv = r$F1[j], N = r$N) }
  rbind(mk(a, 1, 2, "Total"), mk(b, 1, 3, "Investment"), mk(b, 2, 4, "Consumption"))[, `:=`(outcome = o, h = h)]
}))))
fwrite(joint, file.path(OUT, "env_vs_nonenv_joint.csv"))
cat("\n4. Joint estimation: environmental vs non-environmental cumulative multipliers\n")
print(joint[h %in% c(0, 2, 4), .(outcome, pair, h, env = st(env, se_env), nonenv = st(nonenv, se_nonenv), diff = st(diff, se_diff), p = round(p, 3), F_env = round(F_env, 1), F_nonenv = round(F_nonenv, 1))])
