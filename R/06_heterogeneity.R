# Income-group heterogeneity under the new baseline (revision plan D1-D3).
#  - state = low income (real GDP per capita below the yearly cross-country median), LAGGED one year
#  - one-step IV cumulative multipliers by state, all controls interacted with the state
#  - two framings: per environmental euro, and per euro of total public spending
#  - formal test of low - high
source("R/lp_functions.R")
d <- build_iv_vars(); OUT <- "output/heterogeneity"; dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
d[, L_low := tlag(d, "low")]
cat("Country-years switching state:", d[!is.na(L_low) & !is.na(low), sum(low != L_low)], "\n")
env <- c("G", "GI", "GC"); H <- 4

est <- function(g, o, h, denom, vce = "dk") {
  dd <- copy(d); w <- IV_CTL[[g]]
  xv <- paste0("cum_", if (denom == "env") g else "peci", h); zv <- paste0("shock_", g)
  dd[, `:=`(x_low = get(xv) * L_low, x_high = get(xv) * (1 - L_low), z_low = get(zv) * L_low, z_high = get(zv) * (1 - L_low))]
  for (v in w) dd[, paste0("lo_", v) := get(v) * L_low]
  r <- iv_multi(dd, paste0("cum_", o, h), c("x_low", "x_high"), c("z_low", "z_high"), c(w, paste0("lo_", w), "L_low"), vce = vce)
  dif <- r$b[1] - r$b[2]; sed <- sqrt(r$V[1, 1] + r$V[2, 2] - 2 * r$V[1, 2])
  data.table(low = r$b[1], se_low = sqrt(r$V[1, 1]), high = r$b[2], se_high = sqrt(r$V[2, 2]),
             diff = dif, se_diff = sed, p_diff = 2 * pnorm(-abs(dif / sed)), F_low = r$F1[1], F_high = r$F1[2], N = r$N)
}
grid <- CJ(denom = c("env", "total"), spend = env, outcome = c("Y", "PINV"), h = 0:H, sorted = FALSE)
res <- grid[, est(spend, outcome, h, denom), by = .(denom, spend, outcome, h)]
res[, p_diff_cluster := grid[, est(spend, outcome, h, denom, "cluster")$p_diff, by = .(denom, spend, outcome, h)]$V1]
fwrite(res, file.path(OUT, "iv_multipliers_by_income.csv"))

options(width = 220)
st <- function(b, s) sprintf("%.2f (%.2f)%s", b, s, fifelse(abs(b / s) > 1.96, "**", fifelse(abs(b / s) > 1.645, "*", "")))
show <- res[outcome == "Y" & h %in% c(0, 2, 4), .(denom, spend, h, low = st(low, se_low), high = st(high, se_high),
  diff = st(diff, se_diff), p_dk = round(p_diff, 2), p_cluster = round(p_diff_cluster, 2), F_low = round(F_low, 1), F_high = round(F_high, 1), N)]
cat("\nGDP multipliers by lagged income group\n"); print(show)
cat("\nPrivate investment\n")
print(res[outcome == "PINV" & h %in% c(0, 2, 4), .(denom, spend, h, low = st(low, se_low), high = st(high, se_high), diff = st(diff, se_diff), p_dk = round(p_diff, 2), p_cluster = round(p_diff_cluster, 2))])
cat("\nTests of low = high with p < 0.10 (DK):", res[, sum(p_diff < .10)], "of", nrow(res), "; with country clustering:", res[, sum(p_diff_cluster < .10)], "\n")
cat("Shock s.d. (% GDP) by group, total env. spending:\n"); print(d[!is.na(L_low), .(sd_shock = round(100 * sd(shock_G, na.rm = TRUE), 3), N = sum(!is.na(shock_G))), by = L_low])
