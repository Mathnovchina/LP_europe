# Does the multiplier differ with environmental policy stringency?
#  - state = high stringency. Two definitions per measure:
#      yearly: measure above the cross-country median of that year, LAGGED one year (same construction as the income state in R/06)
#      fixed : country's average within-year percentile rank above the median country (time-invariant group)
#  - measures: OECD EPS index (overall and its three pillars: market-based, non-market-based, technology support; 23 of 30 countries, to 2020) and
#              Eurostat environmental tax revenue in % of GDP (30 countries). Built by stringency_builder.py.
#  - one-step IV cumulative multipliers by state, all controls interacted with the state; test of low - high.
source("R/lp_functions.R")
d <- build_iv_vars(); OUT <- "output/stringency"; dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
s <- fread("data/stringency/stringency_panel.csv")
d <- merge(d, s, by = c("geo", "time"), all.x = TRUE); setkey(d, geo, time)
MEAS <- c(eps = "OECD EPS, overall", eps_mkt = "OECD EPS, market-based", eps_nmkt = "OECD EPS, non-market-based", eps_tech = "OECD EPS, technology support", envtax_gdp = "Environmental taxes, % of GDP")
env <- c("G", "GI", "GC"); H <- 4

for (m in names(MEAS)) {
  d[, med := median(get(m), na.rm = TRUE), by = time]
  d[, paste0("hi_", m) := as.numeric(get(m) > med)]
  d[, paste0("Ly_", m) := tlag(d, paste0("hi_", m))]                                   # yearly, lagged
  d[, rk := frank(get(m), na.last = "keep") / sum(!is.na(get(m))), by = time]
  cm <- d[, .(r = mean(rk, na.rm = TRUE)), by = geo]; cm[, f := as.numeric(r > median(r, na.rm = TRUE))]
  d[cm, paste0("Fx_", m) := i.f, on = "geo"]                                           # fixed country group
}
d[, c("med", "rk") := NULL]

est <- function(st, tv, g, o, h, denom, vce = "dk") {
  dd <- copy(d)[!is.na(get(st))]; w <- IV_CTL[[g]]; dd[, S := get(st)]
  xv <- paste0("cum_", if (denom == "env") g else "peci", h); zv <- paste0("shock_", g)
  dd[, `:=`(x_hi = get(xv) * S, x_lo = get(xv) * (1 - S), z_hi = get(zv) * S, z_lo = get(zv) * (1 - S))]
  for (v in w) dd[, paste0("s_", v) := get(v) * S]
  r <- iv_multi(dd, paste0("cum_", o, h), c("x_lo", "x_hi"), c("z_lo", "z_hi"), c(w, paste0("s_", w), if (tv) "S"), vce = vce)
  dif <- r$b[2] - r$b[1]; sed <- sqrt(r$V[1, 1] + r$V[2, 2] - 2 * r$V[1, 2])
  data.table(low = r$b[1], se_low = sqrt(r$V[1, 1]), high = r$b[2], se_high = sqrt(r$V[2, 2]),
             diff = dif, se_diff = sed, p_diff = 2 * pnorm(-abs(dif / sed)), F_low = r$F1[1], F_high = r$F1[2], N = r$N)
}
grid <- CJ(measure = names(MEAS), def = c("yearly", "fixed"), denom = c("env", "total"), spend = env, outcome = c("Y", "PINV"), h = 0:H, sorted = FALSE)
stv <- function(measure, def) paste0(if (def == "yearly") "Ly_" else "Fx_", measure)
res <- grid[, est(stv(measure, def), def == "yearly", spend, outcome, h, denom), by = .(measure, def, denom, spend, outcome, h)]
res[, p_diff_cluster := grid[, est(stv(measure, def), def == "yearly", spend, outcome, h, denom, "cluster")$p_diff, by = .(measure, def, denom, spend, outcome, h)]$V1]
res[, label := MEAS[measure]]
fwrite(res, file.path(OUT, "iv_multipliers_by_stringency.csv"))

# description of the groups
desc <- rbindlist(lapply(names(MEAS), function(m) rbindlist(lapply(c("yearly", "fixed"), function(df) {
  v <- stv(m, df); x <- d[!is.na(get(v)) & !is.na(shock_G)]
  data.table(measure = m, def = df, countries = uniqueN(x$geo), N = nrow(x), N_high = sum(x[[v]]),
             switches = if (df == "yearly") d[!is.na(get(v)), sum(get(v) != shift(get(v)), na.rm = TRUE), by = geo][, sum(V1)] else 0L,
             sd_shock_low = 100 * x[get(v) == 0, sd(shock_G)], sd_shock_high = 100 * x[get(v) == 1, sd(shock_G)],
             low_income_share_low = x[get(v) == 0, mean(low, na.rm = TRUE)], low_income_share_high = x[get(v) == 1, mean(low, na.rm = TRUE)],
             high_countries = if (df == "fixed") paste(sort(unique(x[get(v) == 1, geo])), collapse = " ") else "")
}))))
fwrite(desc, file.path(OUT, "stringency_groups.csv"))
cnt <- res[, .(tests = .N, sig10_dk = sum(p_diff < .10), sig10_cluster = sum(p_diff_cluster < .10), sig05_dk = sum(p_diff < .05), sig05_cluster = sum(p_diff_cluster < .05)), by = .(measure, def)]
fwrite(cnt, file.path(OUT, "test_counts.csv"))

# Is it income? (a) income split on the EPS sample; (b) EPS split within the high-income observations only
d[, L_low := tlag(d, "low")]; d[, Ly_income_high := 1 - L_low]; d[is.na(Ly_eps), Ly_income_high := NA]
d0 <- copy(d); gi <- CJ(denom = c("env", "total"), spend = env, outcome = c("Y", "PINV"), h = 0:H, sorted = FALSE)
run <- function(v, tv, lab) { r <- gi[, est(v, tv, spend, outcome, h, denom), by = .(denom, spend, outcome, h)]
  r[, p_diff_cluster := gi[, est(v, tv, spend, outcome, h, denom, "cluster")$p_diff, by = .(denom, spend, outcome, h)]$V1]; r[, check := lab]; r }
chk <- run("Ly_income_high", TRUE, "Income split (high vs low income) on the EPS sample")
d <- d0[L_low == 0]; chk <- rbind(chk, run("Ly_eps", TRUE, "EPS split, high-income observations only"), run("Fx_eps", FALSE, "EPS fixed split, high-income observations only"))
d <- d0[!(geo %in% c("SK", "HU"))]; chk <- rbind(chk, run("Ly_eps", TRUE, "EPS split, excluding SK and HU"))
d <- d0; fwrite(chk, file.path(OUT, "income_vs_stringency_checks.csv"))

options(width = 250)
st <- function(b, s) sprintf("%.2f (%.2f)%s", b, s, fifelse(abs(b / s) > 1.96, "**", fifelse(abs(b / s) > 1.645, "*", "")))
print(desc[, .(measure, def, countries, N, N_high, switches, sd_low = round(sd_shock_low, 3), sd_high = round(sd_shock_high, 3), li_low = round(low_income_share_low, 2), li_high = round(low_income_share_high, 2), high_countries)])
cat("\nGDP multipliers, total environmental spending\n")
print(res[outcome == "Y" & spend == "G" & h %in% c(0, 2, 4), .(measure, def, denom, h, low = st(low, se_low), high = st(high, se_high), diff = st(diff, se_diff), p_dk = round(p_diff, 3), p_cl = round(p_diff_cluster, 3), F_low = round(F_low, 1), F_high = round(F_high, 1), N)])
cat("\nCounts of high - low differences\n"); print(cnt); print(res[, .(tests = .N, sig10_dk = sum(p_diff < .10), sig10_cluster = sum(p_diff_cluster < .10), both = sum(p_diff < .10 & p_diff_cluster < .10))])
print(res[, .(sig10_dk = sum(p_diff < .10), sig10_cl = sum(p_diff_cluster < .10), both = sum(p_diff < .10 & p_diff_cluster < .10), n = .N), by = .(outcome, denom, spend)])
cat("\nChecks, GDP, total environmental spending\n")
print(chk[outcome == "Y" & spend == "G" & h %in% c(0, 2, 4), .(check, denom, h, low = st(low, se_low), high = st(high, se_high), diff = st(diff, se_diff), p_dk = round(p_diff, 3), p_cl = round(p_diff_cluster, 3), N)])
print(chk[, .(n = .N, sig10_dk = sum(p_diff < .10), sig10_cl = sum(p_diff_cluster < .10)), by = check])
