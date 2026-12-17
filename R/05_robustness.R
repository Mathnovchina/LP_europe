# Batch 2b (revision plan E1-E3): robustness of the IV cumulative GDP and private-investment multipliers.
source("R/lp_functions.R")
d <- build_iv_vars(); OUT <- "output/robustness"; dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
env <- c("G", "GI", "GC"); HS <- c(0, 2, 4)
est <- function(dd, g, o, h, w = IV_CTL[[g]], ...) xtscc_iv(dd, paste0("cum_", o, h), paste0("cum_", g, h), paste0("shock_", g), w, ...)
grid <- CJ(spend = env, outcome = c("Y", "PINV"), h = HS, sorted = FALSE)
run <- function(name, f) grid[, f(spend, outcome, h), by = .(spend, outcome, h)][, check := name]

# identified shock residuals, for trimming
for (g in env) {
  z <- paste0("shock_", g); ok <- complete.cases(d[, c(z, IV_CTL[[g]]), with = FALSE])
  d[ok, paste0("res_", g) := fe_resid(d[ok], z, IV_CTL[[g]])[[1]]]
}
trim <- function(g, p) { r <- d[[paste0("res_", g)]]; q <- quantile(r, c(p, 1 - p), na.rm = TRUE); d[is.na(r) | (r > q[1] & r < q[2])] }
big5 <- c("BG", "MT", "SK", "HU", "LT")

spec <- rbind(
  run("Baseline", function(g, o, h) est(d, g, o, h)),
  run("DK lag 2", function(g, o, h) est(d, g, o, h, m = 2)),
  run("Clustered by country", function(g, o, h) est(d, g, o, h, vce = "cluster")),
  run("Two lags of controls", function(g, o, h) est(d, g, o, h, w = c(IV_CTL[[g]], sub("^L", "L2", IV_CTL[[g]])))),
  run("Country FE only (no year FE)", function(g, o, h) est(d, g, o, h, time_fe = FALSE)),
  run("Excluding 2020-22", function(g, o, h) est(d[time <= 2019 - h], g, o, h)),
  run("Trim 1% largest |shocks| each tail", function(g, o, h) est(trim(g, .01), g, o, h)),
  run("Trim 5% each tail", function(g, o, h) est(trim(g, .05), g, o, h)),
  run("Excluding BG, MT, SK, HU, LT", function(g, o, h) est(d[!geo %in% big5], g, o, h)),
  run("Control: same-year non-env. spending change", function(g, o, h) est(d, g, o, h, w = c(IV_CTL[[g]], "shock_N"))))
spec[, t := mult / se]
fwrite(spec, file.path(OUT, "specification_checks.csv"))

loo <- function(by, vals, f) rbindlist(lapply(vals, function(v) grid[, est(f(v), spend, outcome, h), by = .(spend, outcome, h)][, dropped := as.character(v)]))
loy <- loo("year", sort(unique(d$time))[-1], function(v) d[time != v])[, type := "year"]
loc <- loo("country", unique(d$geo), function(v) d[geo != v])[, type := "country"]
lo <- rbind(loy, loc); fwrite(lo, file.path(OUT, "leave_one_out.csv"))
los <- lo[, .(min = min(mult), dropped_min = dropped[which.min(mult)], max = max(mult), dropped_max = dropped[which.max(mult)],
              share_sig10 = mean(abs(mult / se) > 1.645)), by = .(type, spend, outcome, h)]
fwrite(los, file.path(OUT, "leave_one_out_summary.csv"))

options(width = 220)
spec[, cell := sprintf("%.2f (%.2f)%s", mult, se, fifelse(abs(t) > 1.96, "**", fifelse(abs(t) > 1.645, "*", "")))]
spec[, check := factor(check, unique(check))]
for (o in c("Y", "PINV")) { cat("\n===", ifelse(o == "Y", "GDP", "Private investment"), "multiplier; columns = spending type _ horizon\n")
  print(dcast(spec[outcome == o], check ~ factor(spend, env) + h, value.var = "cell")) }
cat("\nLeave-one-out range of the multiplier\n")
print(los[, .(type, spend, outcome, h, min = round(min, 2), dropped_min, max = round(max, 2), dropped_max, share_sig10 = round(share_sig10, 2))])
