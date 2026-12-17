# Core functions for the panel local projections.
# Replicates Stata: xtscc y shock controls i.time, fe lag(m)  (Hoechle 2007).
suppressPackageStartupMessages({library(readxl); library(data.table)})

load_panel <- function(path = "green/green/eurostat_green_panel_full.xlsx") {
  d <- as.data.table(read_excel(path, sheet = "Sheet1", .name_repair = "minimal"))
  d <- d[, which(names(d) != "" & !grepl("^Unnamed|^\\.\\.\\.", names(d))), with = FALSE]
  d <- d[geo != "UK"]
  d[, time := as.integer(time)]
  d[, long_int := long_rate_filled_estonia_full]
  setkey(d, geo, time)
  d
}

# time-aware lag / lead within country (Stata L. / F. with gaps -> NA)
tlag <- function(d, v, k = 1) {
  key <- d[, .(geo, time = time + k, .v = get(v))]
  key[d[, .(geo, time)], on = .(geo, time), .v]
}

# Build all model variables for a given spending aggregate
#   spend = "total" | "consumption" | "investment"
build_vars <- function(d, spend = "total", H = 4) {
  d <- copy(d)
  d[, green := switch(spend,
        total = env_investment_const_2015 + env_consumption_const_2015,
        consumption = env_consumption_const_2015,
        investment = env_investment_const_2015)]
  d[green <= 0, green := NA]
  d[, peci := public_consumption_const_2015 + gfcf_public_const_2015]
  d[, inv := gfcf_private_const_2015]
  d[, `:=`(gdp_log = log(gdp_const_2015), gov1_log = log(green), peci_log = log(peci),
           totemp_log = log(workers_thousands), hour_log = log(hours_worked_thousands),
           prod_log = log(value_added_per_1000_workers), inv_log = log(inv))]
  for (x in c("gdp", "gov1", "peci", "totemp", "hour", "prod", "inv")) {
    lv <- paste0(x, "_log")
    d[, paste0("L_", lv) := tlag(d, lv, 1)]
    d[, paste0("d", lv) := get(lv) - get(paste0("L_", lv))]
    d[, paste0("L_d", lv) := tlag(d, paste0("d", lv), 1)]
    for (h in 0:H)   # cumulative-type LHS: f^h.x - l.x
      d[, paste0("c", lv, h) := tlag(d, lv, -h) - get(paste0("L_", lv))]
  }
  d[, L_long_int := tlag(d, "long_int", 1)]
  # ex-ante scaling factors (lagged ratios)
  d[, g_y := green / gdp_const_2015];       d[, L_g_y := tlag(d, "g_y", 1)]
  d[, g_e := green / workers_thousands / 100]; d[, L_g_e := tlag(d, "g_e", 1)]
  d[, g_i := green / gfcf_private_const_2015]; d[, L_g_i := tlag(d, "g_i", 1)]
  d[, shock_raw := dgov1_log]
  d[, shock_y := dgov1_log * L_g_y]
  d[, shock_e := dgov1_log * L_g_e]
  d[, shock_i := dgov1_log * L_g_i]
  d[]
}

# Fixed-effects regression with Driscoll-Kraay SEs (Bartlett kernel, lag m)
# returns coefficients / SEs for the variables in `keep`
xtscc <- function(d, y, x, m = 1, time_fe = TRUE, keep = x[1]) {
  dd <- na.omit(d[, c("geo", "time", y, x), with = FALSE])
  X <- as.matrix(dd[, x, with = FALSE])
  if (time_fe) {
    Tm <- model.matrix(~ factor(time), dd)[, -1, drop = FALSE]
    X <- cbind(X, Tm)
  }
  # within transformation
  dm <- function(v) v - ave(v, dd$geo)
  Xw <- apply(X, 2, dm); yw <- dm(dd[[y]])
  qrX <- qr(Xw); ok <- qrX$pivot[seq_len(qrX$rank)]
  Xw <- Xw[, ok, drop = FALSE]
  XtXi <- solve(crossprod(Xw))
  b <- drop(XtXi %*% crossprod(Xw, yw))
  e <- drop(yw - Xw %*% b)
  # h_t = sum_i x_it e_it
  ht <- rowsum(Xw * e, dd$time)
  Tn <- nrow(ht)
  S <- crossprod(ht)
  if (m > 0) for (j in 1:min(m, Tn - 1)) {
    G <- crossprod(ht[(j + 1):Tn, , drop = FALSE], ht[1:(Tn - j), , drop = FALSE])
    S <- S + (1 - j / (m + 1)) * (G + t(G))
  }
  V <- XtXi %*% S %*% XtXi
  se <- sqrt(diag(V)); names(se) <- names(b) <- colnames(Xw)
  data.table(var = keep, b = b[keep], se = se[keep], N = nrow(dd),
             groups = uniqueN(dd$geo), periods = Tn)
}

# Run one LP block over horizons
lp <- function(d, lhs, shock, controls, m, H = 4, ...) {
  rbindlist(lapply(0:H, function(h)
    cbind(h = h, xtscc(d, paste0(lhs, h), c(shock, controls), m = m, keep = shock, ...))))
}
