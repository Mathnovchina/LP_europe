# Core functions for the panel local projections (R port of the Stata workflow).
# Estimator = Stata `xtscc y x i.time, fe lag(m)` (Hoechle 2007): within
# estimator with Driscoll-Kraay standard errors, Bartlett kernel, lag m,
# no small-sample correction.
suppressPackageStartupMessages({library(readxl); library(data.table)})

DATA_PATH <- "data/eurostat_green_panel_full.xlsx"

load_panel <- function(path = DATA_PATH) {
  d <- as.data.table(read_excel(path, sheet = "Sheet1", .name_repair = "minimal"))
  d <- d[, which(names(d) != "" & !grepl("^Unnamed|^\\.\\.\\.|^A[KL]$", names(d))), with = FALSE]
  d <- d[geo != "UK"]                      # as in the .do files
  d[, time := as.integer(time)]
  d[, long_int := long_rate_filled_estonia_full]
  setkey(d, geo, time)
  d[]
}

# Time-aware lag (k > 0) / lead (k < 0) within country; gaps give NA, as Stata L./F.
tlag <- function(d, v, k = 1) {
  key <- d[, .(geo, time = time + k, .v = get(v))]
  key[d[, .(geo, time)], on = .(geo, time), .v]
}

# Spending aggregates: tot = total, inv = investment, con = consumption (COFOG GF05)
SPEND <- c(tot = "G", inv = "GI", con = "GC")

build_vars <- function(d = load_panel(), H = 4) {
  d <- copy(d)
  d[, `:=`(G  = env_investment_const_2015 + env_consumption_const_2015,
           GI = env_investment_const_2015, GC = env_consumption_const_2015,
           peci = public_consumption_const_2015 + gfcf_public_const_2015)]
  lv <- c(gdp = "gdp_const_2015", peci = "peci", emp = "workers_thousands",
          hour = "hours_worked_thousands", prod = "value_added_per_1000_workers",
          pinv = "gfcf_private_const_2015", G = "G", GI = "GI", GC = "GC")
  for (x in names(lv)) {
    d[, paste0("l_", x) := log(get(lv[x]))]
    d[, paste0("L_l_", x) := tlag(d, paste0("l_", x))]
    d[, paste0("d_", x) := get(paste0("l_", x)) - get(paste0("L_l_", x))]
    d[, paste0("L_d_", x) := tlag(d, paste0("d_", x))]
    for (h in 0:H)   # LHS: f^h.x - l.x  (cumulative-type response, log points)
      d[, paste0("c_", x, h) := tlag(d, paste0("l_", x), -h) - get(paste0("L_l_", x))]
  }
  d[, L_long_int := tlag(d, "long_int")]
  # Ex-ante conversion factors, lagged one year:
  #  *_y : spending / GDP                 -> euro of GDP per euro of spending
  #  *_i : spending / private investment  -> euro of private inv. per euro
  #  *_e : spending / workers / 100       -> jobs per EUR 100,000 (spending in mn EUR, workers in thousands)
  for (g in SPEND) {
    d[, paste0("r_", g, "_y") := get(g) / gdp_const_2015]
    d[, paste0("r_", g, "_i") := get(g) / gfcf_private_const_2015]
    d[, paste0("r_", g, "_e") := get(g) / workers_thousands / 100]
    for (s in c("y", "i", "e"))
      d[, paste0("L_r_", g, "_", s) := tlag(d, paste0("r_", g, "_", s))]
  }
  # Income state: 1 = real GDP per capita below the yearly cross-country median
  d[, low := as.numeric(real_gdp_per_capita < median(real_gdp_per_capita, na.rm = TRUE)), by = time]
  d[]
}

# Fixed-effects regression with Driscoll-Kraay SEs.
xtscc <- function(d, y, x, m = 1, keep = x[1], time_fe = TRUE) {
  dd <- na.omit(d[, unique(c("geo", "time", y, x)), with = FALSE])
  X <- as.matrix(dd[, x, with = FALSE])
  if (time_fe) X <- cbind(X, model.matrix(~ factor(time), dd)[, -1, drop = FALSE])
  dm <- function(v) v - ave(v, dd$geo)
  Xw <- apply(X, 2, dm); yw <- dm(dd[[y]])
  q <- qr(Xw); Xw <- Xw[, q$pivot[seq_len(q$rank)], drop = FALSE]
  XtXi <- solve(crossprod(Xw))
  b <- drop(XtXi %*% crossprod(Xw, yw)); names(b) <- colnames(Xw)
  e <- drop(yw - Xw %*% b)
  ht <- rowsum(Xw * e, dd$time)            # h_t = sum_i x_it e_it
  Tn <- nrow(ht); S <- crossprod(ht)
  if (m > 0) for (j in 1:min(m, Tn - 1)) {
    G <- crossprod(ht[(j + 1):Tn, , drop = FALSE], ht[1:(Tn - j), , drop = FALSE])
    S <- S + (1 - j / (m + 1)) * (G + t(G))
  }
  V <- XtXi %*% S %*% XtXi
  se <- sqrt(diag(V)); names(se) <- names(b)
  data.table(term = keep, b = b[keep], se = se[keep], N = nrow(dd),
             countries = uniqueN(dd$geo), years = Tn)
}

lp <- function(d, lhs, x, m, keep = x[1], H = 4)
  rbindlist(lapply(0:H, function(h) cbind(h = h, xtscc(d, paste0(lhs, h), x, m, keep))))

# ---------------------------------------------------------------------------
# Variables for the new baseline: exact changes scaled by lagged GDP, cumulated.
IV_CTL <- list(
  G  = c("L_d_G",  "L_d_gdp", "L_d_peci", "L_long_int"),
  GI = c("L_d_GI", "L_d_gdp", "L_d_peci", "L_d_GC", "L_long_int"),
  GC = c("L_d_GI", "L_d_gdp", "L_d_peci", "L_d_GC", "L_long_int"),
  N  = c("L_d_N",  "L_d_gdp", "L_d_G", "L_long_int"),
  NI = c("L_d_NI", "L_d_gdp", "L_d_peci", "L_d_NC", "L_long_int"),
  NC = c("L_d_NI", "L_d_gdp", "L_d_peci", "L_d_NC", "L_long_int"))
IV_LAB <- c(G = "Environmental, total", GI = "Environmental, investment", GC = "Environmental, consumption",
            N = "Non-environmental, total", NI = "Non-environmental, investment", NC = "Non-environmental, consumption")

build_iv_vars <- function(H = 4) {
  d <- build_vars(H = H)
  d[, `:=`(NC = public_consumption_const_2015 - GC, NI = gfcf_public_const_2015 - GI)]
  d[, N := NC + NI]
  stopifnot(d[, all(NC > 0 & NI > 0, na.rm = TRUE)])
  d[, `:=`(Y = gdp_const_2015, PINV = gfcf_private_const_2015)]
  d[, L_Y := tlag(d, "Y")]
  for (x in c("NC", "NI", "N")) {
    d[, paste0("l_", x) := log(get(x))]
    d[, paste0("d_", x) := get(paste0("l_", x)) - tlag(d, paste0("l_", x))]
    d[, paste0("L_d_", x) := tlag(d, paste0("d_", x))]
  }
  for (x in c("Y", "PINV", "peci", "G", "GI", "GC", "N", "NI", "NC")) {
    d[, paste0("L_", x) := tlag(d, x)]
    acc <- 0
    for (h in 0:H) {
      acc <- acc + (tlag(d, x, -h) - d[[paste0("L_", x)]]) / d$L_Y
      d[, paste0("cum_", x, h) := acc]
    }
    d[, paste0("shock_", x) := (get(x) - get(paste0("L_", x))) / L_Y]
  }
  for (v in grep("^L_d_|^L_long_int$", names(d), value = TRUE))   # second lags
    d[, paste0("L2", substring(v, 2)) := tlag(d, v)]
  d[]
}

# Residualise on controls + country FE (+ year FE)
fe_resid <- function(dd, vars, w, time_fe = TRUE) {
  f <- if (time_fe) ~ factor(time) + factor(geo) else ~ factor(geo)
  W <- model.matrix(f, dd)
  if (length(w)) W <- cbind(W, as.matrix(dd[, w, with = FALSE]))
  q <- qr(W)
  lapply(setNames(vars, vars), function(v) qr.resid(q, dd[[v]]))
}

# One-step IV cumulative multiplier (Ramey & Zubairy 2018), panel version.
#   y ~ x (endogenous), instrument z, controls w, country (+ year) FE. Just-identified.
#   vce = "dk": Driscoll-Kraay (Bartlett, lag m); "cluster": clustered by country.
# F1 = first-stage robust F (t^2 of the instrument; Olea-Pflueger effective F with one instrument).
xtscc_iv <- function(d, y, x, z, w, m = 5, time_fe = TRUE, vce = "dk") {
  dd <- na.omit(d[, unique(c("geo", "time", y, x, z, w)), with = FALSE])
  r <- fe_resid(dd, c(y, x, z), w, time_fe); yt <- r[[y]]; xt <- r[[x]]; zt <- r[[z]]
  lrv <- function(score) {
    if (vce == "cluster") return(sum(rowsum(score, dd$geo)^2))
    ht <- as.numeric(rowsum(score, dd$time)); Tn <- length(ht); S <- sum(ht^2)
    if (m > 0) for (j in 1:min(m, Tn - 1)) S <- S + 2 * (1 - j / (m + 1)) * sum(ht[(j + 1):Tn] * ht[1:(Tn - j)])
    S
  }
  zx <- sum(zt * xt); beta <- sum(zt * yt) / zx
  se <- sqrt(lrv(zt * (yt - xt * beta))) / abs(zx)
  pi1 <- zx / sum(zt^2); se1 <- sqrt(lrv(zt * (xt - zt * pi1))) / sum(zt^2)
  data.table(mult = beta, se = se, F1 = (pi1 / se1)^2, N = nrow(dd), countries = uniqueN(dd$geo))
}

# General just-identified IV with k endogenous regressors x and k instruments z
# (state-dependent multipliers). Returns coefficients and covariance matrix.
iv_multi <- function(d, y, x, z, w, m = 5, vce = "dk") {
  dd <- na.omit(d[, unique(c("geo", "time", y, x, z, w)), with = FALSE])
  r <- fe_resid(dd, c(y, x, z), w); yt <- r[[y]]; X <- do.call(cbind, r[x]); Z <- do.call(cbind, r[z])
  lrv <- function(sc) {
    if (vce == "cluster") return(crossprod(rowsum(sc, dd$geo)))
    ht <- rowsum(sc, dd$time); Tn <- nrow(ht); S <- crossprod(ht)
    if (m > 0) for (j in 1:min(m, Tn - 1)) {
      G <- crossprod(ht[(j + 1):Tn, , drop = FALSE], ht[1:(Tn - j), , drop = FALSE]); S <- S + (1 - j / (m + 1)) * (G + t(G)) }
    S
  }
  ZXi <- solve(crossprod(Z, X)); b <- drop(ZXi %*% crossprod(Z, yt)); names(b) <- x
  V <- ZXi %*% lrv(Z * drop(yt - X %*% b)) %*% t(ZXi); dimnames(V) <- list(x, x)
  # first stage of each endogenous variable on all instruments: robust t^2 of its own instrument
  ZZi <- solve(crossprod(Z))
  F1 <- sapply(seq_along(x), function(k) { p <- drop(ZZi %*% crossprod(Z, X[, k]))
    Vp <- ZZi %*% lrv(Z * drop(X[, k] - Z %*% p)) %*% ZZi; p[k]^2 / Vp[k, k] })
  list(b = b, V = V, F1 = setNames(F1, x), N = nrow(dd))
}
