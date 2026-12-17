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
# One-step IV cumulative multiplier (Ramey & Zubairy 2018), panel version.
#   y ~ x (endogenous), instrument z, controls w, country + year FE,
#   Driscoll-Kraay s.e. (Bartlett, lag m). Just-identified.
# Returns the multiplier, its s.e., and the first-stage robust F (= t^2 of the
# instrument with DK s.e.; with one instrument this is the Olea-Pflueger effective F).
xtscc_iv <- function(d, y, x, z, w, m = 5) {
  dd <- na.omit(d[, unique(c("geo", "time", y, x, z, w)), with = FALSE])
  W <- cbind(as.matrix(dd[, w, with = FALSE]), model.matrix(~ factor(time) + factor(geo), dd)[, -1])
  q <- qr(cbind(1, W))
  res <- function(v) qr.resid(q, v)
  yt <- res(dd[[y]]); xt <- res(dd[[x]]); zt <- res(dd[[z]])
  dk <- function(score) {            # long-run variance of sum_i score_it
    ht <- as.numeric(rowsum(score, dd$time)); Tn <- length(ht); S <- sum(ht^2)
    for (j in 1:min(m, Tn - 1)) S <- S + 2 * (1 - j / (m + 1)) * sum(ht[(j + 1):Tn] * ht[1:(Tn - j)])
    S
  }
  zx <- sum(zt * xt); beta <- sum(zt * yt) / zx
  se <- sqrt(dk(zt * (yt - xt * beta))) / abs(zx)
  pi1 <- zx / sum(zt^2); se1 <- sqrt(dk(zt * (xt - zt * pi1))) / sum(zt^2)
  data.table(mult = beta, se = se, F1 = (pi1 / se1)^2, N = nrow(dd), countries = uniqueN(dd$geo))
}
