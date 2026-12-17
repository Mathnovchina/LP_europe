# Replicates new_dataset_linear_total.do (and consumption / investment variants)
source("R/lp_functions.R")
base <- c("L_dgov1_log", "L_dgdp_log", "L_dpeci_log", "L_long_int")
run_linear <- function(spend, H = 4) {
  d <- build_vars(load_panel(), spend, H)
  res <- list(
    green = lp(d, "cgov1_log",   "shock_raw", base, m = 1, H = H),
    gdp   = lp(d, "cgdp_log",    "shock_y",   base, m = 5, H = H),
    emp   = lp(d, "ctotemp_log", "shock_e",   c(base, "L_dtotemp_log"), m = 5, H = H),
    inv   = lp(d, "cinv_log",    "shock_i",   c(base, "L_dinv_log"), m = 5, H = H),
    prod  = lp(d, "cprod_log",   "shock_raw", c(base, "L_dprod_log"), m = 1, H = H))
  out <- rbindlist(res, idcol = "outcome")
  out[, spend := spend]
  G <- cumsum(res$green$b)
  out[outcome != "green", multiplier := cumsum(b) / G, by = outcome]
  out[]
}
all <- rbindlist(lapply(c("total", "consumption", "investment"), run_linear))
all[, t := b / se]
fwrite(all, "output/replication/linear_irf.csv")
print(all[, .(spend, outcome, h, b = round(b, 4), se = round(se, 4), t = round(t, 2),
              mult = round(multiplier, 3), N, groups, periods)], nrows = 200)
