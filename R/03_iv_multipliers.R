# New baseline (revision plan A1-A3, C1, B3):
#  A1  exact Hall / Barro-Redlick scaling: (X_{t+h} - X_{t-1}) / Y_{t-1}, no log approximation
#  A2  cumulative multipliers estimated in one step by IV, with Driscoll-Kraay s.e.
#  C1  same specification for non-environmental public spending
#  B3  response of total public spending to an environmental shock
source("R/lp_functions.R")
H <- 4; M <- 5
d <- build_vars(H = H)
d[, `:=`(NC = public_consumption_const_2015 - GC, NI = gfcf_public_const_2015 - GI)]
d[, N := NC + NI]
stopifnot(d[, all(NC > 0 & NI > 0, na.rm = TRUE)])
d[, `:=`(Y = gdp_const_2015, PINV = gfcf_private_const_2015)]
d[, L_Y := tlag(d, "Y")]
for (x in c("NC", "NI", "N")) {            # lagged growth controls for the comparators
  d[, tmp := log(get(x))]; d[, tmp2 := tmp - tlag(d, "tmp")]; d[, paste0("L_d_", x) := tlag(d, "tmp2")]
}
# exact scaled changes and their cumulative sums
for (x in c("Y", "PINV", "peci", "G", "GI", "GC", "N", "NI", "NC")) {
  d[, paste0("L_", x) := tlag(d, x)]
  acc <- 0
  for (h in 0:H) {
    acc <- acc + (tlag(d, x, -h) - d[[paste0("L_", x)]]) / d$L_Y
    d[, paste0("cum_", x, h) := acc]
  }
  d[, paste0("shock_", x) := (get(x) - get(paste0("L_", x))) / L_Y]
}
ctl <- list(
  G  = c("L_d_G",  "L_d_gdp", "L_d_peci", "L_long_int"),
  GI = c("L_d_GI", "L_d_gdp", "L_d_peci", "L_d_GC", "L_long_int"),
  GC = c("L_d_GI", "L_d_gdp", "L_d_peci", "L_d_GC", "L_long_int"),
  N  = c("L_d_N",  "L_d_gdp", "L_d_G", "L_long_int"),
  NI = c("L_d_NI", "L_d_gdp", "L_d_peci", "L_d_NC", "L_long_int"),
  NC = c("L_d_NI", "L_d_gdp", "L_d_peci", "L_d_NC", "L_long_int"))
lab <- c(G = "Environmental, total", GI = "Environmental, investment", GC = "Environmental, consumption",
         N = "Non-environmental, total", NI = "Non-environmental, investment", NC = "Non-environmental, consumption")
outcomes <- c(Y = "Y", Inv = "PINV", TotalPublic = "peci")
out <- rbindlist(lapply(names(ctl), function(g) {
  r <- rbindlist(lapply(outcomes, function(o)
    rbindlist(lapply(0:H, function(h) cbind(h = h,
      xtscc_iv(d, paste0("cum_", o, h), paste0("cum_", g, h), paste0("shock_", g), ctl[[g]], m = M))))),
    idcol = "outcome")
  r[, `:=`(spend = g, label = lab[g])]
}))
out[, `:=`(t = mult / se, lo90 = mult - 1.645 * se, hi90 = mult + 1.645 * se,
           lo95 = mult - 1.96 * se, hi95 = mult + 1.96 * se)]
# difference env vs non-env is not tested here (separate regressions); see revision plan
dir.create("output/baseline", showWarnings = FALSE, recursive = TRUE)
fwrite(out, "output/baseline/iv_cumulative_multipliers.csv")

options(width = 200)
fmt <- function(o) dcast(out[outcome == o], label ~ h, value.var = "cell")
out[, cell := sprintf("%.2f (%.2f)%s", mult, se, fifelse(abs(t) > 1.96, "**", fifelse(abs(t) > 1.645, "*", "")))]
out[, label := factor(label, levels = lab)]
cat("\nCumulative GDP multipliers, IV (s.e.); * 10%, ** 5%\n"); print(fmt("Y"))
cat("\nCumulative private-investment multipliers\n"); print(fmt("Inv"))
cat("\nCumulative total public spending (cons + GFCF) per euro of the spending item\n"); print(fmt("TotalPublic"))
cat("\nFirst-stage F (DK-robust), GDP equation\n"); print(dcast(out[outcome == "Y"], label ~ h, value.var = "F1")[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 1) else v)])
print(out[outcome == "Y" & h == 0, .(label, N, countries)])

# B3 / referee 1.3: multiplier per euro of TOTAL public spending, using the environmental
# shock as the instrument (Ramey-Zubairy logic when the shock moves other spending too)
tot <- rbindlist(lapply(c("G", "GI", "GC"), function(g) {
  r <- rbindlist(lapply(c(Y = "Y", Inv = "PINV"), function(o)
    rbindlist(lapply(0:H, function(h) cbind(h = h,
      xtscc_iv(d, paste0("cum_", o, h), paste0("cum_peci", h), paste0("shock_", g), ctl[[g]], m = M))))),
    idcol = "outcome")
  r[, `:=`(spend = g, label = lab[g])]
}))
tot[, t := mult / se]
fwrite(tot, "output/baseline/iv_multipliers_per_euro_total_public.csv")
tot[, cell := sprintf("%.2f (%.2f)%s", mult, se, fifelse(abs(t) > 1.96, "**", fifelse(abs(t) > 1.645, "*", "")))]
tot[, label := factor(label, levels = lab)]
cat("\nGDP multiplier per euro of TOTAL public spending, instrument = environmental shock\n"); print(dcast(tot[outcome == "Y"], label ~ h, value.var = "cell"))
cat("\nFirst-stage F\n"); print(dcast(tot[outcome == "Y"], label ~ h, value.var = "F1")[, lapply(.SD, function(v) if (is.numeric(v)) round(v, 1) else v)])

# figure
suppressPackageStartupMessages(library(ggplot2))
p <- ggplot(out[outcome %in% c("Y", "Inv")], aes(h, mult)) +
  geom_ribbon(aes(ymin = lo95, ymax = hi95), fill = "grey87") +
  geom_ribbon(aes(ymin = mult - se, ymax = mult + se), fill = "grey68") +
  geom_hline(yintercept = 0, linewidth = .3) + geom_line(colour = "#1f4e9c", linewidth = .8) +
  facet_grid(factor(outcome, c("Y", "Inv"), c("GDP", "Private investment")) ~ label, scales = "free_y",
             labeller = label_wrap_gen(16)) +
  labs(x = "Years after shock", y = "Cumulative multiplier (EUR per EUR)",
       caption = "One-step IV estimates, exact lagged-GDP scaling. Dark band 68%, light band 95%, Driscoll-Kraay s.e. (lag 5).") +
  theme_minimal(base_size = 9) + theme(panel.grid.minor = element_blank(), plot.caption = element_text(hjust = 0))
ggsave("output/figures/iv_multipliers.png", p, width = 11, height = 5, dpi = 200)
