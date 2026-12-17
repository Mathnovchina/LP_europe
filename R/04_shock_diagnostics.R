# Batch 2a (revision plan B1, B2): what do the identified shocks look like, and are they predictable?
source("R/lp_functions.R"); suppressPackageStartupMessages(library(ggplot2))
d <- build_iv_vars(); OUT <- "output/diagnostics"; dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
env <- c("G", "GI", "GC")

# ---- B1. identified shock = change in spending / lagged GDP, net of controls and FE ----------
shocks <- rbindlist(lapply(env, function(g) {
  z <- paste0("shock_", g)
  dd <- na.omit(d[, c("geo", "time", z, g, paste0("L_", g), "L_Y", IV_CTL[[g]]), with = FALSE])
  dd[, resid := fe_resid(dd, z, IV_CTL[[g]])[[1]]]
  dd[, .(spend = g, geo, time, shock_pct_gdp = 100 * resid, raw_change_pct_gdp = 100 * get(z),
         growth_pct = 100 * (get(g) / get(paste0("L_", g)) - 1), level_pct_gdp_lag = 100 * get(paste0("L_", g)) / L_Y)]
}))
fwrite(shocks, file.path(OUT, "shock_series.csv"))
top <- shocks[, .SD[order(-shock_pct_gdp)][c(1:10, (.N - 9):.N)][, rank := c(paste0("+", 1:10), paste0("-", 10:1))], by = spend]
fwrite(top, file.path(OUT, "largest_shocks.csv"))
cat("\nLargest identified shocks (% of lagged GDP)\n")
for (g in env) { cat("\n", IV_LAB[g], "\n"); print(top[spend == g, .(rank, geo, time, shock = round(shock_pct_gdp, 3),
  raw = round(raw_change_pct_gdp, 3), growth_pct = round(growth_pct, 1), level = round(level_pct_gdp_lag, 2))]) }
cat("\nConcentration: share of shock variance from the 20 largest |shocks|, and by country (top 5)\n")
print(shocks[, .(sd = round(sd(shock_pct_gdp), 3), share_top20 = round(sum(sort(shock_pct_gdp^2, TRUE)[1:20]) / sum(shock_pct_gdp^2), 2),
                 kurtosis = round(mean(shock_pct_gdp^4) / mean(shock_pct_gdp^2)^2, 1), N = .N), by = spend])
print(shocks[, .(v = sum(shock_pct_gdp^2)), by = .(spend, geo)][, share := round(v / sum(v), 2), by = spend][order(spend, -share), head(.SD, 5), by = spend][, .(spend, geo, share)])

shocks[, label := factor(IV_LAB[spend], IV_LAB[env])]
p <- ggplot(shocks, aes(time, shock_pct_gdp)) + geom_hline(yintercept = 0, linewidth = .3) +
  geom_point(size = .7, alpha = .5, colour = "grey35") +
  geom_text(data = shocks[, .SD[order(-abs(shock_pct_gdp))][1:8], by = label], aes(label = geo), size = 2.6, vjust = -0.6, colour = "#1f4e9c") +
  facet_wrap(~label, scales = "free_y") +
  labs(x = NULL, y = "Identified shock (% of lagged GDP)",
       caption = "Change in spending over lagged GDP, net of lagged controls, country and year fixed effects. Labels: eight largest in absolute value.") +
  theme_minimal(base_size = 10) + theme(panel.grid.minor = element_blank(), plot.caption = element_text(hjust = 0))
ggsave("output/figures/shock_series.png", p, width = 10, height = 3.8, dpi = 200)

# ---- B2. predictability: do lagged variables outside the control set forecast the shock? -------
# Wald test of q extra lagged predictors, country + year FE and baseline controls partialled out.
wald <- function(dd, y, x, w, vce, m = 2) {
  r <- fe_resid(dd, c(y, x), w); yt <- r[[y]]; X <- do.call(cbind, r[x])
  XtXi <- solve(crossprod(X)); b <- drop(XtXi %*% crossprod(X, yt)); sc <- X * drop(yt - X %*% b)
  if (vce == "cluster") { S <- crossprod(rowsum(sc, dd$geo)); df2 <- uniqueN(dd$geo) - 1 } else {
    ht <- rowsum(sc, dd$time); Tn <- nrow(ht); S <- crossprod(ht); df2 <- Tn - 1
    for (j in 1:m) { G <- crossprod(ht[(j + 1):Tn, , drop = FALSE], ht[1:(Tn - j), , drop = FALSE]); S <- S + (1 - j / (m + 1)) * (G + t(G)) } }
  V <- XtXi %*% S %*% XtXi; W <- drop(t(b) %*% solve(V) %*% b); q <- length(b)
  list(F = W / q, p = pf(W / q, q, df2, lower.tail = FALSE), b = b, t = b / sqrt(diag(V)))
}
extra <- c("L2_d_gdp", "L_d_emp", "L_d_pinv", "L_d_prod", "L2_long_int")
pred <- rbindlist(lapply(env, function(g) {
  z <- paste0("shock_", g); own2 <- paste0("L2_d_", g); x <- c(extra, own2)
  dd <- na.omit(d[, unique(c("geo", "time", z, x, IV_CTL[[g]])), with = FALSE])
  rbindlist(lapply(c(dk = "dk", cluster = "cluster"), function(v) {
    a <- wald(dd, z, x, IV_CTL[[g]], v)
    r2 <- { r <- fe_resid(dd, c(z, x), IV_CTL[[g]]); summary(lm(r[[z]] ~ 0 + do.call(cbind, r[x])))$r.squared }
    data.table(spend = g, q = length(x), F = a$F, p = a$p, partial_R2 = r2, N = nrow(dd),
               max_abs_t = max(abs(a$t)), var_max_t = sub("^L2?_d?_?", "", names(which.max(abs(a$t)))))
  }), idcol = "vce")
}))
fwrite(pred, file.path(OUT, "predictability_tests.csv"))
cat("\nPredictability of the shock by lagged information outside the control set\n(extra: 2nd lag GDP growth, lagged employment / private investment / productivity growth, 2nd lag long rate, 2nd lag own spending growth)\n")
print(pred[, .(spend, vce, q, F = round(F, 2), p = round(p, 3), partial_R2 = round(partial_R2, 3), max_abs_t = round(max_abs_t, 2), var_max_t, N)])
