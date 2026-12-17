# Replicates Tables 4-9 of the submitted manuscript (OEP-D-26-00488) in R.
# variant "submitted": specification exactly as coded in the Stata .do files,
#                      including the scaling slip in the GC -> GDP regression.
# variant "corrected": identical, but the GC shock is scaled by its own GDP share.
source("R/lp_functions.R")
d <- build_vars()
OUT <- "output/replication"; dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

controls <- function(g) if (g == "G") c("L_d_G", "L_d_gdp", "L_d_peci", "L_long_int") else
  c("L_d_GI", "L_d_gdp", "L_d_peci", "L_d_GC", "L_long_int")

specs <- function(g, variant) {
  gy <- if (variant == "submitted" && g == "GC") "GI" else g
  list(green = list(lhs = paste0("c_", g), scale = NULL, extra = NULL, m = 1),
       Y    = list(lhs = "c_gdp",  scale = paste0("L_r_", gy, "_y"), extra = NULL, m = 5),
       Inv  = list(lhs = "c_pinv", scale = paste0("L_r_", g, "_i"), extra = "L_d_pinv", m = 5),
       Emp  = list(lhs = "c_emp",  scale = paste0("L_r_", g, "_e"), extra = "L_d_emp", m = 5),
       Prod = list(lhs = "c_prod", scale = NULL, extra = "L_d_prod", m = 1))
}

run_linear <- function(d, g, variant) {
  rbindlist(lapply(specs(g, variant), function(s) {
    dd <- copy(d); dd[, shock := get(paste0("d_", g)) * (if (is.null(s$scale)) 1 else get(s$scale))]
    lp(dd, s$lhs, c("shock", controls(g), s$extra), s$m)
  }), idcol = "outcome")[, `:=`(spend = g, group = "all")]
}

run_nonlinear <- function(d, g, variant) {
  rbindlist(lapply(specs(g, variant), function(s) {
    dd <- copy(d); sh <- dd[[paste0("d_", g)]] * (if (is.null(s$scale)) 1 else dd[[s$scale]])
    dd[, `:=`(high = sh * (1 - low), lowinc = sh * low)]
    cs <- c(controls(g), s$extra)
    for (v in cs) { dd[, paste0("lo_", v) := low * get(v)]; dd[, paste0("hi_", v) := (1 - low) * get(v)] }
    lp(dd, s$lhs, c("high", "lowinc", paste0("lo_", cs), paste0("hi_", cs)), m = 1, keep = c("high", "lowinc"))
  }), idcol = "outcome")[, `:=`(spend = g, group = fifelse(term == "high", "high", "low"))]
}

add_mult <- function(r) {
  r[, multiplier := cumsum(b), by = .(spend, group, outcome)]
  g <- r[outcome == "green", .(spend, group, h, G = multiplier)]
  r <- g[r, on = .(spend, group, h)]
  r[, multiplier := fifelse(outcome == "green", NA_real_, multiplier / G)][, G := NULL]
  r[, t := b / se][]
}

res <- rbindlist(lapply(c("submitted", "corrected"), function(v)
  rbindlist(lapply(SPEND, function(g) rbind(add_mult(run_linear(d, g, v)), add_mult(run_nonlinear(d, g, v)))))
  [, variant := v]))
excov <- rbindlist(lapply(SPEND, function(g) add_mult(run_linear(d[time <= 2019], g, "submitted"))))[, variant := "submitted_ex2020_22"]
res <- rbind(res, excov)
fwrite(res, file.path(OUT, "irf_all.csv"))

# ---- comparison with the numbers printed in the submitted PDF -------------
P <- function(...) c(...)
paper <- list(
 "G.all"  = list(Y=P(2.35,3.04,3.57,3.51,3.02), Inv=P(1.45,1.79,1.98,1.74,1.33), Emp=P(4.05,6.49,7.43,7.61,7.20), Prod=P(.015,.022,.037,.047,.050)),
 "GI.all" = list(Y=P(1.83,1.77,1.97,2.10,1.88), Inv=P(1.11,1.13,0.94,0.80,0.55), Emp=P(1.55,2.55,2.61,2.47,1.89), Prod=P(.005,.008,.013,.018,.020)),
 "GC.all" = list(Y=P(4.38,7.36,9.91,9.73,9.43), Inv=P(0.15,1.33,2.99,2.72,2.18), Emp=P(4.70,8.36,10.11,10.02,10.71), Prod=P(.013,.020,.034,.040,.043)),
 "G.low"  = list(Y=P(2.16,2.79,3.44,3.54,3.16), Inv=P(1.26,1.60,1.74,1.50,1.17), Emp=P(3.46,6.01,6.63,6.52,5.52), Prod=P(.023,.032,.043,.052,.057)),
 "G.high" = list(Y=P(3.95,5.91,6.27,5.78,4.88), Inv=P(3.76,4.56,5.74,5.86,5.23), Emp=P(3.94,6.18,7.41,8.03,8.47), Prod=P(-.017,-.006,.016,.033,.035)),
 "GI.low" = list(Y=P(1.74,1.70,1.95,2.10,2.01), Inv=P(1.00,1.03,0.88,0.75,0.57), Emp=P(0.55,1.85,1.87,1.36,0.35), Prod=P(.009,.012,.017,.024,.027)),
 "GI.high"= list(Y=P(2.55,3.76,4.18,4.33,3.25), Inv=P(2.52,2.63,2.53,2.26,1.71), Emp=P(1.84,2.51,2.68,3.17,3.28), Prod=P(-.007,-.004,.004,.009,.007)),
 "GC.low" = list(Y=P(0.77,1.69,2.40,2.23,1.67), Inv=P(0.39,1.46,2.73,2.36,2.08), Emp=P(6.23,8.34,9.20,9.51,8.10), Prod=P(.013,.024,.036,.042,.050)),
 "GC.high"= list(Y=P(4.35,5.64,5.11,2.66,4.37), Inv=P(-0.06,2.85,8.11,10.23,10.49), Emp=P(3.68,7.68,9.65,9.39,12.11), Prod=P(.003,.004,.018,.023,.022)))
pp <- rbindlist(lapply(names(paper), function(k) rbindlist(lapply(names(paper[[k]]), function(o)
  data.table(spend = sub("\\..*", "", k), group = sub(".*\\.", "", k), outcome = o, h = 0:4, paper = paper[[k]][[o]])))))
cmp <- merge(pp, dcast(res[outcome != "green" & variant != "submitted_ex2020_22"], spend + group + outcome + h ~ variant, value.var = "multiplier"),
             by = c("spend", "group", "outcome", "h"))
cmp[, match := abs(submitted - paper) < fifelse(outcome == "Prod", 0.0011, 0.011)]
fwrite(cmp, file.path(OUT, "comparison_with_submitted_paper.csv"))
w <- cmp[, .(paper = paste(format(paper, nsmall = 2), collapse = " "),
             R_submitted = paste(round(submitted, fifelse(outcome[1] == "Prod", 3, 2)), collapse = " "),
             R_corrected = paste(round(corrected, fifelse(outcome[1] == "Prod", 3, 2)), collapse = " "),
             n_match = sum(match)), by = .(spend, group, outcome)]
options(width = 250); print(w)
cat("\nCells matching the paper:", sum(cmp$match), "of", nrow(cmp), "\n")
