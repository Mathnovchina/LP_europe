# IRF figures from output/replication/irf_all.csv (run 01_replicate_submitted.R first).
suppressPackageStartupMessages({library(data.table); library(ggplot2)})
r <- fread("output/replication/irf_all.csv")
dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
lab <- c(green = "Environmental spending (log points)", Y = "GDP (EUR per EUR)",
         Inv = "Private investment (EUR per EUR)", Emp = "Employment (jobs per EUR 100,000)",
         Prod = "Labour productivity (elasticity)")
r[, panel := factor(lab[outcome], levels = lab)]
nm <- c(G = "total environmental spending", GI = "environmental investment", GC = "environmental consumption")
for (g in names(nm)) {
  x <- r[variant == "corrected" & group == "all" & spend == g]
  p <- ggplot(x, aes(h, b)) +
    geom_ribbon(aes(ymin = b - 1.96 * se, ymax = b + 1.96 * se), fill = "grey85") +
    geom_ribbon(aes(ymin = b - se, ymax = b + se), fill = "grey65") +
    geom_hline(yintercept = 0, linewidth = .3) + geom_line(colour = "#1f4e9c", linewidth = .9) +
    facet_wrap(~panel, scales = "free_y", ncol = 3) +
    labs(x = "Years after shock", y = NULL, title = paste("Response to a shock in", nm[g]),
         caption = "Horizon-by-horizon LP coefficients. Dark band: +/-1 s.e. (68%); light band: +/-1.96 s.e. (95%). Driscoll-Kraay s.e.") +
    theme_minimal(base_size = 10) + theme(panel.grid.minor = element_blank(), plot.caption = element_text(hjust = 0))
  ggsave(sprintf("output/figures/irf_linear_%s.png", g), p, width = 9, height = 5.5, dpi = 200)
}
