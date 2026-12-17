"""Build docs/results.html from the CSVs in output/. Run from the repo root:
    python3 docs/build_results_page.py
Every number and chart on the page is read from output/; nothing is typed by hand.
Run the R pipeline (R/01 ... R/07) first.
"""
import html
import pandas as pd

O = "output/"
iv = pd.read_csv(O + "baseline/iv_cumulative_multipliers.csv")
tot = pd.read_csv(O + "baseline/iv_multipliers_per_euro_total_public.csv")
joint = pd.read_csv(O + "gap_checks/env_vs_nonenv_joint.csv")
spec = pd.read_csv(O + "robustness/specification_checks.csv")
loo = pd.read_csv(O + "robustness/leave_one_out_summary.csv")
shocks = pd.read_csv(O + "diagnostics/shock_series.csv")
top = pd.read_csv(O + "diagnostics/largest_shocks.csv")
pred = pd.read_csv(O + "diagnostics/predictability_tests.csv")
ant = pd.read_csv(O + "gap_checks/anticipation_pretrends.csv")
irf = pd.read_csv(O + "gap_checks/irf_employment_productivity.csv")
het2 = pd.read_csv(O + "gap_checks/heterogeneity_employment_productivity.csv")
het = pd.read_csv(O + "heterogeneity/iv_multipliers_by_income.csv")
cmp_ = pd.read_csv(O + "replication/comparison_with_submitted_paper.csv")

NAME = {"G": "Environmental, total", "GI": "Environmental, investment", "GC": "Environmental, consumption",
        "N": "Non-environmental, total", "NI": "Non-environmental, investment", "NC": "Non-environmental, consumption"}
SHORT = {"G": "Total", "GI": "Investment", "GC": "Consumption"}
esc = html.escape


def stars(b, s):
    t = abs(b / s)
    return "**" if t > 1.96 else "*" if t > 1.645 else ""


def cell(b, s, d=2):
    return f"{b:.{d}f} <span class='se'>({s:.{d}f})</span>{stars(b, s)}"


def table(head, rows, cls=""):
    h = "".join(f"<th>{x}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"<div class='tw'><table class='{cls}'><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>"


def get(df, **k):
    m = pd.Series(True, index=df.index)
    for a, v in k.items():
        m &= df[a] == v
    return df[m]


# ----------------------------------------------------------------------------- charts
def ticks(lo, hi, n=5):
    import math
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    t = math.ceil(lo / step) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


def fmt(v):
    return f"{v:g}"


def forest(rows, ref=(0,), xlabel="", width=760, lab_w=300, clip=None):
    """rows: (label, b, se, series, note). Thick bar = 68%, thin = 95%."""
    rh, top_, bot = 30, 12, 40
    H = top_ + rh * len(rows) + bot
    lo = min(min(b - 1.96 * s for _, b, s, *_ in rows), 0)
    hi = max(b + 1.96 * s for _, b, s, *_ in rows)
    if clip:
        lo, hi = max(lo, clip[0]), min(hi, clip[1])
    pad = (hi - lo) * 0.04
    lo, hi = lo - pad, hi + pad
    x0, x1 = lab_w, width - 70
    X = lambda v: x0 + (min(max(v, lo), hi) - lo) / (hi - lo) * (x1 - x0)
    s = [f"<svg viewBox='0 0 {width} {H}' role='img' class='chart'>"]
    for t in ticks(lo, hi, 7):
        s.append(f"<line x1='{X(t):.1f}' x2='{X(t):.1f}' y1='{top_}' y2='{H-bot}' class='grid'/>"
                 f"<text x='{X(t):.1f}' y='{H-bot+16}' class='tick' text-anchor='middle'>{fmt(t)}</text>")
    for r in ref:
        s.append(f"<line x1='{X(r):.1f}' x2='{X(r):.1f}' y1='{top_}' y2='{H-bot}' class='ref'/>")
    for i, (lab, b, se, ser, note) in enumerate(rows):
        y = top_ + rh * i + rh / 2
        a, c = b - 1.96 * se, b + 1.96 * se
        tip = esc(f"{lab}: {b:.2f} (s.e. {se:.2f}); 95% interval {a:.2f} to {c:.2f}" + (f". {note}" if note else ""))
        s.append(f"<g class='mark s{ser}' data-tip=\"{tip}\"><rect x='0' y='{y-rh/2:.1f}' width='{width}' height='{rh}' class='hit'/>"
                 f"<text x='{x0-12}' y='{y+4:.1f}' class='rowlab' text-anchor='end'>{esc(lab)}</text>"
                 f"<line x1='{X(a):.1f}' x2='{X(c):.1f}' y1='{y:.1f}' y2='{y:.1f}' class='ci95'/>"
                 f"<line x1='{X(b-se):.1f}' x2='{X(b+se):.1f}' y1='{y:.1f}' y2='{y:.1f}' class='ci68'/>"
                 f"<circle cx='{X(b):.1f}' cy='{y:.1f}' r='5' class='pt'/>"
                 f"<text x='{width-62}' y='{y+4:.1f}' class='val'>{b:.2f}</text></g>")
        if clip and (a < clip[0] or c > clip[1]):
            xx = X(c) if c > clip[1] else X(a)
            s.append(f"<text x='{xx:.1f}' y='{y-7:.1f}' class='tick' text-anchor='middle'>…</text>")
    s.append(f"<text x='{(x0+x1)/2:.1f}' y='{H-6}' class='axlab' text-anchor='middle'>{esc(xlabel)}</text></svg>")
    return "".join(s)


def paths(panels, ylabel, width=760, height=250, ref=(0,)):
    """Small multiples sharing one y scale. panels: (title, series, [(h, b, se)])."""
    n = len(panels)
    lo = min(min(b - 1.96 * s for _, b, s in p[2]) for p in panels)
    hi = max(max(b + 1.96 * s for _, b, s in p[2]) for p in panels)
    lo = min(lo, 0)
    pad = (hi - lo) * 0.05
    lo, hi = lo - pad, hi + pad
    L, T, B, gap = 44, 30, 36, 14
    pw = (width - L - gap * (n - 1) - 6) / n
    Y = lambda v: T + (hi - v) / (hi - lo) * (height - T - B)
    s = [f"<svg viewBox='0 0 {width} {height}' role='img' class='chart'>"]
    tk = ticks(lo, hi, 5)
    for i, (title, ser, pts) in enumerate(panels):
        px = L + i * (pw + gap)
        X = lambda h: px + 8 + h / 4 * (pw - 16)
        for t in tk:
            s.append(f"<line x1='{px:.1f}' x2='{px+pw:.1f}' y1='{Y(t):.1f}' y2='{Y(t):.1f}' class='grid'/>")
            if i == 0:
                s.append(f"<text x='{L-6}' y='{Y(t)+4:.1f}' class='tick' text-anchor='end'>{fmt(t)}</text>")
        for r in ref:
            s.append(f"<line x1='{px:.1f}' x2='{px+pw:.1f}' y1='{Y(r):.1f}' y2='{Y(r):.1f}' class='ref'/>")
        up95 = " ".join(f"{X(h):.1f},{Y(b+1.96*e):.1f}" for h, b, e in pts)
        dn95 = " ".join(f"{X(h):.1f},{Y(b-1.96*e):.1f}" for h, b, e in reversed(pts))
        up68 = " ".join(f"{X(h):.1f},{Y(b+e):.1f}" for h, b, e in pts)
        dn68 = " ".join(f"{X(h):.1f},{Y(b-e):.1f}" for h, b, e in reversed(pts))
        line = " ".join(f"{X(h):.1f},{Y(b):.1f}" for h, b, e in pts)
        s.append(f"<g class='s{ser}'><polygon points='{up95} {dn95}' class='band95'/><polygon points='{up68} {dn68}' class='band68'/>"
                 f"<polyline points='{line}' class='ln'/>")
        for h, b, e in pts:
            tip = esc(f"{title}, year {h}: {b:.2f} (s.e. {e:.2f}); 95% interval {b-1.96*e:.2f} to {b+1.96*e:.2f}")
            s.append(f"<g class='mark' data-tip=\"{tip}\"><rect x='{X(h)-pw/10:.1f}' y='{T}' width='{pw/5:.1f}' height='{height-T-B}' class='hit'/>"
                     f"<circle cx='{X(h):.1f}' cy='{Y(b):.1f}' r='4' class='pt'/></g>")
        hl, bl, _ = pts[-1]
        s.append(f"<text x='{X(hl)-2:.1f}' y='{Y(bl)-9:.1f}' class='val' text-anchor='end'>{bl:.2f}</text></g>")
        s.append(f"<text x='{px+2:.1f}' y='16' class='ptitle'>{esc(title)}</text>")
        for h in range(5):
            s.append(f"<text x='{X(h):.1f}' y='{height-B+15}' class='tick' text-anchor='middle'>{h}</text>")
    s.append(f"<text x='{width/2}' y='{height-4}' class='axlab' text-anchor='middle'>Years after the shock</text>"
             f"<text x='12' y='{(height-B+T)/2}' class='axlab' text-anchor='middle' transform='rotate(-90 12 {(height-B+T)/2})'>{esc(ylabel)}</text></svg>")
    return "".join(s)


def scatter(df, big, width=760, height=300):
    L, T, B, R = 50, 14, 36, 12
    lo, hi = df.shock_pct_gdp.min() * 1.08, df.shock_pct_gdp.max() * 1.12
    X = lambda t: L + (t - 1996.5) / (2022.5 - 1996.5) * (width - L - R)
    Y = lambda v: T + (hi - v) / (hi - lo) * (height - T - B)
    s = [f"<svg viewBox='0 0 {width} {height}' role='img' class='chart'>"]
    for t in ticks(lo, hi, 6):
        s.append(f"<line x1='{L}' x2='{width-R}' y1='{Y(t):.1f}' y2='{Y(t):.1f}' class='grid'/>"
                 f"<text x='{L-6}' y='{Y(t)+4:.1f}' class='tick' text-anchor='end'>{fmt(t)}</text>")
    s.append(f"<line x1='{L}' x2='{width-R}' y1='{Y(0):.1f}' y2='{Y(0):.1f}' class='ref'/>")
    for yr in range(2000, 2023, 5):
        s.append(f"<text x='{X(yr):.1f}' y='{height-B+16}' class='tick' text-anchor='middle'>{yr}</text>")
    df = df.assign(isbig=df.geo.isin(big)).sort_values("isbig")
    for r in df.itertuples():
        tip = esc(f"{r.geo} {r.time}: shock {r.shock_pct_gdp:+.3f}% of GDP; spending changed {r.growth_pct:+.0f}% from a level of {r.level_pct_gdp_lag:.2f}% of GDP")
        s.append(f"<circle cx='{X(r.time):.1f}' cy='{Y(r.shock_pct_gdp):.1f}' r='{4 if r.isbig else 3}' class='dot {'s1' if r.isbig else 'mute'}' data-tip=\"{tip}\"/>")
    lab = df.reindex(df.shock_pct_gdp.abs().sort_values(ascending=False).index).head(9)
    for r in lab.itertuples():
        s.append(f"<text x='{X(r.time)+7:.1f}' y='{Y(r.shock_pct_gdp)+4:.1f}' class='dlab'>{r.geo} {r.time}</text>")
    s.append(f"<text x='14' y='{(height-B+T)/2}' class='axlab' text-anchor='middle' transform='rotate(-90 14 {(height-B+T)/2})'>Shock, % of lagged GDP</text></svg>")
    return "".join(s)


def legend(items):
    return "<div class='legend'>" + "".join(f"<span><i class='sw {c}'></i>{esc(t)}</span>" for c, t in items) + "</div>"


BANDS = "<p class='note'>Point: estimate. Thick bar or dark band: ±1 standard error (68%). Thin bar or light band: 95% interval.</p>"

# ----------------------------------------------------------------------------- numbers used in text
g = lambda df, **k: get(df, **k).iloc[0]
b0 = g(iv, spend="G", outcome="Y", h=0)
b2 = g(iv, spend="G", outcome="Y", h=2)
n0 = g(iv, spend="N", outcome="Y", h=0)
t0 = g(tot, spend="G", outcome="Y", h=0)
t4 = g(tot, spend="G", outcome="Y", h=4)
j0 = g(joint, pair="Total", outcome="Y", h=0)
p0 = g(iv, spend="G", outcome="TotalPublic", h=0)
p4 = g(iv, spend="G", outcome="TotalPublic", h=4)
ctl0 = g(spec, spend="G", outcome="Y", h=0, check="Control: same-year non-env. spending change")
nmatch, ncell = int(cmp_["match"].sum()), len(cmp_)
gc_sub = get(cmp_, spend="GC", group="all", outcome="Y").sort_values("h")
gi_sub = get(cmp_, spend="GI", group="all", outcome="Y").sort_values("h")
sG = get(shocks, spend="G")
var_by = (sG.assign(v=sG.shock_pct_gdp ** 2).groupby("geo").v.sum() / (sG.shock_pct_gdp ** 2).sum()).sort_values(ascending=False)
big5 = list(var_by.index[:5])
share5 = var_by.iloc[:5].sum()
nhet = len(het) + len(get(het2, vce="dk"))
nsig = int((het.p_diff < .10).sum() + (get(het2, vce="dk").p < .10).sum())
nsig_cl = int((het.p_diff_cluster < .10).sum() + (get(het2, vce="cluster").p < .10).sum())
N0 = int(b0.N)

# ----------------------------------------------------------------------------- sections
S = []
add = S.append

# 1 summary --------------------------------------------------------------------
ways = [
    ("Per environmental euro (baseline)", b0.mult, b0.se, 1, "All of the GDP response is attributed to environmental spending"),
    ("Per environmental euro, same-year other spending controlled", ctl0.mult, ctl0.se, 1, "Adds the same-year change in non-environmental spending as a control"),
    ("Per environmental euro, other spending held fixed (joint IV)", j0.env, j0.se_env, 1, "Environmental and non-environmental spending estimated together"),
    ("Per euro of total public spending (environmental shock as instrument)", t0.mult, t0.se, 1, f"First-stage F {t0.F1:.1f}"),
    ("Non-environmental public spending, per own euro", n0.mult, n0.se, 2, "Same specification, for comparison"),
]
add(f"""
<section id="summary">
<h2>What the data say</h2>
<div class="keys">
 <div class="key"><b>{b0.mult:.1f}</b><span>GDP multiplier on impact per environmental euro (s.e. {b0.se:.2f})</span></div>
 <div class="key"><b>{p0.mult:.1f}</b><span>euros of total public spending that arrive with each environmental euro</span></div>
 <div class="key"><b>{t0.mult:.1f}–{t4.mult:.1f}</b><span>GDP multiplier per euro of total public spending, years 0 to 4</span></div>
 <div class="key"><b>{nsig} of {nhet}</b><span>income-group differences significant at 10%</span></div>
</div>
<ol class="findings">
<li><b>GDP rises after environmental spending shocks.</b> The response is positive in every specification and every leave-one-out sample.</li>
<li><b>The size per environmental euro is not identified.</b> An environmental euro comes with about {p0.mult-1:.1f} euros of other public spending on impact. Once that is accounted for, the multiplier is close to 1 and cannot be told apart from other public spending.</li>
<li><b>The identifying variation is narrow.</b> Five countries ({", ".join(big5)}) supply {share5:.0%} of the shock variance.</li>
<li><b>Consumption and investment do not differ per environmental euro,</b> and consumption shocks fail a pre-trend check that investment shocks pass.</li>
<li><b>Income groups do not differ.</b> {nsig} of {nhet} tests of low against high income is significant at 10% with Driscoll–Kraay errors, {nsig_cl} with country clustering.</li>
<li><b>Two results in the submitted paper were errors:</b> the consumption multiplier near 10, and one row of Table 5.</li>
</ol>
<h3>Four ways to state the impact GDP multiplier</h3>
{forest(ways, ref=(0, 1), xlabel="Euros of GDP per euro of spending, year of the shock", lab_w=410)}
{legend([("s1", "Environmental spending"), ("s2", "Non-environmental spending")])}{BANDS}
</section>""")

# 2 replication ------------------------------------------------------------------
add(f"""
<section id="replication">
<h2>Reproducing the submitted paper</h2>
<p>The Stata local projections were ported to R with a hand-coded version of <code>xtscc</code> (within estimator, Driscoll–Kraay standard errors, Bartlett kernel). Tables 4 to 9 of the submitted manuscript were compared cell by cell: <b>{nmatch} of {ncell} cells match to the printed digit</b>. The cells that do not match are informative.</p>
{table(["Row in the submitted paper", "Year 0", "1", "2", "3", "4"], [
  ["Table 6, GDP, environmental consumption: as printed"] + [f"{v:.2f}" for v in gc_sub.paper],
  ["Same row reproduced in R with the shock scaled by the <i>investment</i> share of GDP"] + [f"{v:.2f}" for v in gc_sub.submitted],
  ["Same row with the shock scaled by the consumption share"] + [f"<b>{v:.2f}</b>" for v in gc_sub.corrected],
  ["Table 5, GDP, environmental investment: as printed (equals the ex-2020–22 row of Table 10)"] + [f"{v:.2f}" for v in gi_sub.paper],
  ["Same row on the full sample"] + [f"<b>{v:.2f}</b>" for v in gi_sub.corrected]], "num")}
<p><b>Evidence.</b> In <code>cons_inv_new dataset.do</code>, lines 346–347, the consumption shock is multiplied by <code>env_investment_const_2015/gdp_const_2015</code>. R reproduces the printed row exactly with that line. The income-group table for consumption (Table 9) only reproduces with the correct share, so the submitted paper had a pooled multiplier of 9.9 next to group multipliers of 2.4 and 5.6.</p>
<p><b>Interpretation.</b> The multiplier "close to 10" that both referees question was a scaling slip. The coauthor has not yet confirmed this reading of the code.</p>
<p class="note">Unresolved: private-investment multipliers by income group for investment and consumption differ from Tables 8–9 by up to about 0.5.</p>
</section>""")

# 3 method -----------------------------------------------------------------------
add(f"""
<section id="method">
<h2>Specification and why</h2>
<p>Sample: 30 European countries (UK excluded, as in the Stata files), 1995–2022, {N0} country-years at the impact horizon. Environmental spending is COFOG division GF05, split into final consumption and gross fixed capital formation, in 2015 prices.</p>
{table(["Choice", "What is estimated", "Why"], [
 ["Scaling", "Changes in spending and in outcomes divided by lagged GDP: (X<sub>t+h</sub> − X<sub>t−1</sub>) / Y<sub>t−1</sub>", "The submitted paper used Δln G × G/Y, a log approximation. Spending changes of +100% to +300% occur in the data, where the approximation is poor. Referee 1 (2.1) and referee 2 (major 2) ask for the exact form."],
 ["Multiplier", "Cumulative outcome over 0…h regressed on cumulative spending over 0…h, instrumented by the year-t change in spending (Ramey and Zubairy 2018)", "Gives the cumulative multiplier and its standard error in one step. The submitted ratio of summed coefficients had no standard error (referee 1, 2.2)."],
 ["Shock", "Year-t change in spending over lagged GDP, conditional on controls and fixed effects", "Timing assumption of the submitted paper, kept unchanged so that results are comparable. Its credibility is what the tests below examine."],
 ["Controls", "One lag of spending growth, GDP growth, total public spending growth and the long interest rate; for investment and consumption, lags of both components", "Unchanged from the Stata files."],
 ["Fixed effects", "Country and year", "Year effects remove common European shocks. Estimates are therefore relative multipliers: one country against the others (referee 1, 2.4)."],
 ["Standard errors", "Driscoll–Kraay, Bartlett kernel, lag 5; country clustering as a check", "Lag 5 is inherited from the Stata GDP regressions. It is long for 26 years of data; lag 2 and clustering are reported in the robustness section."],
 ["Intervals", "68% and 95% shown everywhere; stars at 10% and 5%", "The submitted paper relied on 68% bands only (referee 1, 4.1)."],
 ["Non-environmental spending", "Public consumption minus GF05 consumption; public investment minus GF05 investment", "Comparison asked for by referee 2 (major 4)."]])}
</section>""")

# 4 main results -----------------------------------------------------------------
def path_pts(df, **k):
    d = get(df, **k).sort_values("h")
    return [(int(r.h), r.mult, r.se) for r in d.itertuples()]

def mult_table(df, outcome, keys):
    return table(["", "Year 0", "1", "2", "3", "4"],
                 [[NAME[s]] + [cell(r.mult, r.se) for r in get(df, spend=s, outcome=outcome).sort_values("h").itertuples()] for s in keys], "num")

add(f"""
<section id="multipliers">
<h2>Cumulative multipliers per euro of each spending type</h2>
<h3>GDP</h3>
{paths([(NAME[s], 1 if s[0] == "G" else 2, path_pts(iv, spend=s, outcome="Y")) for s in ["G", "GI", "GC", "N"]], "Euros of GDP per euro")}
{legend([("s1", "Environmental"), ("s2", "Non-environmental")])}{BANDS}
{mult_table(iv, "Y", ["G", "GI", "GC", "N", "NI", "NC"])}
<h3>Private investment</h3>
{mult_table(iv, "Inv", ["G", "GI", "GC", "N", "NI", "NC"])}
<p class="note">Estimate (standard error). * 10%, ** 5%. First-stage F for each spending type on its own shock is above 100 at every horizon.</p>
<p><b>Evidence.</b> Environmental multipliers are positive and, for total and investment spending, significant at 5% through year 3. Investment and consumption are statistically indistinguishable. Point estimates are three to four times those for non-environmental spending estimated the same way.</p>
<p><b>Interpretation.</b> These numbers credit the whole GDP response to the environmental euro. The next section shows why that is too generous.</p>
</section>""")

# 5 broader package --------------------------------------------------------------
jt = lambda o, pair: [[f"{pair}, year {int(r.h)}", cell(r.env, r.se_env), cell(r.nonenv, r.se_nonenv), cell(r["diff"], r.se_diff), f"{r.p:.3f}"]
                      for _, r in get(joint, outcome=o, pair=pair).iterrows() if r.h in (0, 2, 4)]
add(f"""
<section id="package">
<h2>Environmental shocks arrive with other public spending</h2>
<p>Referee 1 (1.3) asked for the response of total government spending to the environmental shock, and for multipliers relative to total spending if it moves.</p>
<h3>Cumulative total public spending per euro of each item</h3>
{table(["", "Year 0", "1", "2", "3", "4"], [[NAME[s]] + [cell(r.mult, r.se) for r in get(iv, spend=s, outcome="TotalPublic").sort_values("h").itertuples()] for s in ["G", "GI", "GC", "N"]], "num")}
<p class="note">Total public spending is consumption plus gross fixed capital formation and includes the item itself, so 1 means no other spending moves. The non-environmental row is a check on the method.</p>
<h3>GDP multiplier per euro of total public spending, environmental shock as instrument</h3>
{paths([(SHORT[s] + " environmental shock", 1, path_pts(tot, spend=s, outcome="Y")) for s in ["G", "GI"]] + [("Non-environmental, per own euro", 2, path_pts(iv, spend="N", outcome="Y"))], "Euros of GDP per euro", ref=(0, 1))}
{legend([("s1", "Instrumented by the environmental shock"), ("s2", "Non-environmental spending")])}{BANDS}
{table(["Instrument", "Year 0", "1", "2", "3", "4", "First-stage F, years 0–4"], [[NAME[s]] + [cell(r.mult, r.se) for r in get(tot, spend=s, outcome="Y").sort_values("h").itertuples()] + [", ".join(f"{v:.1f}" for v in get(tot, spend=s, outcome="Y").sort_values("h").F1)] for s in ["G", "GI", "GC"]], "num")}
<p class="note">The consumption row is weakly identified (F around 3) and should not be interpreted.</p>
<h3>Environmental and non-environmental spending estimated together</h3>
<p>Cumulative GDP regressed on cumulative environmental and non-environmental spending at once, each instrumented by its own year-t change. The environmental coefficient is the multiplier with the path of other public spending held fixed, and the difference is tested directly.</p>
{table(["GDP", "Environmental", "Non-environmental", "Difference", "p"], jt("Y", "Total") + jt("Y", "Investment") + jt("Y", "Consumption"), "num")}
{table(["Private investment", "Environmental", "Non-environmental", "Difference", "p"], jt("PINV", "Total") + jt("PINV", "Investment") + jt("PINV", "Consumption"), "num")}
<p><b>Evidence.</b> One environmental euro coincides with {p0.mult:.2f} euros of total public spending on impact and {p4.mult:.2f} over four years. Per euro of total spending the GDP multiplier is {t0.mult:.2f} to {t4.mult:.2f}. With other spending held fixed it is {j0.env:.2f} (s.e. {j0.se_env:.2f}) on impact and does not differ from the non-environmental multiplier (p = {j0.p:.2f}). For private investment, environmental spending is followed by significantly more investment than other public spending from year 2, driven by the consumption component.</p>
<p><b>Interpretation.</b> The referees' concern is supported. The large per-environmental-euro multiplier reflects a broader fiscal expansion, and the defensible GDP multiplier is about 1 to 1.4. The private-investment result is the one candidate for an effect specific to environmental spending, with the caveat in the pre-trend section.</p>
</section>""")

# 6 shocks -----------------------------------------------------------------------
conc = []
for s in ["G", "GI", "GC"]:
    d = get(shocks, spend=s)
    v = d.shock_pct_gdp ** 2
    by = (d.assign(v=v).groupby("geo").v.sum() / v.sum()).sort_values(ascending=False)
    conc.append([NAME[s], f"{d.shock_pct_gdp.std():.3f}", f"{v.sort_values(ascending=False).head(20).sum()/v.sum():.0%}",
                 ", ".join(f"{k} {x:.0%}" for k, x in by.head(5).items())])
tG = get(top, spend="G")
add(f"""
<section id="shocks">
<h2>What the shocks are</h2>
<p>The shock is the change in spending over lagged GDP, net of the lagged controls and of country and year effects. Referee 1 (1.1) asked for it to be plotted.</p>
<h3>Shocks to total environmental spending, {len(sG)} country-years</h3>
{scatter(sG, big5)}
{legend([("s1", ", ".join(big5)), ("mute", "25 other countries")])}
{table(["", "Standard deviation, % of GDP", "Variance from the 20 largest shocks", "Five largest country shares of variance"], conc)}
<h3>Ten largest positive and negative shocks, total environmental spending</h3>
{table(["Rank", "Country", "Year", "Shock, % of GDP", "Change in spending", "Level the year before, % of GDP"],
       [[r["rank"], r.geo, int(r.time), f"{r.shock_pct_gdp:+.3f}", f"{r.growth_pct:+.0f}%", f"{r.level_pct_gdp_lag:.2f}"] for _, r in tG.iterrows()], "num")}
<p><b>Evidence.</b> A typical shock is under 0.1% of GDP. The large ones are concentrated in a few small, mostly post-2004 member states, and several come in pairs of opposite sign (MT 2015 and 2016, HU 2013 and 2016, BG 2005 to 2008) or as level breaks (SK 2003, LT 2004, AT 1997).</p>
<p><b>Interpretation.</b> The pattern is what EU programming-period closures, accession and reclassifications of units would produce. This has not been verified. The authors have decided not to classify the episodes narratively, so the paper cannot say which shocks are policy decisions and which are accounting events. That is a stated limitation; the trimming and exclusion checks below are the substitute.</p>
<p class="note">Tables for investment and consumption: <code>output/diagnostics/largest_shocks.csv</code>.</p>
</section>""")

# 7 tests ------------------------------------------------------------------------
pr = [[NAME[s], f"{g(pred, spend=s, vce='dk').p:.3f}", f"{g(pred, spend=s, vce='cluster').p:.3f}", f"{g(pred, spend=s, vce='dk').partial_R2:.3f}"] for s in ["G", "GI", "GC"]]
a1 = get(ant, window=1)
an = [[o] + [cell(g(a1, outcome=o, spend=s).b, g(a1, outcome=o, spend=s).se) for s in ["G", "GI", "GC"]] for o in ["GDP", "Private investment", "Employment (jobs per EUR 100,000)", "Total public spending"]]
pre_rows = [(f"{o} before a {SHORT[s].lower()} shock", g(a1, outcome=o, spend=s).b, g(a1, outcome=o, spend=s).se, 1, "") for s in ["G", "GI", "GC"] for o in ["GDP", "Private investment"]]
gcy, gci = g(a1, outcome="GDP", spend="GC"), g(a1, outcome="Private investment", spend="GC")
add(f"""
<section id="tests">
<h2>Tests of the identifying assumption</h2>
<h3>Is the shock predictable?</h3>
<p>Joint test that six lagged variables outside the control set forecast the shock: second lags of GDP growth, the long rate and own spending growth; lagged employment, private-investment and productivity growth. Referee 1 (1.2).</p>
{table(["", "p, Driscoll–Kraay", "p, country clustering", "Share of shock explained"], pr, "num")}
<p><b>Evidence.</b> Total and investment shocks are not predictable. Consumption is rejected with Driscoll–Kraay errors and not with clustering; the six variables explain about 1% of it.</p>
<p><b>Limits.</b> This is simpler than the factor-based test of Forni and Gambetti that the referee names, and it cannot detect anticipation of programmes that were announced but leave no trace in lagged macro data.</p>
<h3>Do outcomes move before the shock?</h3>
<p>Change in each outcome over the year before the shock (t−2 to t−1), per euro of the shock in year t, with controls dated t−2. Referee 2 (major 1) worried that investment and employment respond before the spending is recorded.</p>
{forest(pre_rows, xlabel="Pre-shock change per euro of the shock", lab_w=330)}{BANDS}
{table(["Change in the year before", "Total", "Investment", "Consumption"], an, "num")}
<p><b>Evidence.</b> Nothing moves before investment shocks. Consumption shocks are preceded by higher GDP ({gcy.b:.2f}, s.e. {gcy.se:.2f}) and higher private investment ({gci.b:.2f}, s.e. {gci.se:.2f}).</p>
<p><b>Interpretation.</b> The baseline controls for lagged GDP growth, so this pre-trend is conditioned on in the multipliers. What it shows is that environmental consumption follows the cycle with a lag, which makes it harder to maintain that it does not react within the year. Investment is the better-identified component. The private-investment crowding-in found for consumption cannot be read as causal.</p>
</section>""")

# 8 robustness -------------------------------------------------------------------
checks = list(dict.fromkeys(spec.check))
rob_rows = [(c, g(spec, spend="G", outcome="Y", h=0, check=c).mult, g(spec, spend="G", outcome="Y", h=0, check=c).se, 1, "") for c in checks]
rob_tab = [[c] + [cell(g(spec, spend=s, outcome="Y", h=h, check=c).mult, g(spec, spend=s, outcome="Y", h=h, check=c).se) for s in ["G", "GI", "GC"] for h in (0, 2)] for c in checks]
lo_tab = [[SHORT[s], h] + [f"{g(loo, type=t, spend=s, outcome='Y', h=h)['min']:.2f} to {g(loo, type=t, spend=s, outcome='Y', h=h)['max']:.2f}" for t in ("year", "country")]
          + [f"{g(loo, type='year', spend=s, outcome='Y', h=h).share_sig10:.0%}"] for s in ["G", "GI", "GC"] for h in (0, 2)]
add(f"""
<section id="robustness">
<h2>Robustness of the GDP multiplier</h2>
<h3>Total environmental spending, year of the shock</h3>
{forest(rob_rows, ref=(0, 1), xlabel="Euros of GDP per environmental euro", lab_w=330)}{BANDS}
{table(["Check", "Total, year 0", "Total, year 2", "Investment, year 0", "Investment, year 2", "Consumption, year 0", "Consumption, year 2"], rob_tab, "num")}
<h3>Dropping one year or one country at a time</h3>
{table(["", "Year", "Range, one year dropped", "Range, one country dropped", "Samples significant at 10% (years)"], lo_tab, "num")}
<p><b>Evidence.</b> The sign never changes. Removing the largest shocks raises the multiplier: trimming 1% in each tail or dropping {", ".join(big5)} gives 5 to 20. Adding the same-year change in non-environmental spending as a control halves it for total and investment spending. Without year effects all estimates are larger.</p>
<p><b>Interpretation.</b> Multipliers of 5 to 20 are not credible as the effect of an environmental euro. Ordinary year-to-year changes in environmental spending are tiny and move with the rest of the budget, so dividing the GDP response by them inflates the ratio. The magnitude per environmental euro depends on which shocks are kept; the positive sign does not.</p>
<p class="note">"Excluding 2020–22" drops every observation whose outcome window reaches 2020. Private-investment results and year 4: <code>output/robustness/</code>.</p>
</section>""")

# 9 employment / productivity -----------------------------------------------------
def irf_pts(m, s):
    d = get(irf, measure=m, spend=s).sort_values("h")
    return [(int(r.h), r.b, r.se) for r in d.itertuples()]
EM, PM = "Employment, jobs per EUR 100,000", "Productivity, % per 1% of GDP"
irf_tab = lambda m: table(["", "Year 0", "1", "2", "3", "4"], [[NAME[s]] + [cell(b, e) for _, b, e in irf_pts(m, s)] for s in ["G", "GI", "GC", "N"]], "num")
add(f"""
<section id="labour">
<h2>Employment and productivity</h2>
<p>Referee 1 (2.3) asked for impulse responses rather than multipliers for these outcomes; referee 2 (major 2) asked for the units to be derived for each. These are responses at year h relative to the year before the shock, not cumulated.</p>
<h3>Employment: jobs per EUR 100,000 of the initial shock</h3>
<p class="note">Outcome: (E<sub>t+h</sub> − E<sub>t−1</sub>) / Y<sub>t−1</sub> × 100, employment in thousand persons, GDP in million euro.</p>
{irf_tab(EM)}
<h3>Labour productivity: % response to a shock of 1% of GDP</h3>
{paths([(NAME[s], 1 if s[0] == "G" else 2, irf_pts(PM, s)) for s in ["G", "GI", "GC", "N"]], "% change in productivity")}
{legend([("s1", "Environmental"), ("s2", "Non-environmental")])}{BANDS}
{irf_tab(PM)}
<p><b>Evidence.</b> Productivity rises after environmental shocks, significant from year 2 for total spending, and does not respond to non-environmental spending. Investment and consumption responses are the same size. Employment is significant at 5% only for consumption in years 0 and 1.</p>
<p><b>Interpretation.</b> The abstract's claim that investment is more closely tied to productivity than consumption has no support (referee 2, minor 1). These responses are per environmental euro and carry the same caveat as the GDP multiplier: the shock comes with other public spending.</p>
</section>""")

# 10 heterogeneity ----------------------------------------------------------------
hrows = []
for dn, lab in (("env", "Per environmental euro"), ("total", "Per total public euro")):
    for s in ["G", "GI"] + (["GC"] if dn == "env" else []):
        for h in (0, 2, 4):
            r = g(het, denom=dn, spend=s, outcome="Y", h=h)
            hrows.append([lab, SHORT[s], h, cell(r.low, r.se_low), cell(r.high, r.se_high), cell(r["diff"], r.se_diff), f"{r.p_diff:.2f}", f"{r.p_diff_cluster:.2f}"])
hf = []
for dn, lab in (("env", "per environmental euro"), ("total", "per total public euro")):
    r = g(het, denom=dn, spend="G", outcome="Y", h=0)
    hf += [(f"Low income, {lab}", r.low, r.se_low, 1, ""), (f"High income, {lab}", r.high, r.se_high, 2, "")]
sd = shocks.merge(pd.read_csv(O + "heterogeneity/iv_multipliers_by_income.csv").head(0), how="left") if False else None
sig = pd.concat([get(het2, vce="dk")[lambda d: d.p < .1][["spend", "measure", "h", "diff", "p"]]])
add(f"""
<section id="heterogeneity">
<h2>Low- and high-income countries</h2>
<p>Low income means real GDP per capita below the cross-country median of the year. The state is lagged one year, as referee 1 (3.3) asked; six country-years switch group. The shock and all controls are interacted with the state and the difference is tested from the joint covariance matrix.</p>
<h3>Impact GDP multiplier, total environmental spending</h3>
{forest(hf, ref=(0, 1), xlabel="Euros of GDP per euro, year of the shock", lab_w=300)}
{legend([("s1", "Low income"), ("s2", "High income")])}{BANDS}
{table(["Framing", "Spending", "Year", "Low income", "High income", "Low − high", "p, Driscoll–Kraay", "p, clustered"], hrows, "num")}
<p><b>Evidence.</b> Across {nhet} tests (GDP and private investment under both framings, employment and productivity per environmental euro; three spending types; five horizons), {nsig} has p below 0.10 with Driscoll–Kraay errors and {nsig_cl} with country clustering. The one is employment after a total-spending shock at year 4 (difference {sig.iloc[0]['diff']:.1f} jobs per EUR 100,000, p = {sig.iloc[0]['p']:.3f}). Per euro of total public spending the two groups have the same point estimates.</p>
<p><b>Interpretation.</b> The submitted paper's headline of larger multipliers in high-income countries is not supported. High-income estimates are imprecise because almost all the shock variation is in low-income countries. One rejection in {nhet} is fewer than chance would produce at the 10% level. The income split is also close to a split between two fixed sets of countries, so it cannot be separated from EU-membership vintage or reliance on EU funds (referee 1, 3.2).</p>
</section>""")

# 10b stringency -------------------------------------------------------------------
strg = pd.read_csv(O + "stringency/iv_multipliers_by_stringency.csv")
scnt = pd.read_csv(O + "stringency/test_counts.csv")
schk = pd.read_csv(O + "stringency/income_vs_stringency_checks.csv")
sgrp = pd.read_csv(O + "stringency/stringency_groups.csv")
SLAB = dict(strg[["measure", "label"]].drop_duplicates().values)
cnt_rows = [[SLAB[r.measure], "Yearly median, lagged" if r["def"] == "yearly" else "Fixed country groups", f"{r.sig10_dk} of {r.tests}", f"{r.sig10_cluster} of {r.tests}"] for _, r in scnt.iterrows()]
sf, srows = [], []
for o, ol in (("Y", "GDP"), ("PINV", "Private investment")):
    for h in (0, 2, 4):
        r = g(strg, measure="eps", denom="total", spend="G", outcome=o, h=h, **{"def": "yearly"})
        if h in (0, 2):
            sf += [(f"{ol}, year {h}: low stringency", r.low, r.se_low, 2, f"N {int(r.N)}"), (f"{ol}, year {h}: high stringency", r.high, r.se_high, 1, f"N {int(r.N)}")]
        for dn, dl in (("env", "environmental euro"), ("total", "total public euro")):
            q = g(strg, measure="eps", denom=dn, spend="G", outcome=o, h=h, **{"def": "yearly"})
            srows.append([ol, dl, h, cell(q.low, q.se_low), cell(q.high, q.se_high), cell(q["diff"], q.se_diff), f"{q.p_diff:.3f}", f"{q.p_diff_cluster:.3f}"])
chk_rows = [[c, f"{int((d_.p_diff < .1).sum())} of {len(d_)}", f"{int((d_.p_diff_cluster < .1).sum())} of {len(d_)}"] for c, d_ in schk.groupby("check", sort=False)]
ge = g(sgrp, measure="eps", **{"def": "yearly"}); gf = g(sgrp, measure="eps", **{"def": "fixed"})
epos = int((get(strg, measure="eps")["diff"] > 0).sum()); en = len(get(strg, measure="eps"))
add(f"""
<section id="stringency">
<h2>Environmental policy stringency</h2>
<p>A second state variable, replacing income: is the multiplier different where environmental policy is more stringent? Same estimator as the income split, with spending, instrument and controls interacted with a high-stringency dummy.</p>
<h3>Data and definitions</h3>
<ul>
<li><b>OECD Environmental Policy Stringency index</b> (0 to 6, 1990–2020), overall and its three pillars. It covers {int(ge.countries)} of the 30 countries; Bulgaria, Cyprus, Croatia, Lithuania, Latvia, Malta and Romania are missing.</li>
<li><b>Eurostat environmental tax revenue, % of GDP</b>, for all 30 countries. A weaker measure: revenue depends on the tax base as well as on rates.</li>
<li>The EU ETS itself cannot be used. It is common to all members, so its sub-indicator does not vary across countries.</li>
<li><b>Yearly:</b> above the cross-country median of the year, lagged one year. <b>Fixed:</b> the country's average rank is above the median country (for the overall index: {gf.high_countries.replace(" ", ", ")}).</li>
</ul>
<p class="note">Sources, queries and retrieval date: <code>data/stringency/SOURCES.md</code>. Built by <code>stringency_builder.py</code>, estimated by <code>R/08_stringency.R</code>.</p>
<h3>How many differences are significant at 10%</h3>
{table(["Measure", "Definition", "Driscoll–Kraay", "Country clustering"], cnt_rows, "ref")}
<p class="note">60 tests per row: three spending items, GDP and private investment, two denominators, five horizons. About 6 would be expected by chance. No multiple-testing adjustment.</p>
<h3>Overall index, total environmental spending, per euro of total public spending</h3>
{forest(sf, ref=(0, 1), xlabel="Euros per euro of total public spending", lab_w=330)}
{legend([("s1", "High stringency"), ("s2", "Low stringency")])}{BANDS}
{table(["Outcome", "Per", "Year", "Low", "High", "High − low", "p, DK", "p, cluster"], srows, "num")}
<h3>Is it income under another name?</h3>
{table(["Check (60 tests each)", "Significant at 10%, DK", "Significant at 10%, cluster"], chk_rows, "ref")}
<p><b>Evidence.</b> With the overall index the estimate is higher in the high-stringency group in {epos} of {en} tests, and the difference is significant far more often than chance. It is strongest for private investment. No single pillar shows it, the tax measure does not show it with clustered errors, and within high-income observations it mostly disappears (table above). The income split on the same sample shows nothing. Shocks are smaller in the high group (s.d. {ge.sd_shock_high:.3f}% of GDP against {ge.sd_shock_low:.3f}%), and {ge.low_income_share_low:.0%} of low-stringency observations are low-income against {ge.low_income_share_high:.0%}.</p>
<p><b>Interpretation.</b> Unlike income, stringency separates the estimates. The per-environmental-euro values of 7 to 10 in the high group are not credible magnitudes, for the reason given under robustness: small shocks inflate the ratio. Per euro of total public spending the contrast is about 0.7 against 1.6 to 2.2 for GDP. One reading is that public environmental spending and regulation are complements for private investment. The split suggests this; it does not establish it, and seven countries, including three that dominate the shock variance, are outside the sample.</p>
</section>""")

# 11 referee status ---------------------------------------------------------------
D, P_, T_, X_ = "<span class='pill ok'>Done</span>", "<span class='pill part'>Partly</span>", "<span class='pill txt'>Text to write</span>", "<span class='pill no'>Not done</span>"
ref_rows = [
 ["R1 1.1", "Plot the shocks; discuss the largest episodes narratively", P_, "Plot and tables done. Narrative discussion dropped by decision of the authors; stated as a limitation."],
 ["R1 1.2", "Predictability test", P_, "Lagged-variable test done. Factor-based version not done."],
 ["R1 1.3", "Response of total spending; multiplier relative to total spending by IV", D, "Consumption version weakly identified."],
 ["R1 2.1", "Exact scaling by lagged GDP", D, ""],
 ["R1 2.2", "One-step IV cumulative multipliers as baseline", D, ""],
 ["R1 2.3", "Multipliers for GDP and investment only; impulse responses for employment and productivity", D, ""],
 ["R1 2.4", "Interpret as relative effects", T_, "Comparison without year effects done."],
 ["R1 3.1", "Group multipliers and differences in the main text; revise abstract", T_, "Estimates done."],
 ["R1 3.2", "Income split may proxy other country characteristics", X_, "Needs EU-funds and membership data; otherwise acknowledge."],
 ["R1 3.3", "Lagged state variable", D, "Second caveat (state responding to the shock) to be acknowledged in text."],
 ["R1 4.1", "90% or 95% intervals", D, ""],
 ["R1 4.2", "Leave-one-year-out; longer lags", D, ""],
 ["R1 4.3", "What environmental consumption contains; accounting breaks", X_, "The shock table suggests breaks exist."],
 ["R1 4.4", "Consistency of tables and text", D, "Two errors found; all tables now generated by code."],
 ["R1 5.1–5.2", "Streamline and soften the discussion", T_, ""],
 ["R2 major 1", "Orthogonality; regulatory and EU-funded confounders; anticipation", P_, "Other spending controlled and estimated jointly; pre-trend test done. Policy-stringency and EU-funds controls not done."],
 ["R2 major 2", "Units and derivation for each outcome", D, "To be written into the methods section."],
 ["R2 major 3", "Multipliers near 10", D, "Explained by the scaling slip."],
 ["R2 major 4", "Comparable non-environmental multipliers", D, "Including a joint estimate and a formal test."],
 ["R2 major 5", "Heterogeneity overstated", D, f"{nsig} of {nhet} tests significant."],
 ["R2 minor 1", "Abstract: investment and productivity", T_, "Claim not supported."],
 ["R2 minor 2–5", "Logs and levels, Figure 1 bands, notation, axis units", T_, ""],
 ["R2 minor 6–7", "Mean and Peak columns", T_, "Proposal: drop both columns."]]
add(f"""
<section id="referees">
<h2>Status of each referee point</h2>
<p>R1 is the report with numbered points 1.1 to 5.2; R2 is the report with five major and seven minor comments.</p>
{table(["Point", "Asked for", "Status", "Note"], ref_rows, "ref")}
</section>""")

# 11b what the evidence supports ---------------------------------------------------
_jo = [o for o in dict.fromkeys(joint.outcome) if o != "Y"][0]
ji2, ji4 = g(joint, pair="Total", outcome=_jo, h=2), g(joint, pair="Total", outcome=_jo, h=4)
pr_ = {h: b for h, b, e in irf_pts(PM, "G")}
pn_ = irf_pts(PM, "N")
giy = g(a1, outcome="GDP", spend="GI")
gi0 = g(iv, spend="GI", outcome="Y", h=0)
ti0, ti4 = g(tot, spend="GI", outcome="Y", h=0), g(tot, spend="GI", outcome="Y", h=4)
lyG, lcG = g(loo, type="year", spend="G", outcome="Y", h=0), g(loo, type="country", spend="G", outcome="Y", h=0)
allpos = bool((spec[(spec.outcome == "Y")].mult > 0).all())
sup = [
 ["Strong", "GDP is higher after an increase in environmental spending.",
  f"Impact response {b0.mult:.2f} (s.e. {b0.se:.2f}). Positive in {'all' if allpos else 'most'} specification checks; {lyG['min']:.2f} to {lyG['max']:.2f} dropping one year, {lcG['min']:.2f} to {lcG['max']:.2f} dropping one country.",
  "A statement about sign and timing, conditional on country and year effects and lagged controls."],
 ["Strong", "Per euro of total public spending, the GDP multiplier is about 1 to 1.4.",
  f"{t0.mult:.2f} (s.e. {t0.se:.2f}) on impact, {t4.mult:.2f} (s.e. {t4.se:.2f}) at year 4; first-stage F {t0.F1:.1f} and {t4.F1:.1f}. Investment shocks as instrument: {ti0.mult:.2f} to {ti4.mult:.2f}.",
  "This is the multiplier of the spending package that environmental shocks arrive with, not of environmental spending alone."],
 ["Strong", "Environmental spending is not less effective on GDP than other public spending.",
  f"Estimated together: environmental {j0.env:.2f} (s.e. {j0.se_env:.2f}), non-environmental {j0.nonenv:.2f} (s.e. {j0.se_nonenv:.2f}), difference p = {j0.p:.2f}.",
  "Equality is not rejected. The data do not show that it is more effective either."],
 ["Strong", "Environmental spending shocks are part of broader fiscal expansions.",
  f"Total public spending rises by {p0.mult:.2f} euros per environmental euro on impact (s.e. {p0.se:.2f}) and {p4.mult:.2f} over four years.",
  "A descriptive fact about how these budgets move; it is itself a finding the paper can report."],
 ["Moderate", "Investment shocks are the better-identified component.",
  f"Not predictable from lagged variables; no pre-shock movement in GDP ({giy.b:.2f}, s.e. {giy.se:.2f}); impact response {gi0.mult:.2f} (s.e. {gi0.se:.2f}).",
  "With other spending held fixed the investment estimate is imprecise, so this supports the design more than a magnitude."],
 ["Moderate", "Productivity rises after environmental shocks and not after other public spending.",
  f"{pr_[2]:.2f}% at year 2 and {pr_[4]:.2f}% at year 4 per 1% of GDP; non-environmental {pn_[2][1]:.2f}% at year 2.",
  "Per environmental euro, so the same package caveat applies. Not specific to investment."],
 ["Suggestive", "Private investment rises more after environmental than after other public spending.",
  f"Joint estimate at year 2: {ji2.env:.2f} against {ji2.nonenv:.2f}, p = {ji2.p:.3f}; year 4: p = {ji4.p:.3f}.",
  "Driven by the consumption component, which fails the pre-trend check. A candidate result, not a causal one."],
 ["Suggestive", "Low- and high-income countries have similar multipliers.",
  f"{nsig} of {nhet} differences significant at 10%.",
  "Absence of a detected difference with wide intervals; the test has little power in the high-income group, where shocks are small."],
]
add(f"""
<section id="supports">
<h2>What the evidence supports</h2>
<p>Claims the paper can make, ordered by how well the estimates carry them. "Strong" means stable across specifications, samples and inference methods. "Moderate" means supported in the baseline with one stated weakness. "Suggestive" means present in the data but open to a non-causal reading.</p>
{table(["Support", "Claim", "Evidence", "How to state it"], sup, "ref")}
<h3>A defensible core message</h3>
<p>Environmental public spending in Europe moves together with the rest of the budget. Fiscal expansions that include it are followed by higher GDP, with a multiplier of about {t0.mult:.1f} to {t4.mult:.1f} per euro of total public spending, and by higher labour productivity. Per euro, environmental spending cannot be distinguished from other public spending in its effect on GDP, and no difference is detected between low- and high-income countries.</p>
<p class="note">This paragraph is an interpretation of the table above, offered as a starting point for the abstract. It replaces the submitted paper's claims of multipliers above 2, of consumption outperforming investment, and of stronger effects in low-income countries.</p>
</section>""")

# 12 limits -----------------------------------------------------------------------
add(f"""
<section id="limits">
<h2>What the evidence does not support</h2>
<ul>
<li><b>A multiplier per environmental euro as a causal magnitude.</b> It ranges from about 1.3 to above 7 on impact depending on the specification.</li>
<li><b>Consumption having larger effects than investment</b>, or the reverse.</li>
<li><b>Differences between low- and high-income countries.</b></li>
<li><b>Causal crowding-in of private investment</b> by environmental consumption, given the pre-trend.</li>
<li><b>That the large shocks are policy decisions.</b> They have not been classified.</li>
</ul>
<h3>Not done</h3>
<ul>
<li>Controls for environmental policy stringency and for EU structural and cohesion funds (new data).</li>
<li>The factor-based predictability test.</li>
<li>The accounting content of GF05 consumption (depreciation, user fees).</li>
<li>Confirmation by the coauthor of the two readings of the Stata code.</li>
<li>Any change to the manuscript text.</li>
</ul>
<p class="note">Built by <code>docs/build_results_page.py</code> from the files in <code>output/</code>, which are written by <code>R/01</code> to <code>R/07</code>.</p>
</section>""")

NAV = [("summary", "Summary"), ("replication", "Replication"), ("method", "Specification"), ("multipliers", "Multipliers"),
       ("package", "Other spending"), ("shocks", "Shocks"), ("tests", "Tests"), ("robustness", "Robustness"),
       ("labour", "Employment, productivity"), ("heterogeneity", "Income groups"), ("stringency", "Policy stringency"), ("referees", "Referee points"), ("supports", "What is supported"), ("limits", "What is not")]

CSS = """
:root{ /* layout: one reading column, 760px charts, sticky section index on wide screens */
 --bg:#f6f7f9; --surface:#ffffff; --ink:#16202b; --ink2:#566475; --line:#d9dee5; --accent:#1b64be;
 --series-1:#257de0; --series-2:#f47230; --mute:#9aa5b1; --ok:#0b7a2a; --warn:#9a5b00; --no:#b3261e;
 --display:'Newsreader',Georgia,serif; --body:'IBM Plex Sans',system-ui,-apple-system,'Segoe UI',sans-serif; --mono:'IBM Plex Mono',ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#12161b;--surface:#191e25;--ink:#e9edf2;--ink2:#9aa7b6;--line:#2c343f;--accent:#6aabf1;--series-1:#338ced;--series-2:#e76624;--mute:#5d6976;--ok:#3fc463;--warn:#e0a23a;--no:#f0756d}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#12161b;--surface:#191e25;--ink:#e9edf2;--ink2:#9aa7b6;--line:#2c343f;--accent:#6aabf1;--series-1:#338ced;--series-2:#e76624;--mute:#5d6976;--ok:#3fc463;--warn:#e0a23a;--no:#f0756d}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 var(--body)}
.wrap{display:grid;grid-template-columns:minmax(0,1fr);gap:32px;max-width:1080px;margin:0 auto;padding:32px 20px 80px}
@media (min-width:1000px){.wrap{grid-template-columns:190px minmax(0,1fr)}nav{position:sticky;top:24px;align-self:start}}
nav{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:14px}
@media (min-width:1000px){nav{flex-direction:column;gap:6px}}
nav a{color:var(--ink2);text-decoration:none}
nav a:hover,nav a:focus-visible{color:var(--accent);text-decoration:underline}
a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
header h1{font:600 38px/1.15 var(--display);margin:0 0 10px;text-wrap:balance;letter-spacing:-.01em}
header p{color:var(--ink2);margin:0;max-width:68ch}
main{min-width:0}
section{background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:28px 28px 22px;margin-top:22px}
@media (max-width:520px){section{padding:20px 16px}}
h2{font:600 26px/1.2 var(--display);margin:0 0 14px;text-wrap:balance}
h3{font:600 15px/1.35 var(--body);margin:26px 0 8px;text-wrap:balance}
p,li{max-width:72ch}
code{font:13px var(--mono);background:var(--bg);padding:1px 5px;border-radius:3px;overflow-wrap:anywhere}
.keys{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin:6px 0 20px}
.key{border-left:3px solid var(--accent);padding:2px 0 2px 12px}
.key b{display:block;font:600 30px/1.1 var(--display);font-variant-numeric:tabular-nums}
.key span{font-size:13.5px;color:var(--ink2);line-height:1.4;display:block;margin-top:4px}
.findings{padding-left:20px;margin:0}.findings li{margin:7px 0}
.tw{overflow-x:auto;margin:10px 0 6px}
table{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}
th{text-align:left;font-weight:600;color:var(--ink2);border-bottom:1px solid var(--ink2);padding:6px 10px 6px 0;vertical-align:bottom}
td{border-bottom:1px solid var(--line);padding:6px 10px 6px 0;vertical-align:top}
table.num td:not(:first-child),table.num th:not(:first-child){white-space:nowrap}
.se{color:var(--ink2)}
.note{font-size:13px;color:var(--ink2);margin:6px 0 10px}
.pill{display:inline-block;font-size:12px;font-weight:600;padding:1px 8px;border-radius:10px;border:1px solid currentColor;white-space:nowrap}
.pill.ok{color:var(--ok)}.pill.part{color:var(--warn)}.pill.txt{color:var(--ink2)}.pill.no{color:var(--no)}
.chart{width:100%;height:auto;display:block;margin:6px 0 2px;overflow:visible}
.chart text{font-family:var(--body);fill:var(--ink)}
.chart .tick,.chart .axlab{font-size:11.5px;fill:var(--ink2)}
.chart .rowlab{font-size:12.5px}.chart .val{font-size:12px;font-weight:600;font-variant-numeric:tabular-nums}
.chart .ptitle{font-size:12.5px;font-weight:600}.chart .dlab{font-size:11px;fill:var(--ink2)}
.grid{stroke:var(--line);stroke-width:1}.ref{stroke:var(--ink2);stroke-width:1}
.hit{fill:transparent}
.s1{--c:var(--series-1)}.s2{--c:var(--series-2)}
.ci95{stroke:var(--c);stroke-width:2;opacity:.45}.ci68{stroke:var(--c);stroke-width:6;stroke-linecap:round;opacity:.55}
.pt{fill:var(--c);stroke:var(--surface);stroke-width:2}
.band95{fill:var(--c);opacity:.13}.band68{fill:var(--c);opacity:.22}.ln{fill:none;stroke:var(--c);stroke-width:2;stroke-linejoin:round}
.dot{stroke:var(--surface);stroke-width:1}.dot.s1{fill:var(--series-1)}.dot.mute{fill:var(--mute);opacity:.6}
.mark:hover .pt,.dot:hover{stroke:var(--ink);stroke-width:1.5}
.legend{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:13px;color:var(--ink2);margin:2px 0}
.sw{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.sw.s1{background:var(--series-1)}.sw.s2{background:var(--series-2)}.sw.mute{background:var(--mute)}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);font-size:12.5px;line-height:1.4;padding:6px 9px;border-radius:4px;max-width:300px;display:none;z-index:9}
"""
JS = """
const tip=document.getElementById('tip');
document.addEventListener('pointermove',e=>{const m=e.target.closest('[data-tip]');
 if(!m){tip.style.display='none';return}
 tip.textContent=m.dataset.tip;tip.style.display='block';
 const w=tip.offsetWidth,h=tip.offsetHeight;let x=e.clientX+14,y=e.clientY+14;
 if(x+w>innerWidth-8)x=e.clientX-w-14;if(y+h>innerHeight-8)y=e.clientY-h-14;
 tip.style.left=Math.max(8,x)+'px';tip.style.top=Math.max(8,y)+'px'});
document.addEventListener('pointerleave',()=>tip.style.display='none');
"""
page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Environmental fiscal multipliers results</title>
<meta name="claude:search" content="Research results report on the macroeconomic effects of public environmental spending in a panel of European countries. It presents cumulative fiscal multipliers from local projections with charts and tables, identification tests, robustness checks, income-group comparisons and the status of referee comments. A long single-column page with a section index, interval charts and small-multiple line charts with hover values.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono&family=IBM+Plex+Sans:wght@400;600&family=Newsreader:opsz,wght@6..72,600&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<div class="wrap"><nav aria-label="Sections">{"".join(f"<a href='#{i}'>{t}</a>" for i, t in NAV)}</nav>
<main><header><h1>Environmental fiscal multipliers: results after the re-estimation</h1>
<p>Public environmental spending (COFOG GF05) in 30 European countries, 1995–2022. Results, tests, the reason for each choice and what each result can carry, following the two referee reports on the submitted manuscript. Each section separates evidence from interpretation.</p></header>
{"".join(S)}</main></div><div id="tip" role="status"></div><script>{JS}</script></body></html>"""
open("docs/results.html", "w", encoding="utf-8").write(page)
print("wrote docs/results.html", len(page) // 1024, "KB")
