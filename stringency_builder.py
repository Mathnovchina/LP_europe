"""Download environmental policy stringency measures and build data/stringency/stringency_panel.csv.

Sources (documented in data/stringency/SOURCES.md):
  1. OECD Environmental Policy Stringency index, dataflow OECD.ECO.MAD:DSD_EPS@DF_EPS(1.0), 0-6 scale, 1990-2020.
  2. Eurostat environmental tax revenues, dataset env_ac_tax, % of GDP, 1995-2024.
Raw downloads are saved unchanged next to the panel. Run from the repo root: python3 stringency_builder.py
"""
import datetime, io, urllib.request
import pandas as pd

OUT = "data/stringency/"
OECD_URL = "https://sdmx.oecd.org/public/rest/data/OECD.ECO.MAD,DSD_EPS@DF_EPS,1.0/all?startPeriod=1990"
ESTAT_URL = ("https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/env_ac_tax/"
             "A.ENV+NRG+TRA+POL_RES.PC_GDP./?format=SDMX-CSV&startPeriod=1995")
# ISO3 (OECD) -> Eurostat codes used in the estimation panel
ISO = {"AUT": "AT", "BEL": "BE", "CHE": "CH", "CZE": "CZ", "DEU": "DE", "DNK": "DK", "EST": "EE", "GRC": "EL", "ESP": "ES",
       "FIN": "FI", "FRA": "FR", "HUN": "HU", "IRL": "IE", "ISL": "IS", "ITA": "IT", "LUX": "LU", "NLD": "NL", "NOR": "NO",
       "POL": "PL", "PRT": "PT", "SWE": "SE", "SVN": "SI", "SVK": "SK", "GBR": "UK"}


def fetch(url, accept, name):
    req = urllib.request.Request(url, headers={"Accept": accept, "User-Agent": "python-urllib"})
    raw = urllib.request.urlopen(req, timeout=180).read()
    open(OUT + name, "wb").write(raw)
    return pd.read_csv(io.BytesIO(raw))


eps = fetch(OECD_URL, "application/vnd.sdmx.data+csv; charset=utf-8", "oecd_eps_raw.csv")
eps.columns = [c.split(":")[0] for c in eps.columns]          # the API returns "CODE: label"; keep the code
for c in ("REF_AREA", "CLIM_POL"):
    eps[c] = eps[c].astype(str).str.split(":").str[0]
eps = eps[eps.CLIM_POL.isin(["EPS", "EPS_MKT", "EPS_NMKT", "TECHSUP", "TRADESCH_CO2", "TAXCO2"]) & eps.REF_AREA.isin(ISO)]
eps = eps.assign(geo=eps.REF_AREA.map(ISO)).pivot_table(index=["geo", "TIME_PERIOD"], columns="CLIM_POL", values="OBS_VALUE")
eps = eps.rename(columns={"EPS": "eps", "EPS_MKT": "eps_mkt", "EPS_NMKT": "eps_nmkt", "TECHSUP": "eps_tech", "TAXCO2": "eps_co2tax", "TRADESCH_CO2": "eps_co2trading"})

tax = fetch(ESTAT_URL, "*/*", "eurostat_env_ac_tax_raw.csv")
tax = tax.pivot_table(index=["geo", "TIME_PERIOD"], columns="tax", values="OBS_VALUE")
tax = tax.rename(columns={"ENV": "envtax_gdp", "NRG": "envtax_energy_gdp", "POL_RES": "envtax_pollres_gdp", "TRA": "envtax_transport_gdp"})

panel = eps.join(tax, how="outer").reset_index().rename(columns={"TIME_PERIOD": "time"})
panel = panel[~panel.geo.isin(["EU27_2020", "LI"])].sort_values(["geo", "time"])
panel.to_csv(OUT + "stringency_panel.csv", index=False)
print("retrieved", datetime.date.today(), "| rows", len(panel))
print(panel.groupby("geo")[["eps", "envtax_gdp"]].count().T.to_string())
