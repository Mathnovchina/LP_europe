# Environmental policy stringency data: sources

Built by `stringency_builder.py` (repo root). Retrieved 2026-12-17. Raw downloads are stored unchanged in this folder.

| File | Source | Identifier | Query |
|---|---|---|---|
| `oecd_eps_raw.csv` | OECD Data Explorer, SDMX API | dataflow `OECD.ECO.MAD:DSD_EPS@DF_EPS(1.0)`, "OECD Environmental Policy Stringency Index" | `https://sdmx.oecd.org/public/rest/data/OECD.ECO.MAD,DSD_EPS@DF_EPS,1.0/all?startPeriod=1990` (CSV) |
| `eurostat_env_ac_tax_raw.csv` | Eurostat dissemination API | dataset `env_ac_tax`, "Environmental tax revenues", last update stamped in the file: 10/02/26 | `https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/env_ac_tax/A.ENV+NRG+TRA+POL_RES.PC_GDP./?format=SDMX-CSV&startPeriod=1995` |
| `stringency_panel.csv` | derived | one row per country-year | see below |

## Variables in `stringency_panel.csv`

| Variable | Definition | Unit | Coverage in the estimation panel |
|---|---|---|---|
| `eps` | EPS index, all policies (`CLIM_POL = EPS`) | 0–6 | 23 of 30 countries, 1990–2020 |
| `eps_mkt` | market-based pillar (`EPS_MKT`): taxes, trading schemes | 0–6 | same |
| `eps_nmkt` | non-market pillar (`EPS_NMKT`): emission limit values | 0–6 | same |
| `eps_tech` | technology-support pillar (`TECHSUP`): R&D, renewable support | 0–6 | same |
| `eps_co2trading` | CO2 trading scheme sub-indicator (`TRADESCH_CO2`) | 0–6 | same; stored, not used (see note) |
| `eps_co2tax` | CO2 tax sub-indicator (`TAXCO2`) | 0–6 | same; stored, not used |
| `envtax_gdp` | total environmental tax revenue (`tax = ENV`) | % of GDP | 30 countries, 1995–2024 (CH from 2008) |
| `envtax_energy_gdp`, `envtax_transport_gdp`, `envtax_pollres_gdp` | energy, transport, pollution/resource taxes | % of GDP | stored, not used |

Countries **not covered by the EPS index**: BG, CY, HR, LT, LV, MT, RO. Three of them (BG, MT, LT) are among the five countries that supply most of the shock variance.

**Why not the ETS itself.** The EU ETS is a common scheme, so the EPS sub-indicator for CO2 trading takes the same value for almost all countries in the panel in a given year (in 2015: 1 for every EU member and Norway, Iceland; 2 for Switzerland). It cannot split countries into low and high groups.

Country codes: OECD ISO3 mapped to the Eurostat codes of the panel (GRC → EL, GBR → UK); mapping in `stringency_builder.py`.

## References

- Botta, E. and T. Koźluk (2014), "Measuring Environmental Policy Stringency in OECD Countries: A Composite Index Approach", OECD Economics Department Working Papers, No. 1177.
- Kruse, T., A. Dechezleprêtre, R. Saffar and L. Robert (2022), "Measuring environmental policy stringency in OECD countries: An update of the OECD composite EPS indicator", OECD Economics Department Working Papers, No. 1703.
- Eurostat, Environmental tax revenues (`env_ac_tax`), compiled under Regulation (EU) No 691/2011.

The two working-paper references are written from memory and have not been checked against the publisher record; verify (and add DOIs) before citing.
