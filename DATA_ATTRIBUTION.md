# Data attribution and redistribution (release 2.2.0)

PV-BESS-Gym is MIT-licensed code. The data it uses come from three publishers:

| Source | Series | Terms (read 2026-12-15) | In this release |
|---|---|---|---|
| **Open-Meteo** (open-meteo.com) | Irradiance, air temperature, wind speed: reanalysis, archived forecasts, Previous Runs forecasts | CC BY 4.0. Attribution: "Weather data by Open-Meteo.com" | `data/processed/weather_previous_runs_2025.csv` included |
| **HEnEx**, Hellenic Energy Exchange (enexgroup.gr) | DAM and IDA1–3 results (prices, publication times) | Terms of use, section II: data may be used for trading and for the user's own analysis or research; republishing or redistributing them needs HEnEx's express prior written consent. No open licence is stated | Not included. Rebuild with `make data` |
| **IPTO / ADMIE**, Independent Power Transmission Operator (admie.gr) | Imbalance prices (IMBABE), aFRR capacity prices and ISP1 results | The terms pages (admie.gr/en/terms-and-services, admie.gr/oroi-hrisis) have no clause on reuse of published market data. No open licence is stated | Not included. They are inside the monthly signal files, which are excluded, and in the v0.4 legacy files `example_data/greek_2025_*.csv`, which are also left out of the public release |

The monthly signal files `data/processed/greek_2025_MM.csv` combine all three
sources in one table, so they are excluded as a whole. To use the benchmark, run
`make data` to download the publications and rebuild them. Then check them
against `data/processed/SHA256SUMS`. That file lists the checksums of every
processed file behind the paper, released or not. The files that are released,
and why each excluded file is left out, are listed in `data/RELEASE.md`.

If HEnEx grants written consent, the excluded files can be added to the
release. The author decides on that.

Please cite the publishers when you use the data: HEnEx for day-ahead and
intraday results, IPTO for balancing-market data, and Open-Meteo (CC BY 4.0)
for weather data.
