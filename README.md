# Replication code: Linear and Bayesian Models for Day-Ahead Electricity Price Forecasting

Code for the paper

> Bircoci, C.-A., Pop Silaghi, M. I. *Linear and Bayesian Models for Day-Ahead Electricity Price
> Forecasting: Evidence from Twelve European Markets.* TODO: journal, year, DOI.

The paper applies the models of Gianfreda, Ravazzolo and Rossini (2020, *International Journal of
Forecasting* 36, 974-986) to twelve bidding zones: RO, HU, BG, CZ, SK, SI, AT, LT, GR, PL, HR, EE.

## Files

| File | Purpose |
|---|---|
| `download_data.py` | Data collection: day-ahead prices and day-ahead forecasts of load, wind and solar from the ENTSO-E Transparency Platform (one file per country in `date_tari/`); with `--eurusd`, the ECB EUR/USD reference rate. |
| `models.py` | Models and evaluation tools: AR/ARX, VAR/VARX, BAR/BARX, BVAR/BVARX (Normal-Wishart prior, Gibbs sampler), RMSE, CRPS, log score, Diebold-Mariano test, Model Confidence Set. |
| `run_forecasts.py` | Data preparation, rolling-window forecasts of all models and evaluation, country by country. |
| `tables_figures.py` | Data description tables and figures, convergence diagnostics, tables across countries, results by year and correlations with the generation mix. |

## Requirements

Python 3 and the packages in `requirements.txt` (`pip install -r requirements.txt`).

TODO: Python and package versions used for the results in the paper.

## Data

| Series | Source |
|---|---|
| Day-ahead price, day-ahead forecasts of load, wind and solar (hourly) | ENTSO-E Transparency Platform |
| Natural gas, TTF futures (daily) | Yahoo Finance |
| EU emission allowances, EUA futures (daily) | Investing.com |
| Coal, API2 Rotterdam futures (daily) | Investing.com, converted from USD per tonne with the ECB reference rate |
| Generation mix by source (yearly) | Ember, compiled by Our World in Data |

Input files, in the folder of the scripts:

| File | Content |
|---|---|
| `baza_ro_completa_lat.csv` | Romania: price and forecasts, and the three fuel prices, which are the same for all countries. |
| `date_tari/baza_XX_lat.csv` | The other countries, written by `download_data.py`. |
| `mix_energie_ue_2003_2025.xlsx` | Generation shares, sheet `mix_electricitate`, columns `tara`, `an`, `carbune`, `gaz`, `hidro`, `eolian`, `solar`, `fosil` (% of generation). |

Each data file has one row per delivery day and 24 columns per hourly variable (`p_h00` ... `p_h23`,
`load_h..`, `wind_h..`, `solar_h..`), hours in CET/CEST. The fuel prices are lagged by two days
(columns ending in `_d2`).

TODO: state which data files are included in the repository and how to obtain the others.

`download_data.py` needs an ENTSO-E API token. The token is personal and free: register on the
ENTSO-E Transparency Platform, request API access, generate the token in the account settings and
pass it through the environment variable `ENTSOE_API_KEY` (or `--token`):

```
export ENTSOE_API_KEY=...        # Windows: set ENTSOE_API_KEY=...
python download_data.py
```

## Running

```
python run_forecasts.py
python tables_figures.py
```

`run_forecasts.py`, for each country:

1. prepares the data (`rezultate_tari/XX/00_date_pregatite/`): gaps of at most six hours are
   interpolated, longer gaps take the values of the same hours on the previous day; solar forecasts
   in hours without sun are replaced; fuel prices on non-trading days take the last closing price;
   Bulgarian prices in leva are converted to euros;
2. estimates the models on a rolling window and saves the forecasts (`03_prognoze/`);
3. computes RMSE, CRPS, log score, Diebold-Mariano tests and the Model Confidence Set (`04_tabele/`,
   `06_analize_suplimentare/`).

The run can be interrupted and restarted; finished countries and models are skipped.
A quick check on 20 evaluation days:

```
python run_forecasts.py --test
python tables_figures.py --test
```

Random seeds are fixed. TODO: running time and hardware.

| Option | Meaning |
|---|---|
| `--tari RO HU ...` | countries to run (default: all) |
| `--workeri N` | number of parallel processes |
| `--test` | quick run: 20 evaluation days, 300 draws |
| `--refa RO ...` | rerun countries that are already finished |

## Outputs

`XX` is the country code; paths are relative to `rezultate_tari/` unless stated otherwise.

| In the paper | Output |
|---|---|
| Table 2 (samples and evaluation periods) | `_descriptive_date/zone.csv` |
| Table 4 (solar forecasts at night) | `_descriptive_date/pregatire_solar.csv` |
| Table 5 (descriptive statistics) | `_descriptive_date/preturi_descriptive.csv` |
| Table 6 (in-sample estimates) | `XX/02_in_esantion/coeficienti_in_esantion.csv` |
| Tables 7, 8, A.3, A.4 (RMSE, CRPS, log score) | `XX/04_tabele/RMSE_toate_modelele.csv`, `CRPS_toate_modelele.csv`, `LogScore_toate_modelele.csv`, `DM_pvalori_*.csv`; collected in `RAPORT_ARTICOL/tabele_csv/` and `tabele_latex.tex` |
| Table 9 (pairwise comparisons) | `RAPORT_ARTICOL/tabele_csv/comparatii_perechi.csv` |
| Table 10 (wind versus solar) | `RAPORT_ARTICOL/tabele_csv/vant_vs_solar.csv` |
| Table 11 (Model Confidence Set) | `XX/04_tabele/MCS_pvalori_*.csv`, `RAPORT_ARTICOL/tabele_csv/MCS.csv` |
| Table 12 (best model by year) | `XX/04_tabele/CRPS_pe_ani.csv`, `RAPORT_ARTICOL/tabele_csv/cel_mai_bun_pe_ani_CRPS.csv` |
| Table 13 (relative accuracy by year) | `_mix/rezultate_pe_ani_mediana.csv` |
| Table 14 (generation mix and accuracy) | `_mix/mix_si_acuratete.csv` |
| Table 16 (robustness) | `XX/06_analize_suplimentare/rezumat_toate_modelele.csv`, `RAPORT_ARTICOL/tabele_csv/robustete_CRPS_raport.csv` |
| Table A.1 (filled values) | `_descriptive_date/pregatire_goluri.csv` |
| Table A.2 (prices by year) | `_descriptive_date/preturi_pe_ani.csv` |
| Table A.5 (correlations with the generation mix) | `_mix/mix_corelatii.csv` |
| Table A.6 (convergence) | `_diagnostice_convergenta/diagnostice_pe_zone.csv`, `tabel_convergenta.tex` |
| Figure 1, Figures A.1-A.5 | `_descriptive_date/figuri/` |

Forecasts of every model (mean, quantiles, CRPS, log score by day and hour) are in
`XX/03_prognoze/*.npz`.

## Names used in the code

Identifiers, options, folders and column names are in Romanian.

| Romanian | English |
|---|---|
| `tara`, `tari`, `zona` | country, countries, zone |
| `zi`, `zile`, `ora`, `ore`, `an`, `ani` | day(s), hour(s), year(s) |
| `pret`, `consum`, `vant`, `solar` | price, load, wind, solar |
| `combustibili`, `gaz`, `carbune` | fuels, gas, coal |
| `hidro`, `eolian`, `fosil` | hydro, wind, fossil (generation shares) |
| `fereastra` | rolling window (days) |
| `fara` | without (series excluded for a country) |
| `cutie` | bounding box of the country (latitude, longitude) |
| `prognoze`, `prognoza_zi` | forecasts, forecast for one day |
| `extrageri`, `samanta`, `lanturi` | draws, seed, chains |
| `setari`, `laguri` | settings, lags |
| `rezultate`, `tabele`, `figuri` | results, tables, figures |
| `date_pregatite`, `baza_XX_pregatita.csv` | prepared data |
| `in_esantion` | in sample |
| `analize_suplimentare` | robustness variants |
| `jurnal`, `rezumat`, `raport` | log, summary, report |
| `valori`, `rapoarte` | levels, ratios |
| `principal` | main (the 24 main models) |
| `sambata`, `duminica` | Saturday, Sunday |
| `GATA.txt` | marker written when a country is finished |
| `goluri` | gaps (missing values) |
| `pe_ani`, `pe_ore` | by year, by hour |
| `cel_mai_bun`, `castig`, `mediana` | best, gain, median |
| `esantion intreg`, `perioada de evaluare` | full sample, evaluation period |

Model groups in the output files: `principal` (main), `Minnesota (nota 11)`, `Laguri exogene (nota 10)`
(lags of the exogenous variables), `Trend (nota 9)`, `Subseturi combustibili (nota 17)` (subsets of
fuels), `Sensibilitate lambda` (prior tightness). The notes refer to the footnotes of Gianfreda,
Ravazzolo and Rossini (2020).

## Licence and citation

TODO
