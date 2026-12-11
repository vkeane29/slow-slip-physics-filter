# Physics-based filtering of slow slip

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25021601.svg)](https://doi.org/10.5281/zenodo.25021601)

Code for *Isolating Predictable Subduction Dynamics from Noise using Physics-Based Filtering* (Keane, Poulet and Veveakis).

A two-mode thermo-poro-mechanical model is fitted to GNSS displacement in eleven subduction margins, between transitions picked
from the GNSS alone. The fits are used to reconstruct phase spaces, forecast displacement and test the earthquake rate during slow slip.
The fits, phase spaces and forecasts of every station are shown on the [Slow Slip Atlas](https://vkeane29.github.io/Slow-Slip-Atlas/)
([doi:10.5281/zenodo.25021611](https://doi.org/10.5281/zenodo.25021611)).

## Reproduce the paper

Run from the repository root.

```sh
pip install -r requirements.txt
sh run_all.sh             # GNSS data, physics filter, forecasts
sh run_paper_tests.sh     # every table and test in the paper
```

The cleaned GNSS series, fits and forecasts used in the paper are archived on Zenodo
([doi:10.5281/zenodo.25021733](https://doi.org/10.5281/zenodo.25021733)). NGL and GeoNet reprocess their solutions, so a
new download differs slightly. To reproduce the published numbers, copy the archived `data/` folder into the repository and run
`SKIP_DOWNLOAD=1 sh run_all.sh`.

Fits use fifteen Differential Evolution runs per segment, and the forecasts and overfitting controls refit many segments, so a full
run takes several days on a desktop. `JOBS` sets the number of parallel jobs and `N` the number of runs. Tested with Python 3.7,
NumPy 1.21, SciPy 1.7, pandas 1.3, scikit-learn 1.0, Matplotlib 3.5 and netCDF4 1.6.

## Layout

| Folder | Contents | Writes |
|---|---|---|
| `config/` | stations, coordinates, data source, threshold fractions, GISB earthquakes | |
| `gnss/` | `download_clean.py`: NGL and GeoNet positions, trend and seasonal terms removed | `data/<region>/clean/` |
| `physics_filter/` | the filter (Section 2) | |
| `forecasting/` | `forecast.py`: rolling forecasts of the two latest transitions, without lookahead | `results/forecasts/` |
| `paper_tests/` | the tests reported in the paper | `results/paper/` |
| `figures/` | data and plot scripts of every figure | `figures/output/` |

### Physics filter

| File | Contents | Writes |
|---|---|---|
| `model.py` | red and black modes from the strain rates, two-mode model, misfit, bounds | |
| `modes/` | strain rates of the red ($Gr$ 1.1e-6), black ($Gr$ 2.5e-6) and ALBH modes | |
| `series.py` | paths, region settings, GNSS series | |
| `transitions.py` | transitions picked from the displacement | |
| `threshold.py` | threshold fraction per region | `config/thresholds.json` |
| `fit.py` | two-mode fit of each segment between transitions | `results/fits/` |
| `phase_space.py` | delay embedding and PCA | `results/phase/` |

### Paper tests

| Script | Test | Paper |
|---|---|---|
| `filter/gr_sweep.py` | limit cycles against $Gr$ | Table S1 |
| `filter/noise.py` | noise and spectral index | Table S3 |
| `filter/recurrence.py` | median interval against threshold, published recurrence | Table 1, Table S5, Fig. S1 |
| `filter/cascadia.py` | single-mode fit of Cascadia | Section 3.1, Text S3 |
| `filter/controls.py` | fits at random transitions | Table S7, Fig. S14 |
| `filter/fit_table.py` | fit quality at every station | Table S12 |
| `filter/jitter.py` | fits with every transition moved by up to ±15 to ±240 days | Text S6 |
| `seismicity/catalogs.py` | earthquake, tremor, Slab2 and plate-boundary data | |
| `seismicity/hikurangi_earthquakes.py` | Hikurangi transitions and M5+ earthquakes | Table S6 |
| `seismicity/rates.py` | earthquake rates during releases | Tables S8–S10 |
| `seismicity/phi.py` | modal weight at the earthquakes | Text S7 |
| `seismicity/tremor.py` | Cascadia tremor during releases | Fig. S13 |
| `forecasting/skill.py` | forecasts against random futures | Section 5, Table S11 |
| `forecasting/timing.py` | timing of the drops in the forecasts | Text S8 |
| `forecasting/factors.py` | forecast skill against record length, noise and trench distance | Text S8 |
| `forecasting/norms.py` | forecast quality norms: amplitude, recurrence, release occurrence and timing | Section 5, Table S13 |
| `tools.py` | margins, catalogs, declustering, release-window rates | |

### Figures

Each figure has a data script that saves what is plotted (`figures/output/*.npz`, `*.csv`) and a plot script that reads it.

| Script | Figure |
|---|---|
| `fig1_data.py`, `fig1_plot.py`, `fig1_signal.py` | Fig. 1B and the inset of Fig. 1A |
| `fig_map_data.py`, `fig_map_plot.py` | Fig. 1C (downloads Natural Earth coastlines and PB2002 plate boundaries to `data/basemap/`) |
| `fig2_data.py`, `fig2_plot.py` | Fig. 2 |
| `fig3_data.py`, `fig3_plot.py` | Fig. 3 |
| `fig4_data.py`, `fig4_plot.py` | Fig. 4 |
| `fig5_data.py`, `fig5_plot.py` | Fig. 5 |
| `fig6_data.py`, `fig6_plot.py nz_all`, `fig6_plot.py other` | Figs. 6 and 7 |
| `figS_fits_data.py`, `figS_fits_plot.py` | Figs. S2–S12 |
| `figS_tests_plot.py` | Figs. S1, S13 and S14 |
| `style.py` | shared colors and the phase space panel |

## Funding

Supported by the U.S. National Science Foundation (NSF Projects CMMI-2042325 and 2332069).
