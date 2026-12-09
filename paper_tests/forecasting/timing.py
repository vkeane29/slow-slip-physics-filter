"""Timing of the drops in the forecasts (Text S8).

For every forecast, the predicted drop is the first steep fall in the one-year forecast. Its distance to the
true transition is compared with the same lead times shuffled among the forecasts of a margin.

    python -m paper_tests.forecasting.timing   -> results/paper/forecast_timing.csv
"""
import os

import numpy as np
import pandas as pd

from physics_filter.series import DAYS, RESULTS
from paper_tests.tools import MARGINS, OUT, fits

N_SHUFFLES = 2000

rows = []
for region, (name, _) in MARGINS.items():
    paths = [f"{RESULTS}/forecasts/{region}_{f['key']}.csv" for f in fits(region)]
    paths = [p for p in paths if os.path.exists(p)]
    if not paths:
        continue
    forecasts = pd.concat([pd.read_csv(p) for p in paths])
    for label, d in forecasts.groupby('series'):
        d = d.dropna(subset=['predicted'])
        start = d.target.values - d.days_before.values / DAYS
        lead = d.predicted.values - start
        error = np.median(np.abs(d.predicted.values - d.target.values)) * DAYS
        rng = np.random.default_rng(0)
        shuffled = [np.median(np.abs(start + rng.permutation(lead) - d.target.values)) * DAYS for _ in range(N_SHUFFLES)]
        rows.append(dict(margin=name, series=label, forecasts=len(d), transitions=d.groupby(['station', 'target']).ngroups,
                         median_error_days=round(error), shuffled_days=round(np.median(shuffled)),
                         p=round(float(np.mean(np.array(shuffled) <= error)), 3)))
result = pd.DataFrame(rows)
result.to_csv(f'{OUT}/forecast_timing.csv', index=False)
print(result.to_string(index=False))
