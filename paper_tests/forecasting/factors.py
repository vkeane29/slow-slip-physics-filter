"""One-year forecast skill per series against record length, number of segments, noise and distance to
the trench (Text S8). The trench is the nearest subduction step of PB2002 (Bird, 2003).

    python -m paper_tests.forecasting.factors   -> results/paper/forecast_factors.csv, forecast_factors_rho.csv
"""
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.stats import spearmanr

from paper_tests.tools import CATALOGS, MARGINS, OUT, distance_km, fits

FACTORS = ['years', 'segments', 'noise_mm', 'trench_km']

steps = pd.read_fwf(f'{CATALOGS}/pb2002/steps.dat', colspecs=[(12, 20), (21, 28), (29, 37), (38, 45), (92, 95)],
                    header=None, names=['lon0', 'lat0', 'lon1', 'lat1', 'kind'])
steps = steps[steps.kind == 'SUB']
along = np.linspace(0, 1, 11)[:, None]
trench_lat = (steps.lat0.values + along * (steps.lat1.values - steps.lat0.values)).ravel()
trench_lon = (steps.lon0.values + along * (steps.lon1.values - steps.lon0.values)).ravel()

skill = pd.read_csv(f'{OUT}/forecast_skill.csv').query('H == 365')
rows = []
for region, (name, _) in MARGINS.items():
    for f in fits(region):
        s = skill[(skill.region == region) & (skill.key == f['key'])]
        if not len(s):
            continue
        u = f['u']
        rows.append(dict(margin=name, key=f['key'], years=f['t'][-1] - f['t'][0], segments=len(f['onsets']) + 1,
                         noise_mm=np.std(u - median_filter(u, 31)),
                         trench_km=distance_km(*f['coords'], trench_lat, trench_lon).min(),
                         physics=100 * s['physics model|pct'].mean(), raw=100 * s['raw|pct'].mean()))
table = pd.DataFrame(rows)
table['gain'] = table.raw - table.physics
table.round(3).to_csv(f'{OUT}/forecast_factors.csv', index=False)

groups = [('all', table), ('without Hikurangi', table[table.margin != 'Hikurangi'])]
correlations = []
for group, d in groups:
    for target in ['physics', 'gain']:
        for factor in FACTORS:
            rho, p = spearmanr(d[factor], d[target])
            correlations.append(dict(group=group, skill=target, factor=factor, n=len(d), rho=round(rho, 2), p=round(p, 3)))
result = pd.DataFrame(correlations)
result.to_csv(f'{OUT}/forecast_factors_rho.csv', index=False)
print(result.to_string(index=False))
