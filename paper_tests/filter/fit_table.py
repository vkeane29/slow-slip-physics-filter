"""Fit quality at every station (Table S12), with the Cascadia single-mode and shared-parameter results.

    python -m paper_tests.filter.fit_table   -> results/paper/fit_table.csv
"""
import os

import numpy as np
import pandas as pd

from paper_tests.tools import MARGINS, OUT, fits

single_mode = pd.Series(dtype=float)
if os.path.exists(f'{OUT}/cascadia_single_mode.csv'):
    single = pd.read_csv(f'{OUT}/cascadia_single_mode.csv')
    single_mode = single[(single['shape'] == 'ALBH') & (single['step'] == '2015.70')].set_index('station').r2

shared = None
if os.path.exists(f'{OUT}/shared_control.csv'):
    shared = pd.read_csv(f'{OUT}/shared_control.csv').groupby('key').agg(picked=('r2_picked', 'first'), random=('r2_random', 'median'))

rows = []
for region, (name, _) in MARGINS.items():
    for f in fits(region):
        row = dict(margin=name, series=f['key'], r2=round(f['r2'], 2), transitions=len(f['onsets']),
                   r2_single_mode=round(single_mode.get(f['st'], np.nan), 2) if region == 'cascadia' else np.nan)
        if shared is not None and f['key'] in shared.index:
            row.update(shared_picked=round(shared.loc[f['key'], 'picked'], 2), shared_random=round(shared.loc[f['key'], 'random'], 2))
        rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(f'{OUT}/fit_table.csv', index=False)
print(table.groupby('margin', sort=False).r2.agg(['size', 'median', 'min', 'max']).round(2).to_string())
