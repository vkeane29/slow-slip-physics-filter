"""Data for the forecast figures: for each chosen transition, the daily displacement, the raw, Savitzky-Golay and
physics-filter histories at the last forecast start, the one-year forecasts issued every 10 days from 100 days
before the transition, and the phase space of the physics filter with its forecasts in the same PCA frame.

    python -m figures.fig6_data   -> figures/output/fig6_data_<set>.npz
"""
import numpy as np
from sklearn.decomposition import PCA

from physics_filter.phase_space import embed as delay_vectors
from physics_filter.series import DAYS, RESULTS

SETS = {
    'nz': [('nz', 'MAHI', 2024.83), ('nz', 'CNST', 2024.83), ('nz', 'PAWA', 2024.52)],
    'nz_all': [('nz', 'CKID', 2025.19), ('nz', 'CNST', 2024.83), ('nz', 'GISB', 2024.79), ('nz', 'KOKO', 2024.88),
               ('nz', 'MAHI', 2024.83), ('nz', 'PAWA', 2024.52), ('nz', 'PORA', 2022.78)],
    'other': [('nz_south', 'DNVKE', 2019.74), ('boso', 'I044@post', 2023.54), ('cook_inlet', 'AC11S', 2022.28),
              ('nicoya', 'HUA2W@post', 2025.17), ('guerrero', 'TNATS', 2026.12), ('guerrero', 'TNMQS', 2026.21),
              ('oaxaca', 'OXPES', 2017.98)],
    'test': [('bungo', 'J449', 2018.95), ('yaeyama', 'J750', 2025.77), ('boso', 'J227@pre', 2004.33),
             ('oaxaca', 'TNNXS', 2023.19), ('oaxaca', 'OAX2S', 2017.45)],
}
LABELS = ['physics', 'savgol', 'raw']

for name, cases in SETS.items():
    out = {}
    for i, (region, key, T) in enumerate(cases):
        path = f'{RESULTS}/forecasts/traj/{region}_{key}_T{T:.2f}.npz'
        z = np.load(path)
        out.update({f'{i}_region': region, f'{i}_key': key, f'{i}_T': float(z['T']), f'{i}_starts': z['starts'],
                    f'{i}_day': z['g'], f'{i}_U': z['U'],
                    f'{i}_days_before': np.round((float(z['T']) - z['starts']) * DAYS)})
        fit = np.load(f'{RESULTS}/fits/{region}/{key}.npz')
        out[f'{i}_onsets'] = fit['onsets']
        out[f'{i}_observed'] = fit['t']
        for j, label in enumerate(LABELS):
            out[f'{i}_{label}_history'] = z[f'xlast{j}']
            out[f'{i}_{label}_tp'] = z[f'tp{j}']
            out[f'{i}_{label}_P'] = z[f'P{j}'][:, :, 0]
        lag = int(z['lag0'])
        history = delay_vectors(z['xlast0'], lag)
        pca = PCA(3).fit(history)
        signs = np.sign([np.corrcoef(history[:, 0], c)[0, 1] for c in pca.transform(history).T])
        out[f'{i}_pcs_history'] = pca.transform(history) * signs
        out[f'{i}_pcs_forecast'] = np.stack([pca.transform(p) * signs for p in z['P0']])
        print(name, region, key, round(float(z['T']), 2))
    np.savez(f'figures/output/fig6_data_{name}.npz', n=len(cases), **out)
