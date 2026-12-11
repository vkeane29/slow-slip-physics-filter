"""Data for Fig. 5: earthquake rate ratio during releases and its p-value for each margin, shallow to deep.

Brittle tests as in Section 4 (near-station at Mc, the slow slip patch where it is mapped, Manta within 30 days of a
transition) and the deep-margin responses in low-frequency events (Bungo) and tremor (Cascadia, median of the eight
stations and the largest p).

    python -m figures.fig5_data   -> figures/output/fig5_data.csv, fig5_data_one_per_margin.csv
"""
import pandas as pd

from physics_filter.series import RESULTS

P = f'{RESULTS}/paper'
brittle = pd.read_csv(f'{P}/brittle_rates.csv')
depth = pd.read_csv(f'{P}/depth_rates.csv')
patch = pd.read_csv(f'{P}/hikurangi_patch.csv')
tremor = pd.read_csv(f'{P}/cascadia_tremor.csv')


def first(margin, target='near-station'):
    row = brittle[(brittle.margin == margin) & (brittle.target == target)].iloc[0]
    return row.ratio, row.p, row.quakes


rows = []
for label, depth_class, kind, (ratio, p, n) in [
        ('Hikurangi, near stations', 'shallow', 'brittle', first('Hikurangi')),
        ('Hikurangi, slow slip patch', 'shallow', 'brittle', tuple(patch.iloc[0][['ratio', 'p', 'quakes']])),
        ('Boso, slow slip patch', 'shallow', 'brittle', first('Boso', 'slow slip patch')),
        ('Manta, within 30 d', 'shallow', 'brittle', first('Manta', 'near-station, within 30 d of a transition')),
        ('Kapiti/Manawatu', 'deep', 'brittle', first('Kapiti/Manawatu')),
        ('Bungo Channel', 'deep', 'brittle', first('Bungo Channel')),
        ('Yaeyama', 'deep', 'brittle', first('Yaeyama')),
        ('Cook Inlet', 'deep', 'brittle', first('Cook Inlet')),
        ('Cascadia', 'deep', 'brittle', first('Cascadia'))]:
    rows.append(dict(label=label, depth=depth_class, kind=kind, ratio=ratio, p=p, quakes=int(n)))

for _, r in depth[depth.margin == 'Bungo Channel LFE'].iterrows():
    rows.append(dict(label=f'Bungo Channel, low-frequency {r.depth} km', depth='deep', kind='slow', ratio=r.ratio, p=r.p, quakes=int(r.quakes)))
rows.append(dict(label='Cascadia, tremor', depth='deep', kind='slow', ratio=tremor.ratio.median(), p=tremor.p.max(), quakes=int(tremor.quakes.sum())))

out = pd.DataFrame(rows)
out.to_csv('figures/output/fig5_data.csv', index=False)
print(out.to_string(index=False))

ratio, p, n = first('Manta')
manta = dict(label='Manta', depth='shallow', kind='brittle', ratio=ratio, p=p, quakes=int(n))
one = out[~out.label.isin(['Hikurangi, slow slip patch', 'Manta, within 30 d'])]
one = pd.concat([one.iloc[:2], pd.DataFrame([manta]), one.iloc[2:]], ignore_index=True)
one.to_csv('figures/output/fig5_data_one_per_margin.csv', index=False)
print(one.to_string(index=False))
