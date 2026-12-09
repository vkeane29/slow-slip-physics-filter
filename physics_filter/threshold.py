"""Threshold fraction per region from the GNSS data alone (Section 2.3, Text S4).

The fraction is the smallest one at which the median interval between transitions levels off.
Regions already in config/thresholds.json are kept unless --redo is given.

    python -m physics_filter.threshold [--redo] [region ...]   -> config/thresholds.json
"""
import json
import sys

from physics_filter.series import CONFIG, regions, series, thresholds
from physics_filter.transitions import plateau


def main():
    redo = '--redo' in sys.argv
    chosen = [a for a in sys.argv[1:] if a != '--redo']
    fractions = thresholds()
    for region in (chosen or list(regions())):
        if region in fractions and not redo:
            continue
        all_series = series(region)
        if not all_series:
            continue
        fractions[region] = plateau(all_series)[0]
        print(f'{region:14s} series {len(all_series):2d}  plateau {fractions[region]}', flush=True)
    with open(f'{CONFIG}/thresholds.json', 'w') as f:
        json.dump(fractions, f, indent=1)


if __name__ == '__main__':
    main()
