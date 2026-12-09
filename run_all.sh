#!/bin/sh
JOBS=${JOBS:-8}; export N=${N:-15}
REGIONS="$*"; [ -z "$REGIONS" ] && REGIONS=$(python -c "import json; print(' '.join(json.load(open('config/regions.json'))))")
mkdir -p results
[ -z "$SKIP_DOWNLOAD" ] && python -m gnss.download_clean $REGIONS
python -m physics_filter.threshold $REGIONS
python -c "
from physics_filter.series import series
for r in '$REGIONS'.split():
    for s in series(r): print(r, s['key'])" > results/series.txt
xargs -P $JOBS -L 1 sh -c 'python -m physics_filter.fit $0 $1 $N' < results/series.txt
python -m physics_filter.phase_space $REGIONS
xargs -P $JOBS -L 1 sh -c 'python -m forecasting.forecast $0 $1' < results/series.txt
