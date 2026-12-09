#!/bin/sh
JOBS=${JOBS:-8}
python -m paper_tests.seismicity.catalogs
python -m paper_tests.filter.gr_sweep
python -m paper_tests.filter.noise
python -m paper_tests.filter.recurrence
python -m paper_tests.filter.cascadia
python -c "
from paper_tests.tools import MARGINS, fits
for r in MARGINS:
    for f in fits(r):
        for s in range(6): print('shared', r, f['key'], s)
        for s in range(4): print('segments', r, f['key'], s)" > results/control_jobs.txt
xargs -P $JOBS -L 1 python -m paper_tests.filter.controls < results/control_jobs.txt
python -m paper_tests.filter.controls summary
python -m paper_tests.filter.fit_table
python -m paper_tests.seismicity.rates
python -m paper_tests.seismicity.phi
python -m paper_tests.seismicity.hikurangi_earthquakes
python -m paper_tests.seismicity.tremor
python -m paper_tests.forecasting.skill
python -m paper_tests.forecasting.factors
python -m paper_tests.forecasting.timing
