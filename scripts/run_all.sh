#!/usr/bin/env bash
# Run the whole pipeline end to end. Each stage writes PNGs to figures/ and reports to data/processed/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p logs
$PY -m pytest -q tests
$PY -u scripts/01_smoke_truecolor.py      2>&1 | tee logs/01_smoke.log
# Recon rewrites AOI in config.py. Once an AOI has been chosen, keep it (so results are reproducible)
# unless RERUN_RECON=1 is set.
if [ "${RERUN_RECON:-0}" = "1" ] || ! grep -q "^AOI_SOURCE = 'recon:" config.py; then
  $PY -u scripts/02_recon_select_aoi.py   2>&1 | tee logs/02_recon.log
else
  echo "AOI already chosen by recon (set RERUN_RECON=1 to redo it): $(grep '^AOI = ' config.py)"
fi
$PY -u scripts/03_composites.py           2>&1 | tee logs/03_composites.log
$PY -u scripts/04_labels.py               2>&1 | tee logs/04_labels.log
$PY -u scripts/05_baseline.py             2>&1 | tee logs/05_baseline.log
$PY -u scripts/06_synthetic_harness.py    2>&1 | tee logs/06_synthetic.log
$PY -u scripts/07_tiling_split.py         2>&1 | tee logs/07_split.log
$PY -u scripts/08_train_unet.py --profile 2>&1 | tee logs/08_profile.log
$PY -u scripts/08_train_unet.py           2>&1 | tee logs/08_train.log
$PY -u scripts/09_change_compare.py       2>&1 | tee logs/09_compare.log
$PY -u scripts/10_map_gallery.py          2>&1 | tee logs/10_map.log
$PY -u scripts/11_validate_inpe.py        2>&1 | tee logs/11_validate.log
