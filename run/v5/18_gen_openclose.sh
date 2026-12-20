#!/usr/bin/env bash
# More drawer/door demos (our #1 failure: ~10 drawer tasks fail across both sims, 0/2 on the real robot).
# MolmoSpaces scripted open + close on NEW training houses (160-299) of the three scene sets the competition's
# open/close benchmarks use. Training houses only (the config refuses any other split). CPU-heavy, ~6-9 h.
# Safe to stop with Ctrl-C: what is written stays usable. Output ~/molmo-datagen3/<scenes>/{open,close}.
set -uo pipefail
C=~/.cache/positronic/molmospaces/src; cd $C
export MLSPACES_ASSETS_DIR=~/molmospaces/assets MLSPACES_CACHE_DIR=~/molmospaces/cache MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONPATH=$C:$HOME/novafox/datagen NOVAFOX_DATAGEN_HOUSES=${HOUSES:-160-299} NOVAFOX_DATAGEN_SAMPLES=4 NOVAFOX_DATAGEN_WORKERS=${NOVAFOX_DATAGEN_WORKERS:-6}
for S in procthor-10k holodeck-objaverse procthor-objaverse; do
  echo "[$(date +%T)] $S: open + close"
  ( NOVAFOX_DATAGEN_SCENES=$S NOVAFOX_DATAGEN_OUT=~/molmo-datagen3/$S .venv/bin/python -m molmo_spaces.data_generation.main novafox_datagen:NovaFoxFrankaOpen  > ~/novafox/datagen3-$S-open.log 2>&1 ) &
  ( NOVAFOX_DATAGEN_SCENES=$S NOVAFOX_DATAGEN_OUT=~/molmo-datagen3/$S .venv/bin/python -m molmo_spaces.data_generation.main novafox_datagen:NovaFoxFrankaClose > ~/novafox/datagen3-$S-close.log 2>&1 ) &
  wait
  grep -a -h "Success count" ~/novafox/datagen3-$S-open.log ~/novafox/datagen3-$S-close.log | tail -2
done
# Make 12_convert.sh rebuild only the open/close training sets with the new demos.
rm -f ~/groot-data/datasets/fam5_open/.complete ~/groot-data/datasets/fam5_close/.complete ~/groot-data/datasets/.fam5_converted
echo "Done. Next: ./12_convert.sh"
