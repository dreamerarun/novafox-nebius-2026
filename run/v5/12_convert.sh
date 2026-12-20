#!/usr/bin/env bash
# Rebuild every training set for v5 (CPU only, several hours). SAFE TO STOP AND RE-RUN: finished files and finished
# training sets are skipped, a half-written one is redone. Progress prints every 20 files.
#  * --hold-sec 1.5     : each demo ends with 1.5 s of standing still (v5 scores strictly: the result must hold 1 s)
#  * --exterior-mix 0.5 : half of the MolmoSpaces episodes show a randomly placed camera as image.exterior (v5 shuffles
#                         the two shoulder cameras)
#  * RoboLab demos only from tasks that no evaluation uses.
# Output GR00T sets: ~/groot-data/datasets/fam5_{pick,pnp,color,nextto,open,close} and robolab_gen5.
# Finished when it prints ALL CONVERTED (13_train.sh checks for it).
set -euo pipefail
P=~/groot-data/positronic/fam5; G=~/groot-data/datasets; M=~/molmobot-data
STATIC=~/.cache/positronic/s3/positronic-public/positronic-public/datasets/molmo-pick-demos/v1/000000000000/000000000006/static.json
OPTS="--hold-sec 1.5 --exterior-mix 0.5 --workers 14"
rm -f $G/.fam5_converted
mkdir -p ~/molmo-datagen3 ~/molmo-datagen4
cd ~/positronic
conv() { out=$1; shift; srcs=(); for s in "$@"; do srcs+=(--src "$s"); done
  echo "[$(date +%T)] converting -> $out"
  uv run --extra lerobot_0_3_3 --with h5py python ~/novafox/tools/molmobot_to_positronic.py "${srcs[@]}" --out "$out" \
    --static "$STATIC" $OPTS 2>/dev/null | grep -aE "source files|files:|DONE"; }
conv $P/pick   $M/FrankaPickOmniCamConfig/part0/train
conv $P/pnp    $M/FrankaPickAndPlaceOmniCamConfig/part0/train $M/FrankaPickAndPlaceOmniCamConfig_ObjectBackfill/part0/train
conv $P/color  $M/FrankaPickAndPlaceColorOmniCamConfig/part0/train
conv $P/nextto $M/FrankaPickAndPlaceNextToOmniCamConfig/part0/train
for t in open close; do
  dirs=$(find ~/molmo-datagen ~/molmo-datagen2 ~/molmo-datagen3 ~/molmo-datagen4 -path "*/$t/*" -name '*.h5' -not -path '*/debug/*' -printf '%h\n' | xargs -n1 dirname | sort -u)
  conv $P/$t $dirs
done
# RoboLab demos: hard-link only the tasks that no evaluation uses into one folder.
R=~/novafox/robolab_datagen/train_v5; rm -rf "$R"; mkdir -p "$R"
python3 - "$R" <<'PY'
import json, os, subprocess, sys
ev = set(json.load(open(os.path.expanduser('~/novafox/evalsets/robolab_eval_all.json'))))
for run in ('big', 'big2'):   # big2 = 10 Dec top-up (23_equalize_data.sh)
    big = os.path.expanduser(f'~/novafox/robolab_datagen/{run}')
    if not os.path.isdir(big): continue
    for t in sorted(os.listdir(big)):
        p = os.path.join(big, t)
        if os.path.isdir(p) and t.endswith('Task'):
            if t in ev: print('skip (evaluation task):', t); continue
            dst = os.path.join(sys.argv[1], t if run == 'big' else f'{t}__{run}')
            subprocess.run(['cp', '-al', p, dst], check=True); print('use:', run, t)
PY
lr() { name=$1; path=$2; recipe=$3
  if [ -f $G/$name/.complete ]; then echo "$name already built"; return; fi
  rm -rf $G/$name
  echo "[$(date +%T)] building GR00T set $name (log ~/novafox/lerobot-$name.log)"
  PYTHONPATH=$HOME/novafox/tools uv run --extra lerobot_0_3_3 python -m positronic.vendors.lerobot_0_3_3.to_lerobot convert \
    --dataset=@positronic.cfg.ds.transform --dataset.base=@positronic.cfg.ds.local_all --dataset.base.path=$path \
    "--dataset.transforms=[\"$recipe\"]" --output_dir=$G/$name --num_workers=6 > ~/novafox/lerobot-$name.log 2>&1
  python3 -c "import json; d=json.load(open('$G/$name/meta/info.json')); print('$name', d['total_episodes'], 'eps')"
  touch $G/$name/.complete; }
for f in pick pnp nextto; do lr fam5_$f $P/$f @positronic.vendors.gr00t.recipes.droid_molmo & done; wait
for f in color open close; do lr fam5_$f $P/$f @positronic.vendors.gr00t.recipes.droid_molmo & done
lr robolab_gen5 $R @novafox_recipes.droid_robolab & wait
for n in fam5_pick fam5_pnp fam5_color fam5_nextto fam5_open fam5_close robolab_gen5; do
  [ -f $G/$n/.complete ] || { echo "MISSING $n - re-run this script"; exit 1; }
done
touch $G/.fam5_converted
echo "ALL CONVERTED - next: ./13_train.sh"
