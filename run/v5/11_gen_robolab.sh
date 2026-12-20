#!/usr/bin/env bash
# Scripted RoboLab demos on tasks that NO evaluation uses (gen.py now refuses the old 40 + v5 stage_2 + lab_v5 tasks:
# ~/novafox/evalsets/robolab_eval_all.json). One Isaac process, ~10-20 min per task.
# Usage: ./11_gen_robolab.sh            (all 29 allowed tasks; optional, the rest of the pipeline works without it)
set -euo pipefail
D=~/novafox/robolab_datagen
ALLOWED=$(python3 - <<'PY'
import json, os
ev = set(json.load(open(os.path.expanduser('~/novafox/evalsets/robolab_eval_all.json'))))
ts = open(os.path.expanduser('~/novafox/robolab_datagen/tasks_A.txt')).read().split() + open(os.path.expanduser('~/novafox/robolab_datagen/tasks_B.txt')).read().split()
done = {'AnimalsInBinTask', 'BagelsOnPlateTask', 'BananasInCrateTask'}   # already generated (or not workable)
print(' '.join(t for t in ts if t not in ev and t not in done))
PY
)
echo "tasks: $ALLOWED"
$D/run_big.sh $D/big 80 5 $ALLOWED
# New demos: make 12_convert.sh rebuild the RoboLab training set (the MolmoSpaces sets stay as they are).
rm -f ~/groot-data/datasets/robolab_gen5/.complete ~/groot-data/datasets/.fam5_converted
echo "Demos done. Next: ./12_convert.sh (only the RoboLab set is rebuilt, ~30 min)"
