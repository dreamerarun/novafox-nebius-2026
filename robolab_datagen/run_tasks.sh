#!/bin/bash
# Run gen.py for several tasks, one Isaac process at a time; stop when the GPU reaches 94 C.
# Usage: setsid nohup ./run_tasks.sh <out_dir> <episodes> <num_envs> Task1 Task2 ... > logs/run.log 2>&1 &
set -u
D=$(cd "$(dirname "$0")" && pwd)
OUT=$1; EPS=$2; NENV=$3; shift 3
mkdir -p "$OUT" "$D/logs"
for T in "$@"; do
  echo "$(date -u +%FT%TZ) START $T"
  "$D/run_isaac.sh" "$D/gen.py" --headless --task "$T" --episodes "$EPS" --num-envs "$NENV" --out "$OUT" \
      --instruction-type random --seed $RANDOM --snapshots "$OUT/snaps" ${GEN_ARGS:-} > "$D/logs/gen-$T.log" 2>&1 &
  PID=$!
  while kill -0 $PID 2>/dev/null; do
    sleep 5
    T_C=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1)
    if [ "${T_C:-0}" -ge 94 ]; then
      echo "$(date -u +%FT%TZ) GPU ${T_C} C: stopping $T (pid $PID)"
      pkill -TERM -P $PID; kill -TERM $PID; sleep 10; pkill -KILL -P $PID; kill -KILL $PID 2>/dev/null
      exit 2
    fi
  done
  echo "$(date -u +%FT%TZ) END $T: $(grep '^SUMMARY' "$D/logs/gen-$T.log" | tail -1)"
done
echo "ALL DONE"
