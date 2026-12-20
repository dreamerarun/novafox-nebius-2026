#!/bin/bash
# Large-scale run: like run_tasks.sh, but no snapshots. Runs each task to the end (no temperature checks: user, 5 Dec).
# Usage: run_big.sh <out_dir> <episodes> <num_envs> Task...
set -u
D=$(cd "$(dirname "$0")" && pwd)
OUT=$1; EPS=$2; NENV=$3; shift 3
mkdir -p "$OUT" "$D/logs"
for T in "$@"; do
  echo "$(date -u +%FT%TZ) START $T"
  "$D/run_isaac.sh" "$D/gen.py" --headless --task "$T" --episodes "$EPS" --num-envs "$NENV" --out "$OUT" \
      --instruction-type random --seed $RANDOM ${GEN_ARGS:-} > "$D/logs/big-$T.log" 2>&1 &
  wait $!
  echo "$(date -u +%FT%TZ) END $T: $(grep '^SUMMARY' "$D/logs/big-$T.log" | tail -1)"
done
echo "ALL DONE"
