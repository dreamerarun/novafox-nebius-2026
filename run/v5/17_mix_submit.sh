#!/usr/bin/env bash
# Average two already-blended models' weights (WiSE-style), then upload and submit. No training, ~1.5 h (upload).
# Usage: ./17_mix_submit.sh <new name> <model A dir> <model B dir> [share of B, default 0.5]
#   e.g. ./17_mix_submit.sh mix_r_rl ~/novafox/ckpt/v5r_w05 ~/novafox/ckpt/v5rl_w05
set -euo pipefail
NAME=$1; A=$2; B=$3; W=${4:-0.5}
[ -d ~/novafox/ckpt/$NAME ] && { echo "~/novafox/ckpt/$NAME exists - pick a new name"; exit 1; }
cd ~/positronic
uv run --no-project --with torch --with safetensors --with numpy python ~/novafox/tools/wise_merge.py "$A" "$B" ~/novafox/ckpt/$NAME "$W"
~/novafox/run/v5/15_submit.sh "$NAME"
