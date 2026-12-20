#!/usr/bin/env bash
# Blend a checkpoint with the base GR00T, build, upload and submit it - no local scoring (~1.5 h, mostly upload).
# Usage: ./16_blend_submit.sh <name> <checkpoint dir> [alpha]
#   e.g. ./16_blend_submit.sh v5r_w05 ~/groot-data/checkpoints/nf_v5/checkpoint-20000
set -euo pipefail
NAME=$1; CK=$2; ALPHA=${3:-0.5}
BASE=~/.cache/huggingface/hub/models--nvidia--GR00T-N1.7-DROID/snapshots/05e7cc97e40dbd33b0890c35cc0214fcb0547ab5
[ -d ~/novafox/ckpt/$NAME ] && { echo "~/novafox/ckpt/$NAME exists - pick a new name"; exit 1; }
cd ~/positronic
uv run --no-project --with torch --with safetensors --with numpy python ~/novafox/tools/wise_merge.py "$BASE" "$CK" ~/novafox/ckpt/$NAME "$ALPHA"
~/novafox/run/v5/15_submit.sh "$NAME"
