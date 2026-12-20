#!/usr/bin/env bash
# Continue our best model (nf_big2, behind big2_w05 = 0.453 on the old eval) on the v5 data: held endings + mixed
# exterior views. Shares (alpha=0, equal per listed set): pick 2, pnp 2, color 1, nextto 1, open 1, close 1, robolab 2.
# 10000 steps ~ 4 h, 20000 ~ 8 h.
# No temperature guard (removed at the user's request, 5 Dec): training runs straight to the end.
set -euo pipefail
STEPS=${1:-20000}
EXP=${EXP:-nf_v5}                                              # run name: a new one never overwrites an old run
BASE_CK=${BASE_CK:-/data/checkpoints/nf_big2/checkpoint-20000}  # model to continue from
[ -f ~/groot-data/datasets/.fam5_converted ] || { echo "Training data not ready: run ./12_convert.sh until it prints ALL CONVERTED."; exit 1; }
cd ~/positronic/docker
D=/data/datasets
X="$D/fam5_pick,$D/fam5_pnp,$D/fam5_pnp,$D/fam5_color,$D/fam5_nextto,$D/fam5_open,$D/fam5_close,$D/robolab_gen5,$D/robolab_gen5"
docker compose run --rm -v "$HOME/groot-data:/data" \
  -v "$HOME/novafox/tools/gr00t_patch/train.py:/positronic/positronic/vendors/gr00t/train.py:ro" \
  -e UV_NO_DEV=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e GROOT_PATCH_MISTRAL=1 -e WANDB_MODE=offline \
  groot-train --input_path=$D/fam5_pick --extra_input_paths=$X --ds_weights_alpha=0 \
  --base_model=$BASE_CK \
  --output_path=/data/checkpoints --exp_name=$EXP --learning_rate=2.5e-5 --num_train_steps=$STEPS --save_steps=5000 \
  2>&1 | tee ~/novafox/train-$EXP.log
