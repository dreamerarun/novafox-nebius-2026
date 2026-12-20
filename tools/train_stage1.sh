#!/usr/bin/env bash
# Stages 1 and 2: fine-tune GR00T N1.7 DROID on the first-round sets (fam2_*): 30000 steps (nf_big),
# then 20000 more from its last checkpoint (nf_big2).
set -euo pipefail
cd ~/positronic/docker
D=/data/datasets
X="$D/fam2_pick,$D/fam2_pnp,$D/fam2_pnp,$D/fam2_color,$D/fam2_nextto,$D/fam2_open,$D/fam2_close"
train() { # name steps lr [extra args]
  name=$1; steps=$2; lr=$3; shift 3
  docker compose run --rm -v "$HOME/groot-data:/data" \
    -v "$HOME/novafox/tools/gr00t_patch/train.py:/positronic/positronic/vendors/gr00t/train.py:ro" \
    -e UV_NO_DEV=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e GROOT_PATCH_MISTRAL=1 -e WANDB_MODE=offline \
    groot-train --input_path=$D/fam2_pick --extra_input_paths=$X --ds_weights_alpha=0 \
    --output_path=/data/checkpoints --exp_name=$name --learning_rate=$lr --num_train_steps=$steps --save_steps=5000 "$@"
}
train nf_big 30000 5e-5
train nf_big2 20000 2.5e-5 --base_model=/data/checkpoints/nf_big/checkpoint-30000
