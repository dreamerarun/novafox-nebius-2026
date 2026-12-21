# NovaFox: Nebius × Positronic Physical AI Competition

Code and method write-up for team NovaFox, a finalist on the real Franka arm.

**Team:** NovaFox (three members)

**Submission this code builds:** `mix_r_rl`, policy image digest
`sha256:76d80423b94171b9ccbc193a8c5fae70b6912b8047941f57b1862c45b9ba413c`,
competition `sim_stage_2_v5`.

## Summary

We fine-tuned NVIDIA GR00T N1.7 DROID on simulated demonstrations, blended each fine-tune with the original
model (WiSE-FT), then averaged two of the blends.

```
GR00T N1.7 DROID (base)
  └─ nf_big   30k steps, round-1 data (lr 5e-5)
      └─ nf_big2   +20k steps, round-1 data (lr 2.5e-5)
          ├─ run A   +20k steps, round-2 data ─ blend 50/50 with base = v5r_w05  ┐
          └─ run B   +20k steps, round-2 data ─ blend 50/50 with base = v5rl_w05 ┴─ average 50/50 = mix_r_rl
```

## Data

| Source | Content |
|---|---|
| MolmoBot demonstrations (Allen AI) | Franka pick, pick-and-place, colour, next-to |
| MolmoSpaces scripted generation (ours) | open and close, training houses only |
| RoboLab scripted demonstrations (ours, round 2) | top-down pick-and-place on tasks no evaluation uses |

Sampling is equal per listed dataset (`ds_weights_alpha=0`); a dataset listed twice gets double weight.
Round 2 weights: pick 2, pick-and-place 2, colour 1, next-to 1, open 1, close 1, RoboLab 2.

Two changes made for the round-2 data:

- **Held endings:** each demonstration ends with 1.5 s of standing still, because scoring requires the result
  to hold.
- **Camera mixing:** half of the MolmoSpaces episodes use a randomly placed exterior camera, because the
  evaluation shuffles the shoulder cameras.

RoboLab's arm reaches a commanded joint target about 0.2 s late, so its recipe uses `action_lead_sec=0.2`
(`tools/novafox_recipes.py`).

## Weight blending

`tools/wise_merge.py` computes `(1 - alpha) * A + alpha * B` over the checkpoint tensors.
Blending with the base model restored general skills that the fine-tune alone had lost.

## Simulation results

`mix_r_rl`, five scored runs up to 11 December: totals 0.514, 0.473, 0.503, 0.455, 0.532
(mean 0.495). The same model varies by several hundredths between runs.

| Model | Total |
|---|---|
| Fine-tune on a longer schedule, old data (`big2_w05`) | 0.440 |
| Round-2 data (`v5_w05`, best of two runs) | 0.501 |
| `mix_r_rl` (best of five runs) | 0.532 |

## What did not help

- A blend ratio of 0.4 in place of 0.5.
- Co-training with real DROID data (lower on local scoring).
- Adding more single-step open and close demonstrations: drawer tasks changed little and others dropped.
- Unfreezing the vision encoder: no clear gain.
- Equal sampling weight for all seven datasets after a data top-up: lower score.

Our weakest tasks were flipping, stacking, drawers and lids.

## Reproducing

The scripts expect this repository at `~/novafox`, a
[positronic](https://github.com/Positronic-Robotics/positronic) checkout at `~/positronic`, and data under
`~/groot-data` and `~/molmobot-data`. These are the working scripts from the competition, not a one-command
pipeline. Downloading the MolmoBot data and building the round-1 `fam2_*` sets are not scripted here: they use
`tools/molmobot_to_positronic.py` followed by positronic's `to_lerobot convert` with the `droid_molmo` recipe.

1. Build the round-1 sets, then run `tools/train_stage1.sh`.
2. Generate data: `run/v5/18_gen_openclose.sh`, `run/v5/11_gen_robolab.sh`.
3. `run/v5/12_convert.sh`
4. `EXP=run_a run/v5/13_train.sh`, then `EXP=run_b run/v5/13_train.sh`
5. Blend each with the base model: `run/v5/16_blend_submit.sh <name> <checkpoint>`
6. Average the two: `run/v5/17_mix_submit.sh mix <blend A> <blend B>`

Steps 5 and 6 also upload and submit; set `REPO` and `BASE_IMAGE` first.

## Rebuilding the submission image

The submitted image is our v1 image plus one layer holding the `mix_r_rl` checkpoint.

1. Base image, pinned by digest (GR00T N1.7 DROID serving, built from positronic's
   `docker/Dockerfile.serve-gr00t-n17-droid` at main of 2026-11-20):
   `docker.io/arunmurugesan0110/novafox-policy@sha256:0ddd1968d2f0b9a897b62962a7cd692c9d23d8057065e65dc2f25b942ee21ce3`
   (`tools/build_policy_image.sh` uses it by default).
2. Checkpoint: `checkpoint/fetch_mix_r_rl.sh <dir>` downloads the files from this repository's public release
   `mix_r_rl-checkpoint` (no login; the model shards are split into parts under 2 GB), rebuilds them and checks
   every file against `checkpoint/mix_r_rl.sha256`. The checkpoint is a fine-tune of NVIDIA GR00T N1.7 and stays
   under NVIDIA's model licence, not Apache-2.0.
3. `tools/build_policy_image.sh <dir> <tag>` adds the checkpoint layer.

Retraining from scratch will not give identical weights: training is not deterministic, the RoboLab demonstration
set grew between runs A and B, and some generation settings changed during the competition. The published
checkpoint is the exact model that was submitted.

## Licence

Code: Apache-2.0 (`LICENSE`). `tools/gr00t_patch/train.py` is a modified copy of positronic's file, and
`robolab_datagen/legacy_reset_pose.py` is vendored from NVIDIA RoboLab (Apache-2.0, header kept).
Model weights and datasets are not included and remain under their owners' licences.
