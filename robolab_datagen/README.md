# RoboLab scripted demo generator (NovaFox prototype)

Scripted pick-and-place demonstrations on **non-competition** RoboLab tasks, written as positronic local
datasets in the same signal format as `~/novafox/tools/molmobot_to_positronic.py`, so the usual
`to_lerobot convert` + `droid_molmo` recipe turns them into GR00T training sets.

## Rules this follows

- Never for the 40 competition tasks: `gen.py` reads `~/novafox/evalsets/robolab_40.json` and exits for any
  task in it. The tasks used here were checked against that list (see "Tasks used").
- Data comes from our own runs of the public simulator, not from evaluation runs.
- One Isaac process at a time. `run_tasks.sh` runs the tasks one after the other and stops the run when the GPU
  reaches 94 C.

## How it works

`gen.py` runs in RoboLab's own Isaac venv and imports **positronic's own RoboLab env** (`env.py` of the installed
positronic tool, the same file the competition eval's env server runs) in-process, so the observations, the
cameras, the IK path (Cartesian wire command -> `pose_ik` per control step -> joint-position action) and the
success check are the eval's own.

Per batch (N scene clones in one Isaac process, `--num-envs`):

1. Reset: RoboLab's default reset, then two extra reset events of ours. (a) every object of the task's contact list
   (objects to move, destination, distractors) is moved +-6 cm in x/y and +-0.3 rad in yaw, with RoboLab's
   collision check between them. (b) the objects to move get a free yaw. An object that starts in the destination
   counts as moved; an episode with nothing left to move is skipped. Cameras, lights and background stay as in the
   eval. (The eval itself resets every object to its default pose.)
2. Plan from the task's success term: `object_in_container` -> put in, `object_on_top` -> put on;
   `logical=all` moves every listed object in turn, `any`/`choose` moves the nearest one.
3. Privileged geometry: mesh vertices of each object (USD, in the body frame) moved by the live physics pose.
4. Script (absolute eef poses at 15 Hz, min-jerk segments, speed 0.22 m/s +-25 %): above the object (top-down,
   yaw across the narrow side of the footprint) -> descend -> close (0.8 s) -> lift 6 cm -> grasp check (object rose
   >= 3 cm, else one re-try) -> lift to clear the destination -> above the destination -> lower to release height
   -> open -> retreat -> wait for the success check.
5. Every control step it streams the observation the policy would see plus joints/grip to `writer.py`
   (positronic venv), which writes the episode; the episode is kept only if RoboLab's success termination fired.

## Output format

`<out>/<Task>/s<slot>/...` (one `LocalDatasetWriter` per clone; `local_all` loads the tree). Per frame, 15 Hz:

| signal | content |
|---|---|
| `robot_state.q` | 7 arm joints, float32 (RoboLab `arm_joint_pos`, same order/zero as the URDF) |
| `robot_state.ee_pose` | FK at the `gripper` site via `urdf_fk.py`, `[x y z qw qx qy qz]` |
| `grip` | measured 0 open .. 1 closed (RoboLab `gripper_pos`, incl. its 0.05 obs noise, as in eval) |
| `target_grip` | commanded 0/1 after this frame |
| `image.exterior` | `over_shoulder_left_camera`, 1280x720 RGB (what positronic maps to EXTERIOR_IMAGE) |
| `image.wrist` | `wrist_cam`, 1280x720 RGB (WRIST_IMAGE) |
| `robot_command.q` | the 7 joint targets pose_ik commanded after this frame (extra; the recipe ignores it). Only in datasets made after 2026-11-24 10:00 UTC |
| static | `task` (instruction text of the episode's phrasing), `joint_signals`, `pose_signals`, `ee_frames`, `urdf`, `meshes` (from the molmo-pick-demos static.json), `source` (task, phrasing, seed, batch, slot) |

`--record-right` adds `image.exterior_2` (`over_shoulder_right_camera`) and renders the `wrist_left_right` set.
By default the server renders the `wrist_left` set (left exterior + wrist), the two views GR00T's `droid()` reads.

Check of the frame conventions (every frame of every episode, printed by the writer as `fk_vs_adapter`):
`FK(q)` at `gripper` equals RoboLab's eef pose converted the way the eval adapter does it
(`eef_pose * ROBOLAB_EE_FRAME.inv`) to **<= 0.002 mm / 0.0001 deg**. So `robot_state.ee_pose` is exactly what the
policy gets as `robot_state.ee_pose` at eval time. Raw RoboLab `eef_pos/eef_quat` is the Robotiq coupler frame:
FK(gripper) = eef * inv(ROBOLAB_EE_FRAME), a constant offset of 0.1368 m along the approach axis and 90 deg about it.
The robot base is at the env origin with identity rotation, so no base transform is needed. The `droid()` settings
then add their own `[0, 0, -0.155]` ee_frames offset, the same as for every other dataset.

## How to run

```bash
cd ~/novafox/robolab_datagen
# one task
setsid nohup ./run_isaac.sh gen.py --headless --task BananaInBowlTask --episodes 10 --num-envs 5 \
    --instruction-type random --seed 1 --out ~/novafox/robolab_datagen/data \
    --snapshots ~/novafox/robolab_datagen/data/snaps > logs/gen-BananaInBowlTask.log 2>&1 < /dev/null &
# several tasks, one Isaac process at a time, with the 94 C stop
setsid nohup ./run_tasks.sh ~/novafox/robolab_datagen/data 10 5 BananaInBowlTask RubiksCubeTask \
    > logs/run.log 2>&1 < /dev/null &
# contact sheet + signal-length check, read back from the datasets
cd ~/positronic && uv run --extra lerobot_0_3_3 python ~/novafox/robolab_datagen/contact_sheet.py \
    --data ~/novafox/robolab_datagen/data --out ~/novafox/robolab_datagen/contact_sheet.png \
    --eval-ref ~/evals/big_w05_robolab/shard1/000000000000/000000000008
# joint tracking lag (needs robot_command.q)
cd ~/positronic && uv run --extra lerobot_0_3_3 python ~/novafox/robolab_datagen/lag.py ~/novafox/robolab_datagen/data
# GR00T LeRobot set (tested: features and modality.json identical to ~/groot-data/datasets/fam2_pick)
cd ~/positronic && uv run --extra lerobot_0_3_3 python -m positronic.vendors.lerobot_0_3_3.to_lerobot convert \
    --dataset=@positronic.cfg.ds.transform --dataset.base=@positronic.cfg.ds.local_all \
    --dataset.base.path=$HOME/novafox/robolab_datagen/data \
    '--dataset.transforms=["@positronic.vendors.gr00t.recipes.droid_molmo"]' \
    --output_dir=$HOME/groot-data/datasets/robolab_gen --num_workers=8
```

Useful flags: `--debug` (prints each grasp plan and check; with `--snapshots` also saves the wrist/exterior frame at
each grasp check), `--rand-object` (m), `--rand-yaw` (rad), `--speed` (m/s), `--instruction-type
default|vague|specific|random`.

Files: `gen.py` (generator), `writer.py` (positronic writer, started by gen.py), `run_isaac.sh` (RoboLab venv +
positronic env modules on PYTHONPATH), `run_tasks.sh` (sequential runs + thermal stop), `contact_sheet.py`,
`lag.py`, `probe.py` (first probe of obs/bodies), `logs/`, `data/` (validation output), `contact_sheet.png`.

## Validation results (2026-11-24)

The GPU was shared during these runs. A 4-shard RoboLab scoring run (`big2_w05`) was running, and an orphaned RoboLab
env server from 23 Nov also ran (PID 1941891, ~200 % CPU, 9.5 GB VRAM). The times are therefore pessimistic.

`data/`: 10 attempts per task, 5 clones, `--instruction-type random`. These runs used the slower code, before the
sensor fix below. The physics is the same: a re-run with the same seed gives the same frames.

| task (none in robolab_40.json) | kind | kept / attempts | failures |
|---|---|---|---|
| BananaInBowlTask | in bowl | 10/10 | |
| RubiksCubeTask | in bowl | 10/10 | |
| BananaOnPlateTask | on plate | 10/10 | |
| YogurtInBowlTask | in bowl, cluttered (20 objects) | 9/10 | 1 released, no success |
| RubiksCubeAndBananaTask | 2 objects in bowl | 9/10 | 1 cube grasp failed twice |
| ButterAboveRaisinTask | on box | 6/10 | 4 grasp failed twice (butter close to the robot base) |
| **total** | | **54/60 (90 %)** | |

The first ButterAboveRaisinTask run died in Isaac start-up (`malloc(): unaligned tcache chunk detected`, native). A
re-run started without a problem. Plan for such crashes: `run_tasks.sh` continues with the next task.

`bench/` (final code, 10 attempts, 5 clones): BananaInBowlTask 10/10, YogurtInBowlTask 10/10,
BananasInCrateTask 8/10 (choose K=2), ToyInBinTask 0/10 (lizard figurine: the grasp slips).

Other probes: MustardInLeftBinTask 0/12 (0.5 kg bottle: the fingers close on it, at grip 0.3-0.5, but it slips out at
any grasp height); SmartphoneInBinTask 0/4 (flat 1 cm phone: a top-down pinch flips it or misses it).

### Speed (one Isaac process, final code)

| task | clones | wall for 10 attempts (incl. ~60 s start-up) | steady state per batch of 5 | per episode |
|---|---|---|---|---|
| BananaInBowlTask | 5 | 103 s | 42 s (3.0 steps/s) | ~8.5 s |
| YogurtInBowlTask (cluttered) | 5 | 188 s | ~65 s (2.3 steps/s) | ~13 s |
| BananasInCrateTask | 5 | 157 s | 50-85 s | ~13 s |

**Estimate: one Isaac process with 5 clones makes ~250-400 kept episodes/hour for single-object tasks and ~150-250
for two-object tasks**, with a shared GPU. One episode is 90-230 frames (6-15 s), ~2.3 MB on disk. 1000 episodes take
~2.5 GB and 3-5 h. More clones (8-10) should add more; this is not measured. The batch waits for its slowest clone.

Two fixes made the cluttered scenes ~8x faster (YogurtInBowlTask 0.20 -> 2.3 steps/s; profile with `NF_PROFILE=1`):
- RoboLab gives its ~200 pairwise contact sensors `history_length=6`. Isaac Lab then recomputes every sensor at
  every physics step (~1700 GPU syncs per control step). `gen.py` sets `history_length=0`, so a sensor computes
  only when a check reads it. RoboLab does not read the history.
- `ENABLE_SUBTASK_PROGRESS_CHECKING=False` (positronic's env sets it True for partial-progress scoring; the
  generator needs only the success term), and positronic's per-step `gt_state` is skipped.
The same contact-sensor cost is in the positronic eval env server. Our local RoboLab scoring could probably run
faster with `history_length=0`. This is not tested. Do not change the subtask recorder there, because it computes
the score.

### Arm tracking lag (for the recipe's `action_lead_sec`)

`lag.py` on 28 `bench/` episodes: the measured joints reach the commanded joint targets **3 control steps (0.20 s)**
later (rms 0.016 rad; 2 steps 0.027, 4 steps 0.020). `droid_molmo` uses 0.14 s, which was tuned for MolmoSpaces.
For RoboLab data, consider `droid.override(action_lead_sec=0.2, binarize_grip=True)`. Our GR00T outputs joint
targets that positronic sends as `joint_pos`, which is the same path as these targets.

## Known failure modes and limits

- Heavy objects (mustard 0.5 kg) slip out of RoboLab's 2F-85: the gripper force is low. Thin flat objects (phone)
  and irregular figurines (lizard) fail with a top-down pinch. Objects near the robot base sometimes fail (butter).
- Only `object_in_container` / `object_on_top` with `logical` all / any / choose K. That covers 55 of the 80
  non-competition tasks by success term. Not supported: `stacked` (3), `object_picked_up` (3, easy: pick and lift),
  `object_upright` (3, reorientation, needs non-pick motion), left/right/in front of (3), `object_outside_of*` (5),
  ordered placement (2), `object_groups_in_containers` (1), GrabAFruitTask.
- Shelves (JugsOnShelfTask, PutBowlOnShelfTopTask, PutTwoMugsOnShelfTask) are listed as containers. The script
  aims at the top of the mesh, not at a shelf level, so expect failures.
- Wide objects to pick (bowls, plates: BowlInBinTask) have no top-down grasp across the body. A rim grasp is not
  implemented, so these episodes fail with `no grasp`.
- Top-down grasps only. Fixed approach heights. No obstacle avoidance except the lift above the destination.
  Clutter can be knocked over. The success check filters these episodes out.
- The randomization moves every object in the contact list +-6 cm (RoboLab collision check between them) and gives
  the objects to move a free yaw. Big fixtures (racks) move too. An object that starts in the destination counts as
  already moved. If nothing is left to move, the episode is skipped.
- The motion is scripted and fast (0.22 m/s +-25 %, 6-15 s episodes). It is smoother and more direct than DROID
  teleop. Mix it with other data. Do not train on it alone.
- The `vague`/`specific` phrasings are recorded per episode with `--instruction-type random`. The eval uses the
  phrasing of the competition config.
- `--snapshots` writes 6 full-size PNGs per kept episode (~6 MB). Turn it off for large runs.
