"""Convert MolmoBot-data (allenai/molmobot-data) Franka episodes into positronic local datasets.

Each successful trajectory becomes one positronic episode with the signals that the GR00T `droid_molmo` recipe reads:
robot_state.q, robot_state.ee_pose (FK at the `gripper` site in the arm-root frame, as positronic's MolmoSpaces env
measures it), grip, target_grip, image.wrist, image.exterior (the left shoulder camera) and the static `task`.

Usage (in the positronic source, so that `positronic` imports):
  uv run --extra lerobot_0_3_3 --with h5py python molmobot_to_positronic.py \
      --src ~/molmobot-data/FrankaPickOmniCamConfig/part0/train --out ~/groot-data/positronic/mb_pick \
      --static <an example demo's static.json> --workers 12 [--limit N]
"""

import argparse
import glob
import json
import os
import sys
import shutil
import traceback
import zlib
from multiprocessing import Pool
from pathlib import Path

import av
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from urdf_fk import UrdfChain  # noqa: E402

from positronic import geom  # noqa: E402
from positronic.dataset.local_dataset import LocalDatasetWriter  # noqa: E402
from positronic.dataset.time import Time  # noqa: E402

QUAT = geom.Rotation.Representation.QUAT
GRIPPER_QPOS_CLOSED = 0.824033  # positronic.simulator.molmo_spaces.mapping
ROBOTIQ_CLOSED = 255.0
WRIST_CAM = 'wrist_camera_zed_mini'
LEFT_SHOULDER_CAM = 'droid_shoulder_light_randomization'
WALL0 = 1_700_000_000_000_000_000  # an arbitrary wall-clock origin, ns


def dec(raw):
    return json.loads(bytes(raw).rstrip(b'\0').decode())


def stamp(t_ns: int) -> Time:
    return Time(**{'harness.world': t_ns, 'harness.wall': WALL0 + t_ns, 'emitted.world': t_ns, 'emitted.wall': WALL0 + t_ns})


def frames(path: Path) -> list[np.ndarray]:
    with av.open(str(path)) as c:
        return [f.to_ndarray(format='rgb24') for f in c.decode(video=0)]


def scalar(ds):
    v = ds[()]
    return bool(np.asarray(v).reshape(-1)[-1])


RANDOM_EXO_CAMS = ('randomized_zed2_analogue_1', 'randomized_zed2_analogue_2')


def convert_file(args):
    fn, out_root, static_base, require_visible, hold_sec, exterior_mix = args
    stats = {'episodes': 0, 'skipped_fail': 0, 'skipped_invisible': 0, 'skipped_mismatch': 0, 'errors': 0}
    fk = UrdfChain(static_base['urdf'], 'gripper', [f'joint{i}' for i in range(1, 8)])
    house_dir = Path(fn).parent
    try:
        f = h5py.File(fn, 'r')
    except Exception:
        stats['errors'] += 1
        return stats
    mask = f['valid_traj_mask'][()] if 'valid_traj_mask' in f else None
    with f, LocalDatasetWriter(Path(out_root)) as writer:
        for tk in sorted((k for k in f if k.startswith('traj_')), key=lambda k: int(k.split('_')[1])):
            idx = int(tk.split('_')[1])
            t = f[tk]
            try:
                if (mask is not None and not mask[idx]) or not scalar(t['success']):
                    stats['skipped_fail'] += 1
                    continue
                if require_visible:
                    npts = f'obs/extra/object_image_points/pickup_obj/{LEFT_SHOULDER_CAM}/num_points'
                    if npts in t and int(np.asarray(t[npts][0]).reshape(-1)[0]) == 0:
                        stats['skipped_invisible'] += 1
                        continue
                scene = dec(t['obs_scene'][()])
                dt_ns = int(round(float(scene['policy_dt_ms']) * 1e6))
                qpos = [dec(r) for r in t['obs/agent/qpos'][()]]
                cmd = [dec(r) for r in t['actions/commanded_action'][()]]
                cams = {}
                batch = Path(fn).stem.removeprefix('trajectories_')  # e.g. batch_14_of_20
                # v5 shuffles the two shoulder cameras, so `image.exterior` may be either side. For `exterior_mix` of
                # the episodes, show a randomly placed MolmoBot camera there instead of the left shoulder (seeded per
                # episode, so a re-run converts the same way).
                exterior = LEFT_SHOULDER_CAM
                rng = np.random.default_rng(zlib.crc32(f'{fn}:{tk}'.encode()))
                if exterior_mix > 0 and rng.random() < exterior_mix:
                    exterior = RANDOM_EXO_CAMS[int(rng.integers(len(RANDOM_EXO_CAMS)))]
                for logical, cam in (('image.wrist', WRIST_CAM), ('image.exterior', exterior)):
                    key = f'obs/sensor_data/{cam}'
                    if key in t:
                        name = bytes(t[key][()]).rstrip(b'\0').decode()
                    else:  # some configs ship an empty video index; the files follow this pattern
                        name = f'episode_{idx:08d}_{cam}_{batch}.mp4'
                    cams[logical] = frames(house_dir / name)
                n = len(qpos)
                if any(len(v) != n for v in cams.values()) or len(cmd) != n:
                    stats['skipped_mismatch'] += 1
                    continue
                # commanded_action[i] is the command applied before observation i (index 0 is empty), so the
                # command issued after observing step i is commanded_action[i + 1].
                grip_cmd = [c['gripper'][0] / ROBOTIQ_CLOSED if c.get('gripper') else None for c in cmd]
                task = scene['task_description']
                task_type = scene.get('task_type')
                if task_type in ('open', 'close'):
                    # The pinned generator labels close demonstrations "Open the X"; the motion is a close (the episode
                    # only counts as a success when the articulation ends closed). Say what the robot does, in the
                    # competition's style: "close the drawer."
                    rest = task.split(' ', 1)[1] if ' ' in task else task
                    task = f'{task_type} {rest[0].lower() + rest[1:]}'.rstrip('.') + '.'
                with writer.new_episode() as ep:
                    static = dict(static_base)
                    static['task'] = task
                    static['source'] = {'dataset': 'allenai/molmobot-data', 'file': str(Path(fn).relative_to(Path(fn).parents[3])),
                                        'traj': tk, 'task_type': scene.get('task_type'), 'object_name': scene.get('object_name'),
                                        'exterior_camera': exterior, 'hold_sec': hold_sec}
                    for k, v in static.items():
                        ep.set_static(k, v)
                    # v5 scores strictly: the result must hold for 1 s. Planner demos stop at the first success, so
                    # append `hold_sec` of the final state, still, with the last gripper command: the model learns to
                    # finish and keep still.
                    hold = int(round(hold_sec * 1e9 / dt_ns)) if hold_sec > 0 else 0
                    for j in range(n + hold):
                        i = min(j, n - 1)
                        ts = stamp(j * dt_ns)
                        arm = np.asarray(qpos[i]['arm'], dtype=np.float32)
                        ee = geom.Transform3D.from_matrix(fk.forward(arm)).as_vector(QUAT)
                        ep.append('robot_state.q', arm, ts)
                        ep.append('robot_state.ee_pose', np.asarray(ee, dtype=np.float64), ts)
                        ep.append('grip', float(np.clip(qpos[i]['gripper'][0] / GRIPPER_QPOS_CLOSED, 0.0, 1.0)), ts)
                        nxt = next((g for g in grip_cmd[i + 1:] if g is not None), None)
                        if nxt is None:
                            nxt = next((g for g in reversed(grip_cmd[: i + 1]) if g is not None), 0.0)
                        ep.append('target_grip', float(np.clip(nxt, 0.0, 1.0)), ts)
                        for logical, fr in cams.items():
                            ep.append(logical, fr[i], ts)
                stats['episodes'] += 1
            except Exception:
                stats['errors'] += 1
                traceback.print_exc()
    Path(out_root + '.done').touch()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, action='append', help='a MolmoBot split dir; repeatable')
    ap.add_argument('--out', required=True)
    ap.add_argument('--static', required=True, help="an example demo's static.json (urdf, meshes, ee_frames)")
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0, help='max h5 files per --src (0 = all)')
    ap.add_argument('--require-visible', action='store_true', help='skip episodes whose object the left shoulder cannot see at the start')
    ap.add_argument('--hold-sec', type=float, default=0.0, help='append this many seconds of the final state, still (v5 strict success holds 1 s)')
    ap.add_argument('--exterior-mix', type=float, default=0.0, help='share of episodes whose image.exterior is a randomly placed camera, not the left shoulder')
    ap.add_argument('--newer-than', type=float, default=0, help='only .h5 files created (ctime) after this unix time')
    a = ap.parse_args()
    demo_static = json.loads(Path(a.static).read_text())
    static_base = {
        'joint_signals': ['robot_state.q'],
        'pose_signals': ['robot_state.ee_pose'],
        'ee_frames': {'robot_state.ee_pose': demo_static['ee_frames']['robot_state.ee_pose']},
        'urdf': demo_static['urdf'],
        'meshes': demo_static['meshes'],
    }
    files = []
    for src in a.src:
        fs = sorted(f for f in glob.glob(os.path.join(os.path.expanduser(src), '*', '*.h5')) if os.stat(f).st_ctime > a.newer_than)
        files += fs[: a.limit] if a.limit else fs
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    print(f'{len(files)} h5 files', flush=True)
    # Resumable: a source file whose output has a .done marker is skipped; a half-written one is redone.
    jobs = []
    for i, fn in enumerate(files):
        w = out / f'w{i:05d}'
        if (out / f'w{i:05d}.done').exists():
            continue
        if w.exists():
            shutil.rmtree(w)
        jobs.append((fn, str(w), static_base, a.require_visible, a.hold_sec, a.exterior_mix))
    print(f'{len(files)} source files, {len(files) - len(jobs)} already done, {len(jobs)} to convert', flush=True)
    total = {}
    with Pool(a.workers) as pool:
        for k, s in enumerate(pool.imap_unordered(convert_file, jobs), 1):
            for key, v in s.items():
                total[key] = total.get(key, 0) + v
            if k % 20 == 0 or k == len(jobs):
                print(f'{k}/{len(jobs)} files: {total}', flush=True)
    print('DONE', total)


if __name__ == '__main__':
    main()
