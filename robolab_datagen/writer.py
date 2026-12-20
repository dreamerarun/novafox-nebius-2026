"""Write the frames that gen.py streams on stdin as positronic local datasets.

Runs in positronic's venv (gen.py runs in RoboLab's Isaac venv and starts this as a subprocess). One
LocalDatasetWriter per scene clone (slot): <out>/s<slot>/. Each episode is aborted unless gen.py ends it with
keep=True (the task's own success check fired).

Signals per frame (15 Hz), the same as ~/novafox/tools/molmobot_to_positronic.py writes:
  robot_state.q (7, float32), robot_state.ee_pose (FK at the `gripper` site, [x y z qw qx qy qz]),
  grip (measured, 0 open .. 1 closed), target_grip (commanded 0/1), image.wrist (wrist_cam),
  image.exterior (over_shoulder_left_camera), optional image.exterior_2 (over_shoulder_right_camera);
  robot_command.q (the 7 joint targets pose_ik commanded after each frame; not read by the GR00T recipe);
  static: task, joint_signals, pose_signals, ee_frames, urdf, meshes, source.

It also checks, for every frame, FK(q) at `gripper` against RoboLab's own eef_frame pose converted the way
positronic's RobolabAdapter converts it (eef_pose * ROBOLAB_EE_FRAME.inv), and prints the worst error per episode.

Wire: 4-byte big-endian length + msgpack (positronic.simulator.env_server.protocol encoding).
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / 'novafox' / 'tools'))
from urdf_fk import UrdfChain  # noqa: E402

from positronic import geom  # noqa: E402
from positronic.dataset.local_dataset import LocalDatasetWriter  # noqa: E402
from positronic.dataset.time import Time  # noqa: E402
from positronic.drivers.roboarm.models import ROBOLAB_EE_FRAME  # noqa: E402
from positronic.simulator.env_server import protocol  # noqa: E402

QUAT = geom.Rotation.Representation.QUAT
WALL0 = 1_700_000_000_000_000_000
STATIC = (Path.home() / '.cache/positronic/s3/positronic-public/positronic-public/datasets/molmo-pick-demos/v1/'
          '000000000000/000000000006/static.json')


def stamp(t_ns: int) -> Time:
    return Time(**{'harness.world': t_ns, 'harness.wall': WALL0 + t_ns, 'emitted.world': t_ns,
                   'emitted.wall': WALL0 + t_ns})


def read_msg(stream):
    head = stream.read(4)
    if len(head) < 4:
        return None
    (n,) = struct.unpack('>I', head)
    return protocol.decode(stream.read(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--static', default=str(STATIC))
    a = ap.parse_args()
    demo = json.loads(Path(a.static).read_text())
    static_base = {
        'joint_signals': ['robot_state.q'],
        'pose_signals': ['robot_state.ee_pose'],
        'ee_frames': {'robot_state.ee_pose': demo['ee_frames']['robot_state.ee_pose']},
        'urdf': demo['urdf'],
        'meshes': demo['meshes'],
    }
    fk = UrdfChain(static_base['urdf'], 'gripper', [f'joint{i}' for i in range(1, 8)])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    writers, episodes, fk_err = {}, {}, {}
    stdin = sys.stdin.buffer
    kept = 0
    while (msg := read_msg(stdin)) is not None:
        op, slot = msg['op'], msg.get('slot')
        if op == 'begin':
            if slot not in writers:
                writers[slot] = LocalDatasetWriter(out / f's{slot}').__enter__()
            ep = writers[slot].new_episode().__enter__()
            for k, v in {**static_base, **msg['static']}.items():
                ep.set_static(k, v)
            episodes[slot] = ep
            fk_err[slot] = [0.0, 0.0]
        elif op == 'frame':
            ep = episodes[slot]
            ts = stamp(int(msg['t_ns']))
            q = np.asarray(msg['q'], dtype=np.float32)
            ee = geom.Transform3D.from_matrix(fk.forward(q))
            # RobolabAdapter.observations: ee_pose = eef_pose * ROBOLAB_EE_FRAME.inv (eef_quat is wxyz).
            eef = geom.Transform3D(np.asarray(msg['eef_pos'], dtype=np.float64),
                                   geom.Rotation.from_quat(np.asarray(msg['eef_quat'], dtype=np.float64)))
            adapter_ee = eef * ROBOLAB_EE_FRAME.inv
            d = ee.inv * adapter_ee
            fk_err[slot][0] = max(fk_err[slot][0], float(np.linalg.norm(d.translation)))
            fk_err[slot][1] = max(fk_err[slot][1], float(np.degrees(np.linalg.norm(d.rotation.as_rotvec))))
            ep.append('robot_state.q', q, ts)
            ep.append('robot_state.ee_pose', np.asarray(ee.as_vector(QUAT), dtype=np.float64), ts)
            ep.append('grip', float(np.clip(msg['grip'], 0.0, 1.0)), ts)
            ep.append('target_grip', float(np.clip(msg['target_grip'], 0.0, 1.0)), ts)
            for name in ('image.wrist', 'image.exterior', 'image.exterior_2'):
                if name in msg:
                    ep.append(name, np.ascontiguousarray(msg[name]), ts)
        elif op == 'cmd':  # the arm joint targets commanded after the frame at t_ns
            episodes[slot].append('robot_command.q', np.asarray(msg['q'], dtype=np.float32), stamp(int(msg['t_ns'])))
        elif op == 'end':
            ep = episodes.pop(slot)
            if msg['keep']:
                ep.__exit__(None, None, None)
                kept += 1
            else:
                ep.abort()
                ep.__exit__(None, None, None)
            e = fk_err.pop(slot)
            print(f'WRITER slot {slot} keep={msg["keep"]} fk_vs_adapter max {e[0] * 1000:.3f} mm {e[1]:.4f} deg',
                  flush=True)
        elif op == 'close':
            break
    for ep in episodes.values():
        ep.abort()
        ep.__exit__(None, None, None)
    for w in writers.values():
        w.__exit__(None, None, None)
    print(f'WRITER done, kept {kept}', flush=True)


if __name__ == '__main__':
    main()
