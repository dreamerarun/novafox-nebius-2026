"""Scripted pick-and-place demonstrations on RoboLab tasks, recorded as positronic local datasets.

Runs in RoboLab's own Isaac venv and drives positronic's ``RobolabEnv`` (the env the competition eval serves)
in-process, so the observations, the camera renders, the IK path and the success check are the eval's own.
Per episode and per scene clone:
  reset (RoboLab's default reset + a uniform pose randomization of the task objects), read privileged object
  poses and meshes, run a scripted top-down grasp: above object -> descend -> close -> lift -> above the
  destination -> descend -> open -> retreat, commanded as absolute eef poses (Cartesian wire commands, solved
  by positronic's pose_ik per control step). The task's success termination ends the episode.
Only successful episodes are kept (writer.py aborts the others).

NEVER run this for the 40 competition tasks (~/novafox/evalsets/robolab_40.json): it refuses them.

Usage (one Isaac process; see README.md):
  ./run_isaac.sh gen.py --headless --task BananaInBowlTask --episodes 10 --num-envs 2 \
      --out ~/novafox/robolab_datagen/data
"""

import functools
import builtins
import argparse
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

print = functools.partial(builtins.print, flush=True)  # Isaac's exit does not flush stdout

COMPETITION_LIST = Path.home() / 'novafox' / 'evalsets' / 'robolab_eval_all.json'  # old 40 + v5 stage_2 + lab_v5
HERE = Path(__file__).resolve().parent

gp = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
gp.add_argument('--task', required=True)
gp.add_argument('--episodes', type=int, default=10, help='episode attempts (successes + failures)')
gp.add_argument('--num-envs', type=int, default=1, help='scene clones stepped together in this Isaac process')
gp.add_argument('--out', default=str(HERE / 'data'))
gp.add_argument('--instruction-type', default='default', help='default | vague | specific | random')
gp.add_argument('--rand-object', type=float, default=0.06, help='+- m of xy noise on every task object')
gp.add_argument('--rand-yaw', type=float, default=math.pi, help='+- rad of yaw noise on objects to move')
gp.add_argument('--speed', type=float, default=0.22, help='nominal tcp speed, m/s (randomized +-25 %%)')
gp.add_argument('--record-right', action='store_true', help='also record over_shoulder_right_camera')
gp.add_argument('--seed', type=int, default=0)
gp.add_argument('--snapshots', default='', help='dir: save start/middle/end frames of kept episodes as png')
gp.add_argument('--debug', action='store_true', help='print the grasp plan and check of every pick')
gargs, _rest = gp.parse_known_args()
# Hand the env module only what this script did not use (e.g. --headless): positronic 0.4.12's env parser would read
# `--task X` as its `--task-lib X` (argparse accepts unambiguous prefixes).
sys.argv = [sys.argv[0]] + _rest

# The camera set: wrist_left renders exactly the two views the GR00T policy reads (EXTERIOR_IMAGE ->
# over_shoulder_left_camera, WRIST_IMAGE -> wrist_cam); --record-right needs wrist_left_right.
# positronic 0.4.12 / RoboLab v0.3.3: the camera set rides each reset token, not a start-up flag.
CAMS = 'wrist_left_right' if gargs.record_right else 'wrist_left'

if gargs.task in set(json.loads(COMPETITION_LIST.read_text())):
    sys.exit(f'{gargs.task} is a competition evaluation task: data generation for it is not allowed')

import env as E  # noqa: E402  -- launches Isaac (AppLauncher parses --headless, --cameras, ...)
import keys  # noqa: E402
import numpy as np  # noqa: E402
import protocol  # noqa: E402
import torch  # noqa: E402
from isaaclab.managers import EventTermCfg as EventTerm  # noqa: E402
from isaaclab.utils.math import matrix_from_quat  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

import robolab.constants  # noqa: E402
from robolab.core.environments.config import parse_env_cfg  # noqa: E402
from robolab.core.environments.factory import get_envs  # noqa: E402
from legacy_reset_pose import reset_pose_uniform  # noqa: E402  -- RoboLab removed it on 15 Nov (93fa430); vendored copy
from robolab.core.task.task import resolve_instruction  # noqa: E402
from robolab.core.utils.function_loader import get_callable_info  # noqa: E402
from robolab.registrations.droid import camera_presets  # noqa: E402
from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs  # noqa: E402

TCP_IN_EEF = 0.13682597739  # GRIPPER_SITE is this far along the eef z (approach) axis (models.ROBOLAB_EE_FRAME)
PAD_ABOVE_TIP = 0.026  # GRIPPER_SITE sits ~26 mm above the 2F-85 fingertips (162.8 mm flange->tip spec)
GRIPPER_MAX_OPEN = 0.080  # m, usable 2F-85 stroke (85 mm nominal)
EXTERIOR, WRIST, EXTERIOR_2 = 'over_shoulder_left_camera', 'wrist_cam', 'over_shoulder_right_camera'
rng = np.random.default_rng(gargs.seed)


# ----------------------------------------------------------------------------------------------- task plan
def task_plan(task: str):
    """(objects to move, destination, relation 'in'|'on', logical) read from the task's success termination."""
    presets = {'wrist_left_right': camera_presets.WRIST_LEFT_RIGHT, 'wrist_left': camera_presets.WRIST_LEFT}
    auto_register_droid_envs(task=[task], cameras=presets[CAMS])
    cfg = parse_env_cfg(get_envs(task=task)[0], device=E.args.device, seed=0, num_envs=1, env_spacing=None,
                        eye=None, lookat=None, use_fabric=True)
    name, _ = get_callable_info(cfg.terminations.success.func)
    p = dict(cfg.terminations.success.params)
    objs = p['object'] if isinstance(p['object'], list) else [p['object']]
    if name == 'object_in_container':
        dest, rel = p['container'], 'in'
    elif name == 'object_on_top':
        dest, rel = p['reference_object'], 'on'
    else:
        raise SystemExit(f'{task}: success term {name} is not a pick-and-place the script supports')
    logical = p.get('logical', 'all')
    if logical not in ('all', 'any', 'choose'):
        raise SystemExit(f'{task}: logical={logical} not supported')
    count = {'all': len(objs), 'any': 1, 'choose': int(p.get('K', 1))}[logical]
    others = [o for o in cfg.contact_object_list if o != 'table']
    return objs, dest, rel, logical, count, cfg.episode_length_s, others


# positronic's env turns RoboLab's subtask recorder on (it scores partial progress). Its event tracker reads every
# object's contact sensors every control step, which is most of the step time in a cluttered scene. The generator
# needs only the success termination, so it turns the recorder off; observations and physics do not change.
robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = False

OBJS, DEST, REL, LOGICAL, COUNT, EP_LEN, SCENE_OBJS = task_plan(gargs.task)
print(f'PLAN {gargs.task}: move {COUNT} of {OBJS} ({LOGICAL}) {REL} {DEST}; episode {EP_LEN} s')

def reset_yaw(env, env_ids, names, yaw):
    """Turn each named object about the world z axis by a uniform random angle in [-yaw, yaw]."""
    from isaaclab.utils.math import quat_from_euler_xyz, quat_mul  # noqa: PLC0415
    for name in names:
        asset = env.scene[name]
        state = asset.data.root_link_pose_w[env_ids].clone()  # holds the pose the term before wrote
        a = (torch.rand(len(env_ids), device=asset.device) * 2 - 1) * yaw
        z = torch.zeros_like(a)
        state[:, 3:7] = quat_mul(quat_from_euler_xyz(z, z, a), state[:, 3:7])
        asset.write_root_pose_to_sim(state, env_ids=env_ids)


def rand_scene(env, env_ids, names, pose_range, velocity_range, reset_to_default_otherwise=False,
               use_collision_check=True):
    """``reset_pose_uniform`` over the named objects that are rigid objects of the scene."""
    names = [n for n in names if n in env.scene.rigid_objects]
    reset_pose_uniform(env, env_ids, pose_range, velocity_range, names, reset_to_default_otherwise, use_collision_check)


# RoboLab's eval reset puts every object at its default pose. For data: shift every object of the task's contact list
# (objects to move, destination, distractors) in xy with a small yaw, in one term so its collision check sees them all,
# then turn the objects to move by a free yaw. Cameras, lights and background stay as in the eval.
# The event manager runs reset terms in name order, and RoboLab's own ``reset`` (to default) must run first.
events = {
    'zz_rand_a_scene': EventTerm(func=rand_scene, mode='reset', params={
        'pose_range': {'x': (-gargs.rand_object, gargs.rand_object), 'y': (-gargs.rand_object, gargs.rand_object),
                       'yaw': (-0.3, 0.3)},
        'velocity_range': {}, 'names': list(dict.fromkeys(OBJS + [DEST] + SCENE_OBJS)),
        'reset_to_default_otherwise': False, 'use_collision_check': True}),
    'zz_rand_b_yaw': EventTerm(func=reset_yaw, mode='reset', params={'names': list(OBJS), 'yaw': gargs.rand_yaw}),
}
_create_env = E.create_env


def create_env(scene, **kw):
    """RoboLab's ``create_env`` with our reset events, and contact sensors that update only when read.

    RoboLab gives each of its ~200 pairwise contact sensors a history, which makes Isaac Lab recompute every one at
    every physics step; nothing in RoboLab reads the history. Without it a sensor computes when a check reads it, the
    values are the same."""
    from isaaclab.sensors import ContactSensorCfg  # noqa: PLC0415
    if not isinstance(scene, str):
        for name in dir(scene.scene):
            cfg = getattr(scene.scene, name, None)
            if isinstance(cfg, ContactSensorCfg):
                cfg.history_length = 0
    return _create_env(scene, events=events, **kw)


E.create_env = create_env


# ----------------------------------------------------------------------------------------------- geometry
def body_points(world, name: str, max_points: int = 4000) -> np.ndarray:
    """Mesh vertices of a rigid object in its body frame (the frame world.get_pose reports), (N, 3)."""
    prim = world._get_prim(name, env_id=0)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    body = np.array(cache.GetLocalToWorldTransform(prim)).T  # USD matrices are row-vector
    rot = body[:3, :3]
    rot = rot / np.linalg.norm(rot, axis=0, keepdims=True)  # drop scale: physics poses carry none
    pts = []
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh):
            v = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], dtype=np.float64)
            if len(v):
                m = np.array(cache.GetLocalToWorldTransform(p)).T
                w = v @ m[:3, :3].T + m[:3, 3]
                pts.append((w - body[:3, 3]) @ rot)
    if not pts:
        raise RuntimeError(f'{name}: no mesh points')
    pts = np.concatenate(pts)
    if len(pts) > max_points:
        pts = pts[rng.choice(len(pts), max_points, replace=False)]
    return pts


def world_points(world, name, local, slot):
    pos, quat = world.get_pose(name, env_id=slot)
    r = matrix_from_quat(quat.reshape(1, 4))[0].double().cpu().numpy()
    return local @ r.T + pos.double().cpu().numpy()


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def wrap_half_pi(a):
    while a > math.pi / 2:
        a -= math.pi
    while a < -math.pi / 2:
        a += math.pi
    return a


def grasp_for(pts: np.ndarray, table_z: float):
    """A top-down grasp on a point cloud: (tcp xyz, closing direction xy unit) or None."""
    xy = pts[:, :2]
    c0 = xy.mean(0)
    seed = xy[np.argmin(np.linalg.norm(xy - c0, axis=1))]  # on the object, also for a curved one
    for radius in (0.03, 0.045, 0.02):
        near = pts[np.linalg.norm(xy - seed, axis=1) < radius]
        if len(near) >= 8:
            break
    centre = near[:, :2].mean(0)
    # Close across the narrow extent of the whole footprint (a local patch is round on a flat or boxy object).
    d = xy - xy.mean(0)
    w, v = np.linalg.eigh(d.T @ d / len(d))
    if w[1] < 1.3 * w[0]:  # a round footprint: use the local patch instead (a curved object bends there)
        d = near[:, :2] - centre
        w, v = np.linalg.eigh(d.T @ d / len(d))
    long_axis, close_dir = v[:, 1], v[:, 0]
    # The fingers close over the whole slab under them: check the width across the full object there.
    across = pts[np.abs((pts[:, :2] - centre) @ long_axis) < 0.012]
    if len(across) < 4:
        across = near
    width = np.ptp((across[:, :2] - centre) @ close_dir)
    if width > GRIPPER_MAX_OPEN:
        across2 = pts[np.abs((pts[:, :2] - centre) @ close_dir) < 0.012]
        width2 = np.ptp((across2[:, :2] - centre) @ long_axis) if len(across2) >= 4 else 1.0
        if width2 > GRIPPER_MAX_OPEN:
            return grasp_search(pts, table_z)
        close_dir = long_axis
    top, bottom = across[:, 2].max(), pts[:, 2].min()
    h = top - bottom
    if h > 0.08:  # a tall object: grasp the body near the centre of mass, not a cap or a tapered top
        z = min(top - 0.04, bottom + 0.45 * h)
    else:
        z = top - min(0.035, max(0.55 * h, 0.012))
    z = max(z, table_z + PAD_ABOVE_TIP + 0.004)  # keep the fingertips off the table
    return np.array([centre[0], centre[1], z]), close_dir, pts[:, 2].max()


def grasp_height(column: np.ndarray, bottom: float, table_z: float) -> float:
    top = column[:, 2].max()
    h = top - bottom
    z = min(top - 0.04, bottom + 0.45 * h) if h > 0.08 else top - min(0.035, max(0.55 * h, 0.012))
    return max(z, table_z + PAD_ABOVE_TIP + 0.004)


def grasp_search(pts: np.ndarray, table_z: float):
    """For an irregular object: search grasp centres near the centroid and 12 closing directions. A candidate is
    good when the points between the finger pads span <= GRIPPER_MAX_OPEN and no higher part of the object sits where
    the open fingers come down. Returns the narrowest grasp near the centroid, or None."""
    xy = pts[:, :2]
    c0 = xy.mean(0)
    bottom = pts[:, 2].min()
    order = np.argsort(np.linalg.norm(xy - c0, axis=1))
    best, best_score = None, np.inf
    for c in xy[order[: max(40, len(order) // 4)]][::4][:40]:
        column = pts[np.linalg.norm(xy - c, axis=1) < 0.015]
        if len(column) < 3:
            continue
        z = grasp_height(column, bottom, table_z)
        band = pts[(pts[:, 2] > z - PAD_ABOVE_TIP) & (pts[:, 2] < z + 0.02)]
        high = pts[pts[:, 2] >= z + 0.02]
        for a in np.linspace(0, np.pi, 12, endpoint=False):
            d, e = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            sel = band[np.abs((band[:, :2] - c) @ e) < 0.011]
            if len(sel) < 5:
                continue
            proj = (sel[:, :2] - c) @ d
            width = np.ptp(proj)
            if not 0.008 < width < GRIPPER_MAX_OPEN - 0.005:
                continue
            mid = c + d * (proj.min() + proj.max()) / 2
            hp = high[np.abs((high[:, :2] - mid) @ e) < 0.02]
            hd = np.abs((hp[:, :2] - mid) @ d)
            if np.any((hd > width / 2 + 0.003) & (hd < 0.06)):
                continue  # a higher part of the object where an open finger comes down
            score = width + 0.5 * np.linalg.norm(mid - c0)
            if score < best_score:
                best_score, best = score, (np.array([mid[0], mid[1], z]), d, pts[:, 2].max())
    return best


def yaw_for(close_dir, yaw0=0.0):
    """Gripper yaw whose finger closing axis is along close_dir. At yaw 0 the fingers close along world y."""
    return wrap_half_pi(math.atan2(close_dir[1], close_dir[0]) - math.pi / 2 - yaw0)


def min_jerk(s):
    return 10 * s**3 - 15 * s**4 + 6 * s**5


# ----------------------------------------------------------------------------------------------- controller
class Script:
    """The per-clone pick-and-place state machine; ``act`` returns (tcp xyz, yaw, grip) per control step."""

    def __init__(self, slot, world, local_pts, table_z, r_home, tcp0, objs, dt):
        self.slot, self.world, self.local, self.table_z, self.r_home = slot, world, local_pts, table_z, r_home
        self.dt = dt
        self.queue = []  # list of per-step (pos, yaw, grip)
        self.pos, self.yaw, self.grip = tcp0.copy(), 0.0, 0.0
        self.todo = list(objs)
        self.moved = 0
        self.stage = 'plan_pick'
        self.retries = 0
        self.fail = ''
        self.hold = 0
        self.speed = gargs.speed * rng.uniform(0.75, 1.25)

    def pts(self, name):
        return world_points(self.world, name, self.local[name], self.slot)

    def move(self, target, yaw=None, grip=None, speed=None, min_steps=4):
        target = np.asarray(target, dtype=np.float64)
        yaw = self.yaw if yaw is None else yaw
        grip = self.grip if grip is None else grip
        dist = float(np.linalg.norm(target - self.pos))
        rot_steps = abs(yaw - self.yaw) / 1.2 / self.dt  # <= 1.2 rad/s wrist yaw
        n = max(min_steps, int(math.ceil(max(dist / (speed or self.speed) / self.dt, rot_steps))))
        p0, y0 = self.pos.copy(), self.yaw
        for i in range(1, n + 1):
            s = min_jerk(i / n)
            self.queue.append((p0 + s * (target - p0), y0 + s * (yaw - y0), grip))
        self.pos, self.yaw, self.grip = target, yaw, grip

    def wait(self, steps, grip=None):
        self.grip = self.grip if grip is None else grip
        self.queue += [(self.pos.copy(), self.yaw, self.grip)] * steps

    def obj_choice(self):
        if LOGICAL == 'all':
            return self.todo[0]
        # any / choose: the object nearest the gripper
        return min(self.todo, key=lambda n: np.linalg.norm(self.pts(n).mean(0)[:2] - self.pos[:2]))

    def plan_pick(self):
        self.obj = self.obj_choice()
        pts = self.pts(self.obj)
        g = grasp_for(pts, self.table_z)
        if g is None:
            self.fail = f'no grasp for {self.obj} (too wide)'
            return
        gpos, cdir, top = g
        self.obj_z0 = pts[:, 2].mean()
        yaw = yaw_for(cdir)
        if gargs.debug:
            print(f'DEBUG slot {self.slot} pick {self.obj}: extent {np.round(np.ptp(pts, 0), 3)} lo {np.round(pts.min(0), 3)}'
                  f' grasp {np.round(gpos, 3)} close_dir {np.round(cdir, 2)} yaw {yaw:.2f} table {self.table_z:.3f}')
        above = np.array([gpos[0], gpos[1], max(gpos[2] + 0.09, top + 0.06) + rng.uniform(0.0, 0.05)])
        self.move(above, yaw=yaw, grip=0.0)
        self.move(gpos + [0, 0, 0.02], speed=self.speed * 0.6)
        self.move(gpos, speed=self.speed * 0.35)
        self.wait(int(rng.integers(2, 5)))
        self.wait(12, grip=1.0)  # the 2F-85 needs ~0.6 s to close and squeeze
        self.move(gpos + [0, 0, 0.06], speed=self.speed * 0.5)
        self.stage = 'check_grasp'

    def check_grasp(self):
        pts = self.pts(self.obj)
        if gargs.debug:
            print(f'DEBUG slot {self.slot} check {self.obj}: rise {pts[:, 2].mean() - self.obj_z0:.3f} '
                  f'grip {float(self.last_obs["grip"]):.2f} tcp_cmd {np.round(self.pos, 3)} obj_lo {np.round(pts.min(0), 3)}')
            if gargs.snapshots:
                save_snapshots([(self.last_obs[WRIST], self.last_obs[EXTERIOR])], f'debug_{gargs.task}_s{self.slot}_r{self.retries}', ('check',))
        if pts[:, 2].mean() - self.obj_z0 < 0.03:
            if self.retries >= 1:
                self.fail = f'grasp of {self.obj} failed twice'
                return
            self.retries += 1
            self.wait(6, grip=0.0)
            self.move(self.pos + [0, 0, 0.06])
            self.stage = 'plan_pick'
            return
        # Transport: lift so the object clears the destination, move over it, lower it to release height.
        dpts = self.pts(DEST)
        d_lo, d_hi = dpts.min(0), dpts.max(0)
        dest_xy = (d_lo[:2] + d_hi[:2]) / 2 + rng.uniform(-0.01, 0.01, 2)
        drop = self.pos[2] - pts[:, 2].min()  # tcp height above the object's lowest point
        top = d_hi[2]
        transit = max(top, pts[:, 2].min()) + drop + rng.uniform(0.08, 0.12)
        self.move(np.array([self.pos[0], self.pos[1], max(transit, self.pos[2])]), speed=self.speed * 0.8)
        self.move(np.array([dest_xy[0], dest_xy[1], transit]))
        release = top + drop + (rng.uniform(0.02, 0.04) if REL == 'in' else rng.uniform(0.008, 0.015))
        self.move(np.array([dest_xy[0], dest_xy[1], release]), speed=self.speed * 0.5)
        self.wait(int(rng.integers(1, 4)))
        self.wait(10, grip=0.0)
        self.move(self.pos + [0, 0, rng.uniform(0.08, 0.12)], speed=self.speed * 0.6)
        self.stage = 'placed'

    def placed(self):
        self.todo.remove(self.obj)
        self.moved += 1
        self.retries = 0
        if self.todo and self.moved < COUNT:
            self.stage = 'plan_pick'
        else:
            self.stage = 'settle'
            self.wait(30)  # the success check needs the object at rest, gripper away

    def act(self):
        while not self.queue and not self.fail:
            if self.stage == 'settle':
                self.fail = 'script done, no success'
                break
            getattr(self, self.stage)()
        if self.fail:
            return None
        return self.queue.pop(0)


def wire(tcp, yaw, grip, r_home):
    r = rot_z(yaw) @ r_home
    eef = tcp - r[:, 2] * TCP_IN_EEF
    pose = np.concatenate([eef, r.reshape(9)]).astype(np.float32)
    return protocol.single_arm_action({protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: pose},
                                      float(grip))


# ----------------------------------------------------------------------------------------------- writer pipe
class Writer:
    def __init__(self, out: Path):
        self.proc = subprocess.Popen(
            ['uv', 'run', '--extra', 'lerobot_0_3_3', 'python', str(HERE / 'writer.py'), '--out', str(out)],
            cwd=str(Path.home() / 'positronic'), stdin=subprocess.PIPE)

    def send(self, msg):
        b = protocol.encode(msg)
        self.proc.stdin.write(struct.pack('>I', len(b)) + b)

    def close(self):
        self.send({'op': 'close'})
        self.proc.stdin.close()
        self.proc.wait()


def frame_msg(slot, i, dt, obs, target_grip):
    m = {'op': 'frame', 'slot': slot, 't_ns': int(round(i * dt * 1e9)), 'q': obs['joint_pos'],
         'eef_pos': obs['eef_pos'], 'eef_quat': obs['eef_quat'], 'grip': float(obs['grip']),
         'target_grip': float(target_grip), 'image.wrist': obs[WRIST], 'image.exterior': obs[EXTERIOR]}
    if gargs.record_right:
        m['image.exterior_2'] = obs[EXTERIOR_2]
    return m


def save_snapshots(slot_frames, tag, names=('start', 'mid', 'end')):
    import cv2  # noqa: PLC0415
    d = Path(gargs.snapshots)
    d.mkdir(parents=True, exist_ok=True)
    for k, (w, e) in zip(names, slot_frames):
        cv2.imwrite(str(d / f'{tag}_{k}_wrist.png'), cv2.cvtColor(w, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(d / f'{tag}_{k}_exterior.png'), cv2.cvtColor(e, cv2.COLOR_RGB2BGR))


# ----------------------------------------------------------------------------------------------- main loop
def main():
    out = Path(gargs.out) / gargs.task
    writer = Writer(out)
    renv = E.DroidEnv(gargs.num_envs)
    renv._registered[gargs.task] = CAMS  # task_plan registered it already, with this camera set
    solve = renv._joint_targets

    def capture(commands):  # keep the joint targets the env commanded this step (pose_ik output), for the record
        targets = solve(commands)
        renv.nf_targets = targets.detach().cpu().numpy()
        return targets

    renv._joint_targets = capture
    # The generator reads object poses from RoboLab's world directly; positronic's per-step gt_state (a pose read and a
    # contact query per object per clone, each a GPU sync) only slows cluttered scenes down.
    renv._gt_state = lambda slots, *, reset: [{} for _ in slots]
    instr_types = ['default', 'vague', 'specific']
    stats = {'attempts': 0, 'success': 0, 'fail': {}, 'sec': []}
    local = None
    t_all = time.time()
    batch = 0
    while stats['attempts'] < gargs.episodes:
        n = min(gargs.num_envs, gargs.episodes - stats['attempts'])
        # The env is built once with the default phrasing (another phrasing in the token rebuilds the scene); each
        # episode records the text of its own phrasing, drawn here.
        build_type = 'default' if gargs.instruction_type == 'random' else gargs.instruction_type
        t0 = time.time()
        token = {keys.TOKEN_TASK: gargs.task, keys.TOKEN_INSTRUCTION_TYPE: build_type,
                 keys.TOKEN_EPISODE_LENGTH_S: float(max(EP_LEN, 30.0 * COUNT + 15.0)), keys.TOKEN_CAMERAS: CAMS}
        torch.manual_seed(gargs.seed * 100003 + batch)  # the reset events sample with torch's global RNG
        ans = renv.reset(token, n)
        if batch == 0:  # the first reset builds the env, and the build seeds torch with the cfg seed
            torch.manual_seed(gargs.seed * 100003 + batch)
            ans = renv.reset(token, n)
        t_reset = time.time() - t0
        world = renv._world
        dt = float(ans[protocol.FRAME_CONTROL_DT])
        variants = renv._env_cfg._instruction_variants
        if local is None or renv._num_envs != n:
            local = {name: body_points(world, name) for name in set(OBJS) | {DEST}}
        try:
            tpts = world_points(world, 'table', body_points(world, 'table'), 0)
            table_z = float(np.percentile(tpts[:, 2], 99))
        except Exception:
            table_z = 0.0
        obs = [protocol.slot_frame(ans, s)['obs'] for s in range(n)]
        start_xy, already = [], []
        for s in range(n):
            dpts = world_points(world, DEST, local[DEST], s)
            lo, hi = dpts.min(0)[:2] + 0.005, dpts.max(0)[:2] - 0.005
            xy = {o: world_points(world, o, local[o], s).mean(0)[:2] for o in OBJS}
            start_xy.append({k: [round(float(x), 3) for x in v] for k, v in xy.items()})
            # An object that starts on or in the destination (by the scene design, or the randomization) counts as moved.
            already.append([o for o, v in xy.items() if np.all((v > lo) & (v < hi))])
        scripts, frames, active, result, snaps = [], [0] * n, set(range(n)), [None] * n, [[] for _ in range(n)]
        for s in range(n):
            r_home = matrix_from_quat(torch.as_tensor(obs[s]['eef_quat']).reshape(1, 4))[0].double().numpy()
            tcp0 = np.asarray(obs[s]['eef_pos'], dtype=np.float64) + r_home[:, 2] * TCP_IN_EEF
            scripts.append(Script(s, world, local, table_z, r_home, tcp0, OBJS, dt))
            for o in already[s]:
                scripts[s].todo.remove(o)
                scripts[s].moved += 1
            if not scripts[s].todo or scripts[s].moved >= COUNT:  # a demo with no motion: skip it
                scripts[s].fail = 'nothing to move (objects start on the destination)'
            itype = str(rng.choice(instr_types)) if gargs.instruction_type == 'random' else build_type
            writer.send({'op': 'begin', 'slot': s, 'static': {
                'task': resolve_instruction(variants, itype),
                'source': {'generator': 'novafox robolab_datagen/gen.py', 'robolab_task': gargs.task,
                           'instruction_type': str(itype), 'seed': gargs.seed, 'batch': batch, 'slot': s,
                           'rand_object': gargs.rand_object, 'rand_yaw': gargs.rand_yaw}}})
        t1 = time.time()
        steps = 0
        while active:
            actions = {}
            for s in sorted(active):
                scripts[s].last_obs = obs[s]
                a = scripts[s].act()
                if a is None:  # the script gave up on this clone
                    active.discard(s)
                    result[s] = (False, scripts[s].fail)
                    continue
                act = wire(a[0], a[1], a[2], scripts[s].r_home)
                writer.send(frame_msg(s, frames[s], dt, obs[s], a[2]))
                if frames[s] == 0:
                    snaps[s].append((obs[s][WRIST], obs[s][EXTERIOR]))
                frames[s] += 1
                actions[s] = act
            if not actions:
                break
            ans = renv.step(actions)
            steps += 1
            for s in actions:
                writer.send({'op': 'cmd', 'slot': s, 't_ns': int(round((frames[s] - 1) * dt * 1e9)),
                             'q': renv.nf_targets[s].astype(np.float32)})
            for s in list(actions):
                fr = protocol.slot_frame(ans, s)
                obs[s] = fr['obs']
                if frames[s] == 75:
                    snaps[s].append((obs[s][WRIST], obs[s][EXTERIOR]))
                if fr[protocol.FRAME_DONE]:
                    ok = bool(fr[protocol.FRAME_SUCCESS])
                    writer.send(frame_msg(s, frames[s], dt, obs[s], scripts[s].grip))
                    frames[s] += 1
                    snaps[s].append((obs[s][WRIST], obs[s][EXTERIOR]))
                    result[s] = (ok, 'success' if ok else fr.get(keys.FRAME_FAULT, 'timeout'))
                    active.discard(s)
        t_run = time.time() - t1
        for s in range(n):
            ok, why = result[s]
            writer.send({'op': 'end', 'slot': s, 'keep': ok})
            stats['attempts'] += 1
            if ok:
                stats['success'] += 1
                if gargs.snapshots and len(snaps[s]) == 3:
                    save_snapshots(snaps[s], f'{gargs.task}_b{batch}_s{s}')
            else:
                stats['fail'][why] = stats['fail'].get(why, 0) + 1
            print(f'EPISODE {gargs.task} batch {batch} slot {s}: {"OK" if ok else "FAIL"} ({why}) frames {frames[s]}'
                  f' ({frames[s] * dt:.1f} s sim) start {start_xy[s]}')
        stats['sec'].append((t_reset + t_run) / n)
        print(f'BATCH {batch}: {n} clones, reset {t_reset:.1f} s, run {t_run:.1f} s for {steps} steps '
              f'({steps / max(t_run, 1e-6):.2f} steps/s); total {stats["success"]}/{stats["attempts"]}')
        batch += 1
    wall = time.time() - t_all
    summary = {'task': gargs.task, 'attempts': stats['attempts'], 'success': stats['success'],
               'success_rate': stats['success'] / max(1, stats['attempts']), 'fail': stats['fail'],
               'wall_s': wall, 'wall_s_per_attempt': wall / max(1, stats['attempts']),
               'kept_per_hour': 3600 * stats['success'] / wall, 'num_envs': gargs.num_envs}
    print('SUMMARY ' + json.dumps(summary))
    with open(Path(gargs.out) / f'summary_{gargs.task}.json', 'w') as f:
        json.dump(summary, f, indent=1)
    writer.close()
    renv.close()


if __name__ == '__main__':
    if os.environ.get('NF_PROFILE'):
        import cProfile  # noqa: PLC0415
        import pstats  # noqa: PLC0415
        cProfile.run('main()', '/tmp/claude-1000/nf_gen.prof')
        pstats.Stats('/tmp/claude-1000/nf_gen.prof').sort_stats('tottime').print_stats(30)
    else:
        main()
    E.simulation_app.close()
