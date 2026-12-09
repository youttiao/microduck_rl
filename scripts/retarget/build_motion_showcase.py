"""Build the motion showcase: the human skeleton and the duck, side by side,
playing the SAME motion, as the pose files the website's 3D viewer reads.

The viewer (microduck-platform/app/static/replay-viewer.js) is generic: it
takes a SCENE document -- a list of bodies, a list of geoms, and a flat
vertex/index buffer for the meshes -- and a POSES document -- every body's
world position and orientation, frame by frame. The duck's own scene is
already in that format (scene-walk.json / scene-walk.bin). This script:

  * reads the duck's scene and keeps its meshes;
  * adds the HUMAN as 30 boxes (one per CMU bone), at the same scale as the
    rest of the scene, and writes the combined scene;
  * for every motion in the library, computes the duck's body poses (the
    reference channels, plus a leg IK so the feet actually reach the
    reference's foot targets) and the human's bone poses (the forward
    kinematics of the source mocap), on ONE time base, so the two play
    together;
  * writes a poses document and a pose buffer per motion, plus a small SVG
    poster and an entry for the manifest.

Everything is offline: the site never runs a simulator for this.

The human is shown at 0.45 of its real size and standing to the duck's left.
That is a presentation choice, not a retargeting one: the retargeting
happens at the duck's own scale, and the human here is there so a visitor
can see what the duck was asked to copy.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from asf_amc import forward_kinematics, load_amc, load_asf  # noqa: E402
from duck_head_ik import HOME_HEAD, HOME_LEGS  # noqa: E402

# The duck's standing pelvis height (expressive_motions.STAND_HEIGHT): the
# root z minus the mean foot z at the stand.
STAND_HEIGHT = 0.1152

# The expressive reference's channels, in the CSV's order.
REF_CHANNELS = ("roll", "pitch", "yaw", "dz",
                "neck_pitch", "head_pitch", "head_yaw", "head_roll")
STEP_COLS = ("lf_x", "lf_y", "lf_yaw", "lf_z", "rf_x", "rf_y", "rf_yaw", "rf_z",
             "l_contact", "r_contact", "root_x", "root_y")

LEFT_LEG = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle")
RIGHT_LEG = ("right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")
HEAD_JOINTS = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")

# The human is shown at the DUCK's own scale: the same fraction of its own
# size that the duck is of the human's (the retargeting's length scale, 0.117
# m of duck leg against 0.85 m of human leg).
#
# That is not a style choice, it is what makes the two play TOGETHER. The
# retargeting scales the human's path by exactly this factor, so the human
# drawn at this scale walks the same distance as the duck -- and, because the
# reference's foot targets are the human's own foot positions times the same
# factor, the human's feet land where the duck's feet land. The pair is the
# same motion twice.
HUMAN_SCALE = 0.13765
# The human stands BEHIND the duck, far enough that the two do not overlap.
# The duck walks towards +x and the camera looks along +y, so this is to the
# LEFT on screen.
HUMAN_OFFSET = (-0.36, 0.0)

# The camera: a side view along the y axis, so the screen's x is the world's x
# -- the human on the left, the duck on the right, and the walk (which is
# along x) read as a walk rather than as a figure coming towards the lens.
CAM_FORWARD = (0.0, 0.9848, -0.1736)
CAM_DISTANCE = 0.72
CAM_FOVY = 40.0
CAM_LOOKAT_Z = 0.115

# The human's bones, as the SEGMENTS between two joints.
#
# The CMU bone tree is the same for every subject, so the scene's bones are
# built once and shared by every clip; only the LENGTHS differ from subject
# to subject (up to 15% between two of them), and those travel in the pose.
#
# The CMU leg chain is root -> hip -> knee -> ankle -> toe, but the root is a
# virtual origin up at the hips rather than a point on the ground, so the two
# hips hang off the synthetic pelvis -- the midpoint between them -- instead.
SEGMENTS = (
    ("pelvis", "lhipjoint"), ("lhipjoint", "lfemur"), ("lfemur", "ltibia"),
    ("ltibia", "lfoot"), ("lfoot", "ltoes"),
    ("pelvis", "rhipjoint"), ("rhipjoint", "rfemur"), ("rfemur", "rtibia"),
    ("rtibia", "rfoot"), ("rfoot", "rtoes"),
    ("pelvis", "lowerback"), ("lowerback", "upperback"), ("upperback", "thorax"),
    ("thorax", "upperneck"), ("upperneck", "lowerneck"), ("lowerneck", "head"),
    ("thorax", "lclavicle"), ("lclavicle", "lhumerus"), ("lhumerus", "lradius"),
    ("lradius", "lwrist"), ("lwrist", "lhand"), ("lhand", "lfingers"),
    ("lwrist", "lthumb"),
    ("thorax", "rclavicle"), ("rclavicle", "rhumerus"), ("rhumerus", "rradius"),
    ("rradius", "rwrist"), ("rwrist", "rhand"), ("rhand", "rfingers"),
    ("rwrist", "rthumb"),
)

# The width of each bone, in metres at the human's display scale (the human
# stands about 14 cm tall there). Keyed by the joint the segment points AT.
# The cross-section is square, so the roll of a bone about its own axis does
# not show -- which is what lets the bones be aimed by their position alone.
BONE_WIDTH = {
    "head": 0.0115, "upperneck": 0.0044, "lowerneck": 0.0046,
    "thorax": 0.0076, "upperback": 0.0070, "lowerback": 0.0064,
    "lclavicle": 0.0038, "rclavicle": 0.0038,
    "lhumerus": 0.0040, "rhumerus": 0.0040,
    "lradius": 0.0033, "rradius": 0.0033,
    "lwrist": 0.0028, "rwrist": 0.0028,
    "lhand": 0.0030, "rhand": 0.0030,
    "lfingers": 0.0023, "rfingers": 0.0023,
    "lthumb": 0.0023, "rthumb": 0.0023,
    "lhipjoint": 0.0058, "rhipjoint": 0.0058,
    "lfemur": 0.0064, "rfemur": 0.0064,
    "ltibia": 0.0046, "rtibia": 0.0046,
    "lfoot": 0.0036, "rfoot": 0.0036,
    "ltoes": 0.0028, "rtoes": 0.0028,
}
BONE_WIDTH_DEFAULT = 0.0036

# The duck's MJCF: the model the expressive env uses.
DEFAULT_XML = "src/mjlab_microduck/robot/microduck/robot_groundcontact.xml"


# ── the duck ──────────────────────────────────────────────────────────────────

class Duck:
    """The duck's model, and the kinematics the showcase needs from it."""

    def __init__(self, xml: Path):
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        self.qadr = {n: int(self.model.jnt_qposadr[i]) for n, i in self._joints()}
        self.body_ids = list(range(self.model.nbody))
        self.site = {n: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, n)
                     for n in ("left_foot", "right_foot")}
        self.free = int(self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")])
        self._home()

    def _joints(self):
        for i in range(self.model.njnt):
            name = self.model.joint(i).name
            if name:
                yield name, i

    def _home(self):
        self.data.qpos[:] = 0.0
        for name, v in {**HOME_LEGS, **HOME_HEAD}.items():
            if name in self.qadr:
                self.data.qpos[self.qadr[name]] = v
        self.data.qpos[self.free + 3] = 1.0
        self.data.qpos[self.free + 2] = STAND_HEIGHT
        mujoco.mj_forward(self.model, self.data)
        self.home_foot = {n: self.data.site_xpos[s].copy() for n, s in self.site.items()}
        # The trunk's attitude at the stand: the reference's roll and pitch
        # are measured against it.
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
        R = self.data.xmat[bid].reshape(3, 3)
        self.home_rpy = (
            float(np.arctan2(R[2, 1], R[2, 2])),
            float(np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))),
            float(np.arctan2(R[1, 0], R[0, 0])),
        )

    # -- the leg IK ---------------------------------------------------------

    def _set(self, leg, q, root_pos, root_quat):
        self.data.qpos[:] = 0.0
        self.data.qpos[self.free:self.free + 3] = root_pos
        self.data.qpos[self.free + 3:self.free + 7] = root_quat
        for name, v in zip(leg, q):
            self.data.qpos[self.qadr[name]] = v
        mujoco.mj_forward(self.model, self.data)

    def solve_leg(self, leg, target, root_pos, root_quat, q0):
        """The five leg joints that put the foot site on `target`.

        Damped least squares on the foot's position, with the Jacobian taken
        by finite differences. Three equations, five unknowns, so the extra
        freedom is spent on the closest solution rather than on a null-space
        choice.

        `target` is in the world; the root's pose is given, because the
        reference says where the TRUNK is and where the FEET are.

        The foot's HEADING is not solved for. The reference's foot yaw
        channel is not read by anything in the env, and in the CMU clips it
        is not even well defined -- the toe marker points the wrong way on
        some subjects and the angle wraps -- so chasing it wrecks the
        position solve. The foot ends up wherever the leg puts it, which is
        what a duck's foot does anyway.
        """
        site_id = self.site["left_foot" if leg[0].startswith("left") else "right_foot"]
        q = np.array(q0, dtype=float)
        lo = self.model.jnt_range[[self._jid(n) for n in leg], 0]
        hi = self.model.jnt_range[[self._jid(n) for n in leg], 1]

        def residual(qq):
            self._set(leg, qq, root_pos, root_quat)
            p = self.data.site_xpos[site_id]
            return np.array([p[0] - target[0], p[1] - target[1], p[2] - target[2]])

        r = residual(q)
        for _ in range(24):
            if np.abs(r).max() < 2e-4:
                break
            J = np.zeros((3, 5))
            eps = 1e-5
            for j in range(5):
                qp = q.copy()
                qp[j] += eps
                J[:, j] = (residual(qp) - r) / eps
            # Damped least squares: the damping is what keeps the leg from
            # folding through itself when the target is out of reach.
            A = J.T @ J + 1e-3 * np.eye(5)
            dq = -np.linalg.solve(A, J.T @ r)
            step = np.clip(dq, -0.25, 0.25)
            q = np.clip(q + step, lo, hi)
            r = residual(q)
        return q

    def _jid(self, name):
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)

    def _foot_body(self, leg):
        name = "ankle_left" if leg[0].startswith("left") else "ankle_right"
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)

    # -- the poses ---------------------------------------------------------

    def poses(self, ref, steps, home_feet):
        """(frames, nbody, 7) the duck's body poses for one reference.

        `ref` is (frames, 8) the expressive channels, `steps` is (frames, 12)
        the step channels. The feet are solved for: the reference says where
        the trunk is and where the feet are, and the legs are the duck's own
        business.
        """
        n = ref.shape[0]
        out = np.zeros((n, self.model.nbody, 7))
        q_left = np.array([HOME_LEGS[n] for n in LEFT_LEG])
        q_right = np.array([HOME_LEGS[n] for n in RIGHT_LEG])
        for i in range(n):
            roll, pitch, yaw, dz = ref[i, :4]
            R = _zyx(roll, pitch, yaw)
            quat = _r2q(R)
            root = np.array([steps[i, STEP_COLS.index("root_x")],
                             steps[i, STEP_COLS.index("root_y")],
                             STAND_HEIGHT + dz])
            lf = np.array([home_feet["left_foot"][0] + steps[i, 0],
                           home_feet["left_foot"][1] + steps[i, 1],
                           home_feet["left_foot"][2] + steps[i, 3]])
            rf = np.array([home_feet["right_foot"][0] + steps[i, 4],
                           home_feet["right_foot"][1] + steps[i, 5],
                           home_feet["right_foot"][2] + steps[i, 7]])
            q_left = self.solve_leg(LEFT_LEG, lf, root, quat, q_left)
            q_right = self.solve_leg(RIGHT_LEG, rf, root, quat, q_right)
            self.data.qpos[:] = 0.0
            self.data.qpos[self.free:self.free + 3] = root
            self.data.qpos[self.free + 3:self.free + 7] = quat
            for name, v in zip(LEFT_LEG, q_left):
                self.data.qpos[self.qadr[name]] = v
            for name, v in zip(RIGHT_LEG, q_right):
                self.data.qpos[self.qadr[name]] = v
            for k, hname in enumerate(HEAD_JOINTS):
                self.data.qpos[self.qadr[hname]] = HOME_HEAD[hname] + ref[i, 4 + k]
            mujoco.mj_forward(self.model, self.data)
            out[i, :, 0:3] = self.data.xpos
            out[i, :, 3:7] = self.data.xquat
        return out


def _zyx(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def _r2q(R):
    """A rotation matrix -> MuJoCo's (w, x, y, z)."""
    t = float(np.trace(R))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([w, x, y, z])


# ── the human ────────────────────────────────────────────────────────────────

def _box_mesh(direction, length, half_w, half_h):
    """A box from the bone's origin along `direction` -- 8 corners, 12 tris."""
    d = np.asarray(direction, dtype=float)
    n = np.linalg.norm(d)
    d = d / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])
    # Two axes across the bone.
    a = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(a, d))) > 0.9:
        a = np.array([0.0, 1.0, 0.0])
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    corners = []
    for t in (0.0, length):
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            corners.append(d * t + u * (su * half_w) + w * (sv * half_h))
    faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
             (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2),
             (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]
    return np.array(corners, dtype=np.float32), np.array(faces, dtype=np.uint16)


def build_human_scene():
    """The human's bodies, geoms and meshes, in the scene's flat-buffer format.

    One body per bone SEGMENT, and each body's mesh is a UNIT box along the
    body's own +X: the segment's real length differs between CMU subjects,
    and the scene is shared by every clip, so the length cannot live in the
    mesh. It lives in the clip's own pose instead, as the body's X scale --
    so the box stretches from the joint it starts at to the joint it ends at.
    """
    bodies = []
    geoms = []
    meshes = []
    verts = []
    faces = []
    v_off = 0
    f_off = 0
    for a, b in SEGMENTS:
        idx = len(bodies)
        bodies.append(f"{a}>{b}")
        half = 0.5 * BONE_WIDTH.get(b, BONE_WIDTH_DEFAULT)
        corners, tris = _box_mesh((1.0, 0.0, 0.0), 1.0, half, half)
        meshes.append({"name": bodies[-1], "vertexOffset": v_off, "vertexCount": len(corners),
                       "faceOffset": f_off, "faceCount": len(tris)})
        geoms.append({"name": bodies[-1], "body": idx, "pos": [0, 0, 0], "quat": [1, 0, 0, 0],
                      "rgba": [0.86, 0.88, 0.93, 1.0], "mesh": len(meshes) - 1})
        verts.append(corners)
        # The face indices are LOCAL to the mesh: the viewer slices the flat
        # vertex buffer per mesh and the geometry's own indices address that
        # slice, so they start at 0 for every mesh.
        faces.append(tris)
        v_off += len(corners)
        f_off += len(tris)
    vertex = np.concatenate(verts).astype(np.float32) if verts else np.zeros((0, 3), np.float32)
    face = np.concatenate(faces).astype(np.uint16) if faces else np.zeros((0, 3), np.uint16)
    return bodies, geoms, meshes, vertex, face


def _m2q(R):
    q = np.empty(4)
    t = float(np.trace(R))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q[0] = 0.25 * s
        q[1] = (R[2, 1] - R[1, 2]) / s
        q[2] = (R[0, 2] - R[2, 0]) / s
        q[3] = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q[0] = (R[2, 1] - R[1, 2]) / s
        q[1] = 0.25 * s
        q[2] = (R[0, 1] + R[1, 0]) / s
        q[3] = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q[0] = (R[0, 2] - R[2, 0]) / s
        q[1] = (R[0, 1] + R[1, 0]) / s
        q[2] = 0.25 * s
        q[3] = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q[0] = (R[1, 0] - R[0, 1]) / s
        q[1] = (R[0, 2] + R[2, 0]) / s
        q[2] = (R[1, 2] + R[2, 1]) / s
        q[3] = 0.25 * s
    return q


def _align_quat(dirs):
    """One quaternion per direction: the rotation that takes +X onto it.

    The bone's box is drawn along the body's own +X, so this is what turns the
    box from "a box" into "this bone, pointing this way". The roll about the
    bone is arbitrary -- a box has no handedness -- so the up vector just
    keeps the roll from flipping when the bone passes through vertical.
    """
    d = np.asarray(dirs, dtype=float)
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    up = np.array([0.0, 0.0, 1.0])
    u = up[None, :] - np.sum(d * up[None, :], axis=1, keepdims=True) * d
    vertical = np.linalg.norm(u, axis=1) < 1e-6
    if np.any(vertical):
        alt = np.array([0.0, 1.0, 0.0])
        u[vertical] = alt[None, :] - np.sum(
            d[vertical] * alt[None, :], axis=1, keepdims=True) * d[vertical]
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    s = np.cross(d, u)
    R = np.stack([d, u, s], axis=2)
    return np.stack([_m2q(r) for r in R])


# ── the manifest ─────────────────────────────────────────────────────────────

# What each CMU clip is. The English is CMU's own description of the trial
# (the site's licence note points at it); the Chinese name and the one-line
# blurb are ours, for a page a visitor reads in one glance.
CLIPS = {
    "01_01": ("前庭跳跃", "朝前跳，然后转身", "playground - forward jumps, turn around"),
    "01_02": ("攀爬", "爬上器械", "playground - climb"),
    "01_03": ("挂着荡", "爬上去挂着荡", "playground - climb, hang, swing"),
    "01_04": ("攀爬", "爬上器械", "playground - climb"),
    "01_05": ("爬过去钻出来", "从下面钻过去", "playground - climb, go under"),
    "01_06": ("荡腿落下", "坐着荡腿，慢慢落到地面", "playground - climb, sit, dangle legs, descend"),
    "01_07": ("坐着跳下", "挂着腿跳下来", "playground - climb, sit, dangle legs, jump down"),
    "01_08": ("后仰落地", "荡着腿往后仰，再落到地面", "playground - climb, sit, dangle legs, rock back, lower self to ground"),
    "01_09": ("挂住荡下来", "伸直手臂挂着，荡下来再坐���地上", "playground - climb, hang, hold self up with arms straight, swing, drop, sit, dangle legs, go under"),
    "01_10": ("后仰荡下", "荡起来往后仰，再松手掉下���", "playground - climb, swing, lean back, drop"),
    "01_11": ("挂着探身", "挂住身体往前探，再跳下来", "playground - climb, hang, lean over, jump down"),
    "01_12": ("拉上来坐下", "拉着自己上去，挂着腿坐到地面", "playground - climb, pull up, dangle, sit, lower self to ground"),
    "01_13": ("钻过去跳下", "爬过去从下面穿过，再跳下���", "playground - climb, go under, jump down"),
    "01_14": ("跳下荡腿", "跳下来以后用腿蹬住", "playground - climb, jump down, dangle, legs push off against"),
    "05_01": ("走路", "普通的走路", "walk"),
    "05_02": ("手臂舞", "手臂 expressive，转身", "dance - expressive arms, pirouette"),
    "05_03": ("侧身平衡", "侧着身子保持平衡，边转边收手臂", "dance - sideways arabesque, turn step, folding arms"),
    "05_04": ("侧身弯腰", "侧身平衡，往后弯腰", "dance - sideways arabesque, folding arms, bending back"),
    "05_05": ("高抬腿", "把腿抬到髋那么高，边转边跳", "dance - quasi-cou-de-pied, raised leg above hip-height, jete en tourant"),
    "05_06": ("侧手翻起跳", "像侧手翻一样起手，然后连转再跳", "dance - cartwheel-like start, pirouettes, jete"),
    "05_07": ("小跳转", "小跳着转，轴心还偏着", "dance - small jetes, attitude/arabesque, shifted-axis pirouette, turn"),
    "05_08": ("空中划圈", "腿在空中划一个圈，再跳再转", "dance - rond de jambe in the air, jete, turn"),
    "05_09": ("前后滑步", "脚往前后再往后滑", "dance - glissade devant, glissade derriere, attitude/arabesque"),
    "05_10": ("前后滑步", "脚往前后再往后滑", "dance - glissade devant, glissade derriere, attitude/arabesque"),
    "05_11": ("侧步转圈", "横着走两步，转一个圈", "dance - sideways steps, pirouette"),
    "05_12": ("举臂转上身", "手臂举高，脚尖点地，上身转", "dance - arms held high, pointe tendue a terre, upper body rotation"),
    "05_13": ("小跳转圈", "小跳着转圈", "dance - small jetes, pirouette"),
    "05_14": ("后抬腿", "把腿往后抬起来保持平衡", "dance - retire derriere, attitude/arabesque"),
    "05_15": ("后抬腿", "把腿往后抬起来保持平衡", "dance - retire derriere, attitude/arabesque"),
    "05_16": ("下砍跳转", "脚砍下去再转着跳", "dance - coupe dessous, jete en tourant"),
    "05_17": ("大跳转身", "脚砍下去，转一个大跳", "dance - coupe dessous, grand jete en tourant"),
    "05_18": ("跳起后仰", "跳起来，往后弯腰", "dance - attitude/arabesque, jete en tourant, bending back"),
    "05_19": ("跳起后仰", "跳起来，往后弯腰", "dance - attitude/arabesque, jete en tourant, bending back"),
    "05_20": ("跳起后仰", "跳起来，往后弯腰", "dance - attitude/arabesque, jete en tourant, bending back"),
    "09_01": ("跑步", "跑", "run"),
    "09_02": ("跑步", "跑", "run"),
    "09_03": ("跑步", "跑", "run"),
    "09_04": ("跑步", "跑", "run"),
    "09_05": ("跑步", "跑", "run"),
    "09_06": ("跑步", "跑", "run"),
    "09_07": ("跑步", "跑", "run"),
    "09_08": ("跑步", "跑", "run"),
    "09_09": ("跑步", "跑", "run"),
    "09_10": ("跑步", "跑", "run"),
    "09_11": ("跑步", "跑", "run"),
    "09_12": ("横着走", "往前、往后、横着走", "navigate - walk forward, backward, sideways"),
    "17_01": ("愤怒地走", "带着脾气地走", "walk with anger, frustration"),
    "17_02": ("愤怒地走", "带着脾气地走", "walk with anger, frustration"),
    "17_03": ("悄悄走", "踮着脚走", "walk stealthily"),
    "17_04": ("悄悄走", "踮着脚走", "walk stealthily"),
    "17_05": ("蹒跚", "一瘸一拐地走", "walk/hobble"),
    "17_06": ("吹口哨走路", "吹着口哨，晃晃悠悠地走", "whistle, walk jauntily"),
    "17_07": ("吹口哨走路", "吹着口哨，晃晃悠悠地走", "whistle, walk jauntily"),
    "17_08": ("沉重的走", "很重的人走路的样子", "muscular, heavyset person's walk"),
    "17_09": ("沉重的走", "很重的人走路的样子", "muscular, heavyset person's walk"),
    "17_10": ("出拳", "打拳", "boxing"),
    "43_01": ("走路", "普通的走路", "walk"),
    "43_02": ("抓杆荡身", "抓住横杆，身体前后荡", "playground - grip bar, swing body"),
    "43_03": ("抓杆荡身", "抓住横杆，身体前后荡", "playground - grip bar, swing body"),
}


def _slug_to_clip(slug: str) -> str | None:
    """Cmu05T05DanceHighKick -> 05_05."""
    if not slug.startswith("Cmu"):
        return None
    rest = slug[3:]
    if len(rest) < 4 or rest[2] != "T":
        return None
    return f"{rest[:2]}_{rest[3:5]}"


def _read_header(path: Path) -> dict:
    """The CSV's '#' comment: the retargeting's own parameters."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines()[:2]:
        if not line.startswith("#"):
            continue
        for k, v in _PARAMS.findall(line):
            out[k] = float(v) if "." in v or "e" in v else int(v)
    return out


_PARAMS = __import__("re").compile(r"(\w+)=([-\d.]+)")


def _human_motion(pos, names, i0, i1, src_t, times, time_scale, length_scale,
                  home_left_foot, fps=120.0):
    """The human's bone poses on the duck's time base.

    The source clip is cut to the SAME window the reference was cut to, and
    the time is stretched by the same factor, so the two play together: the
    human is doing exactly the motion the duck was asked to copy, slowed down
    to the speed the duck has to move at.

    The positions are put in the SAME frame the retargeting used -- the one
    built from the body's own up direction -- because that is the frame the
    duck's reference was measured in. A mocap file's own axes mean nothing
    (CMU's are not z-up), so drawing the human in the file's axes would show
    a person lying on their side next to a duck standing up.

    The scale is the retargeting's OWN length scale, and the heading is the
    reference's own start heading. That is what makes the pair one motion
    twice: the reference's foot targets are the human's foot positions times
    that scale, turned by that heading -- so the human's feet land exactly
    where the duck's feet land, and the human's pelvis follows the duck's
    root.
    """
    from retarget_human import (_frames, _moving_median, gravity_frame,
                                resolve_joints, zyx_euler)

    idx = resolve_joints(names)
    posw = pos[i0:i1]
    r_t, _ = _frames(posw, idx, want_ears=True)
    r_ref = gravity_frame(r_t)
    _, _, yaw = zyx_euler(np.einsum("ij,njk->nik", r_ref.T, r_t))
    yaw0 = float(yaw[0])

    # The body's own shape, in the reference frame: the pelvis's start at the
    # origin, so the pose is not flattened.
    pelvis_i = names.index("pelvis")
    P = (posw - posw[0:1, pelvis_i, :]) @ r_ref
    # The lowest the feet ever get is the ground.
    feet = [names.index(n) for n in ("lfoot", "rfoot", "ltoes", "rtoes") if n in names]
    P[:, :, 2] -= float(P[:, feet, 2].min())

    # The clip's own travel through the lab is removed, exactly as the
    # reference removes it: the reference is in place (the duck steps where it
    # stands), so the human beside it has to be in place too -- otherwise the
    # two walk apart and the page stops showing one motion twice.
    drift = _moving_median(P[:, pelvis_i, :2], max(1, int(round(1.0 * fps))))
    P[:, :, :2] -= (drift - drift[0])[:, None, :]

    # The reference's own start heading, and its own length scale.
    c, s = math.cos(yaw0), math.sin(yaw0)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    W = (P @ Rz.T) * length_scale

    # The human stands behind the duck, so their frames land where the duck's
    # do: the human's left foot starts on the duck's left foot.
    lfoot_i = names.index("lfoot")
    origin = np.array([
        home_left_foot[0] + HUMAN_OFFSET[0] - W[0, lfoot_i, 0],
        home_left_foot[1] + HUMAN_OFFSET[1] - W[0, lfoot_i, 1],
        0.0,
    ])

    # The human plays the SAME stretch of the clip the reference came from,
    # on the duck's (slowed) time base.
    t_win = src_t[i0:i1]
    t_src = np.asarray(times, dtype=float) / max(time_scale, 1e-9)
    j = np.clip(np.searchsorted(t_win, t_src) - 1, 0, max(len(t_win) - 2, 0))
    frac = np.clip((t_src - t_win[j]) / np.maximum(t_win[j + 1] - t_win[j], 1e-9), 0.0, 1.0)
    Wout = ((1.0 - frac)[:, None, None] * W[j] + frac[:, None, None] * W[j + 1])

    # The segments: from the joint they start at to the joint they end at.
    ja = np.array([names.index(a) for a, _ in SEGMENTS])
    jb = np.array([names.index(b) for _, b in SEGMENTS])
    pa = origin + Wout[:, ja, :]
    pb = origin + Wout[:, jb, :]
    d = pb - pa
    length = np.linalg.norm(d, axis=2)
    quats = np.stack([_align_quat(d[f]) for f in range(len(d))])
    poses = np.concatenate([pa, quats, length[:, :, None]], axis=2)
    return poses, Wout + origin


def _poster_svg(joints, width=360, height=230):
    """A side view of the human, drawn from its bones.

    Three moments of the same motion, drawn over each other, with the two
    legs in different colours: a card has to show that it is a MOTION, and
    the legs are the part that moves.
    """
    if joints is None or len(joints) == 0:
        return ""
    names = list(joints[0].keys())
    idx = {n: i for i, n in enumerate(names)}
    if not all(a in idx and b in idx for a, b in SEGMENTS):
        return ""
    frames = sorted({len(joints) // 4, len(joints) // 2, 3 * len(joints) // 4})
    xs, zs = [], []
    for f in frames:
        for a, b in SEGMENTS:
            xs.append(joints[f][a][0])
            zs.append(joints[f][a][2])
    ground = min(zs)
    pad = 0.012
    x0, x1 = min(xs) - pad, max(xs) + pad
    z0, z1 = ground - pad, max(zs) + pad
    s = min(width * 0.88 / max(x1 - x0, 1e-6), height * 0.88 / max(z1 - z0, 1e-6))
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2

    def px(x, z):
        return (width / 2 + (x - cx) * s, height - (height / 2 + (z - cz) * s))

    lines = []
    gx0, gy = px(x0, ground)
    gx1, _ = px(x1, ground)
    lines.append(f'<line x1="{gx0:.1f}" y1="{gy:.1f}" x2="{gx1:.1f}" y2="{gy:.1f}" '
                 f'stroke="#3c4d63" stroke-width="1.2"/>')
    for f in frames:
        for a, b in SEGMENTS:
            left = a.startswith("l")
            right = a.startswith("r")
            if left:
                colour, op = "#f2b544", "0.95"
            elif right:
                colour, op = "#5bc8d6", "0.85"
            else:
                colour, op = "#9fb4c8", "0.7"
            x0p, z0p = joints[f][a][0], joints[f][a][2]
            x1p, z1p = joints[f][b][0], joints[f][b][2]
            p = px(x0p, z0p)
            q = px(x1p, z1p)
            lines.append(
                f'<line x1="{p[0]:.1f}" y1="{p[1]:.1f}" x2="{q[0]:.1f}" y2="{q[1]:.1f}" '
                f'stroke="{colour}" stroke-width="{2.4 if left or right else 1.6}" '
                f'stroke-linecap="round" opacity="{op}"/>')
    return ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 %d %d' width='%d' height='%d'>"
            "<rect width='%d' height='%d' fill='none'/>%s</svg>") % (
        width, height, width, height, width, height, "".join(lines))


# ── the build ────────────────────────────────────────────────────────────────

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motions", type=Path,
                    default=Path("src/mjlab_microduck/tasks/motion_data"))
    ap.add_argument("--cmu", type=Path, default=Path("cmu_raw"),
                    help="the directory of CMU .asf / .amc pairs")
    ap.add_argument("--out", type=Path, required=True,
                    help="the website's static directory for the showcase")
    ap.add_argument("--scene", type=Path, required=True,
                    help="the platform's replay directory (scene-walk.json + .bin)")
    ap.add_argument("--xml", type=Path, default=Path(DEFAULT_XML))
    ap.add_argument("--fps", type=float, default=120.0)
    args = ap.parse_args(argv)

    scene_doc = json.loads((args.scene / "scene-walk.json").read_text(encoding="utf-8"))
    scene_bin = (args.scene / "scene-walk.bin").read_bytes()
    vb = scene_doc["vertexBytes"]
    fb = scene_doc["faceBytes"]
    old_verts = np.frombuffer(scene_bin[:vb], dtype=np.float32).reshape(-1, 3)
    old_faces = np.frombuffer(scene_bin[vb:vb + fb], dtype=np.uint16).reshape(-1, 3)
    old_vertex_count = len(old_verts)

    # The human's skeleton: CMU's, which every subject shares.
    skels = {}
    for asf in sorted(args.cmu.glob("*.asf")):
        skels[asf.stem] = load_asf(asf)
    if not skels:
        print(f"no .asf under {args.cmu}", file=sys.stderr)
        return 1
    ref_skel = next(iter(skels.values()))

    h_bodies, h_geoms, h_meshes, h_verts, h_faces = build_human_scene()

    merged = dict(scene_doc)
    merged["scene"] = "motions"
    merged["bodies"] = list(scene_doc["bodies"]) + h_bodies
    merged["geoms"] = list(scene_doc["geoms"]) + [
        dict(g, body=g["body"] + len(scene_doc["bodies"]), mesh=g["mesh"] + len(scene_doc["meshes"]))
        for g in h_geoms]
    # The human's meshes are appended to the duck's buffers, so both of their
    # offsets have to be rebased: the vertices onto the duck's vertex buffer,
    # the faces onto the duck's FACE buffer (the viewer reads the faces from
    # vertexBytes onward, and a face offset that is not rebased points into
    # the duck's triangles -- which is why the human was invisible).
    merged["meshes"] = list(scene_doc["meshes"]) + [
        dict(m,
             vertexOffset=m["vertexOffset"] + old_vertex_count,
             faceOffset=m["faceOffset"] + len(old_faces))
        for m in h_meshes]
    merged["meshFile"] = "scene-motions.bin"
    merged["vertexBytes"] = vb + len(h_verts) * 12
    merged["faceBytes"] = fb + len(h_faces) * 6
    merged["vertexCount"] = old_vertex_count + len(h_verts)
    merged["faceCount"] = len(old_faces) + len(h_faces)
    merged["humanScale"] = HUMAN_SCALE
    merged["humanBodies"] = len(h_bodies)
    merged["humanOffset"] = list(HUMAN_OFFSET)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scene-motions.bin").write_bytes(
        old_verts.tobytes() + h_verts.astype(np.float32).tobytes()
        + old_faces.tobytes() + h_faces.astype(np.uint16).tobytes())
    (args.out / "scene-motions.json").write_text(
        json.dumps(merged, indent=1, ensure_ascii=False), encoding="utf-8")

    duck = Duck(args.xml)
    entries = []
    for csv_path in sorted(args.motions.glob("*.csv")):
        slug = csv_path.stem
        a = np.loadtxt(csv_path, delimiter=",", comments="#")
        t = a[:, 0]
        ref = a[:, 1:9]
        steps = a[:, 17:17 + len(STEP_COLS)] if a.shape[1] >= 29 else None
        if steps is None:
            print(f"  skip {slug}: no step channels", file=sys.stderr)
            continue
        header = _read_header(csv_path)
        clip = _slug_to_clip(slug)
        human = None
        joints = None
        hnames = None
        if clip and (args.cmu / f"{clip}.amc").exists():
            skel = skels.get(clip[:2], ref_skel)
            pos, rot, hnames = forward_kinematics(skel, load_amc(args.cmu / f"{clip}.amc", skel), args.fps)
            from asf_amc import add_pelvis, canonical_index, detect_scale
            pos, rot, hnames, _ = add_pelvis(pos, rot, hnames, canonical_index(hnames))
            pos = pos * detect_scale(pos, hnames)
            time_scale = header.get("time_scale", 1.0)
            length_scale = header.get("length_scale", HUMAN_SCALE)
            # The human plays the SAME stretch of the clip the reference came
            # from, on the duck's (slowed) time base.
            from retarget_human import pick_active_window
            i0, i1 = pick_active_window(pos, hnames, args.fps, 10.0)
            src_t = np.arange(len(pos)) / args.fps
            human, joints = _human_motion(pos, hnames, i0, i1, src_t, t,
                                          time_scale, length_scale,
                                          duck.home_foot["left_foot"], args.fps)

        duck_poses = duck.poses(ref, steps, duck.home_foot)
        frames = duck_poses.shape[0]
        # The pose buffer carries a scale per body: the duck's own bodies do
        # not need one (1), but the human's bones do -- each bone's box is a
        # unit long and is stretched to the bone's real length, which differs
        # from subject to subject and so cannot live in the shared scene.
        duck_poses = np.concatenate(
            [duck_poses, np.ones((frames, duck_poses.shape[1], 1))], axis=2)
        if human is not None:
            poses = np.concatenate([duck_poses, human], axis=1)
        else:
            poses = duck_poses
        buf = poses.astype(np.float32)
        (args.out / f"{slug}.bin").write_bytes(buf.tobytes())
        # The camera follows the MIDDLE of the pair, so the human does not
        # walk out of the frame while the duck stays in it.
        duck_trunk = duck_poses[:, 1, 0:3]
        if human is not None:
            mid = 0.5 * (duck_trunk + joints[:, hnames.index("pelvis"), 0:3])
        else:
            mid = duck_trunk
        lookat = np.stack([mid[:, 0], mid[:, 1],
                           np.full(frames, CAM_LOOKAT_Z)], axis=1).astype(np.float32)
        (args.out / f"{slug}.camera.bin").write_bytes(lookat.tobytes())

        doc = {
            "slug": slug,
            "frames": frames,
            "bodies": poses.shape[1],
            "hz": 50,
            "stride": 8,
            "poseFile": f"{slug}.bin",
            "poseBytes": int(buf.nbytes),
            "duration_s": round(float(t[-1] - t[0]), 3),
            "hasHuman": human is not None,
            "camera": {
                "offset": [0.0, 0.0, 0.0],
                "forward": list(CAM_FORWARD),
                "distance": CAM_DISTANCE,
                "fovy": CAM_FOVY,
                "lookat_z": CAM_LOOKAT_Z,
                "file": f"{slug}.camera.bin",
                "bytes": int(lookat.nbytes),
            },
        }
        (args.out / f"{slug}.json").write_text(
            json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")

        info = CLIPS.get(clip) if clip else None
        entry = {
            "slug": slug,
            "name": info[0] if info else slug,
            "blurb": info[1] if info else "",
            "source": info[2] if info else "",
            "clip": clip,
            "duration_s": doc["duration_s"],
            "hasHuman": human is not None,
            "lengthScale": header.get("length_scale"),
            "timeScale": header.get("time_scale"),
        }
        if joints is not None:
            poster = _poster_svg(
                [{n: joints[f, i] for i, n in enumerate(hnames)} for f in range(len(joints))])
            if poster:
                (args.out / f"{slug}.svg").write_text(poster, encoding="utf-8")
                entry["poster"] = f"{slug}.svg"
        entries.append(entry)
        print(f"  {slug}: {frames} frames, {poses.shape[1]} bodies"
              f"{' + human' if human is not None else ''}")

    (args.out / "motions.json").write_text(
        json.dumps({"motions": entries}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(entries)} motions to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
