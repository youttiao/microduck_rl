"""Human motion -> MicroDuck "Tremendous" reference channels.

Reads 3D joint positions and writes the CSV the expressive-motion env expects.

Why joint positions and not SMPL parameters
--------------------------------------------
The expressive env only needs three things about the human: the trunk's
orientation, the trunk's height, and the head's orientation. All three are
readable from joint positions alone, so no body model (SMPL / SMPL-X) is
involved -- which keeps this retargeting code clear of the SMPL-X licence and
lets ANY dataset that ships 3D joint positions be a source.

The target format
-----------------
`mjlab_microduck.tasks.expressive_motions.REF_CHANNELS`, 8 channels, all as
offsets from the standing pose:

    roll, pitch   trunk orientation (ZYX Euler of trunk_base, rad).
                  pitch > 0 = nose DOWN (bow), < 0 = chest out.
                  roll  > 0 = right side down.
    yaw           trunk yaw relative to the heading at the start of the motion.
    dz            trunk height offset (m): root z - mean foot z, minus its
                  value at the start of the motion.
    neck_pitch    > 0 = neck back / head high   (HOME 0.349, [-1.571, 1.047])
    head_pitch    > 0 = nod down (chin down)     (HOME 0.349, [-1.571, 1.571])
    head_yaw      > 0 = look LEFT                (HOME 0, +-2.967)
    head_roll     tilt                           (HOME 0, +-0.436)

The four head channels are joint offsets from the duck's HOME, exactly as the
env measures them (`_servo_joint_pos - _servo_default_joint_pos`).

The CSV is `t` + 8 values + 8 time derivatives, 50 Hz, with `#` comments.
The env reads it with `np.loadtxt(..., delimiter=",", comments="#")` and takes
column 0 as time, 1..8 as the values, 9..16 as the derivatives.

Frames
------
Everything here uses the duck's convention: x = forward, y = left, z = up,
right-handed, and the trunk's orientation as a ZYX Euler (roll about forward,
pitch about left, yaw about up). The human's trunk and head frames are built
to match, so the trunk channels transfer directly.

Usage
-----
    python retarget_human.py --joints motion.npy --joint-names names.json \
                             --out motion.csv

See `JOINT_ALIASES` for the joint names it understands and `load_joints` for
the accepted input formats.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from duck_head_ik import DuckHeadIK  # noqa: E402

REF_CHANNELS = ("roll", "pitch", "yaw", "dz",
                "neck_pitch", "head_pitch", "head_yaw", "head_roll")

# Joint names we understand, with the aliases each dataset uses for them.
JOINT_ALIASES = {
    "pelvis":     ("pelvis", "root", "hips", "hip", "pelvis_joint"),
    "head":       ("head", "head_joint"),
    "neck":       ("neck", "neck_joint", "base_of_spine", "spine", "spine1", "spine2",
                   "lowerneck", "upperneck"),
    "l_hip":      ("left_hip", "l_hip", "hip_l", "leftupleg", "lhipjoint"),
    "r_hip":      ("right_hip", "r_hip", "hip_r", "rightupleg", "rhipjoint"),
    # LAFAN1's "LeftShoulder" is a clavicle; the shoulder JOINT position is
    # "LeftArm", so that one has to win.
    "l_shoulder": ("leftarm", "left_shoulder", "l_shoulder", "shoulder_l",
                   "lhumerus", "lclavicle"),
    "r_shoulder": ("rightarm", "right_shoulder", "r_shoulder", "shoulder_r",
                   "rhumerus", "rclavicle"),
    "l_foot":     ("left_foot", "l_foot", "foot_l", "left_ankle", "l_ankle", "lfoot"),
    "r_foot":     ("right_foot", "r_foot", "foot_r", "right_ankle", "r_ankle", "rfoot"),
    "l_ear":      ("left_ear", "l_ear", "ear_l"),
    "r_ear":      ("right_ear", "r_ear", "ear_r"),
    "l_toe":      ("left_toe", "l_toe", "toe_l", "lefttoe", "lefttoebase", "left_foot_tip",
                   "ltoes"),
    "r_toe":      ("right_toe", "r_toe", "toe_r", "righttoe", "righttoebase", "right_foot_tip",
                   "rtoes"),
}

# The 12 step channels the expressive env reads, in the CSV's order.
STEP_COLS = ("lf_x", "lf_y", "lf_yaw", "lf_z", "rf_x", "rf_y", "rf_yaw", "rf_z",
             "l_contact", "r_contact", "root_x", "root_y")

# The duck's leg length (root z - foot z at the standing pose), and the
# practical workspace the stepping reference upstream tuned its rewards
# against: a foot lifts ~18 mm and travels ~45 mm, the root moves ~40 mm.
DUCK_LEG_LENGTH = 0.117
REFERENCE_FOOT_TRAVEL = 0.045

# A human's leg, hip joint to floor.
HUMAN_LEG_LENGTH = 0.85

# A human's foot counts as "planted" while it is within this of the ground.
DEFAULT_CONTACT_HEIGHT = 0.03

# The duck's swing clearance ceiling. Its own recorded motions lift a foot
# 16-18 mm (demo_walk.csv, tremendous_steps.csv) and the stepping reward
# taxes a lift beyond 50 mm, so anything above ~25 mm is a reference the
# policy can never earn.
DEFAULT_MAX_CLEARANCE = 0.025

# The duck's standing pelvis height (expressive_motions.STAND_HEIGHT). Used to
# report the scale, not in the maths.
TARGET_STAND_HEIGHT = 0.1152

# A human squat moves the pelvis ~0.4 m down; the duck can only drop ~15 mm.
# 0.035 puts a full human squat just inside the duck's range.
DEFAULT_HEIGHT_SCALE = 0.035

# ── The duck's expressive envelope ────────────────────────────────────────────
# The trunk's attitude on PLANTED feet is not free. The feet are on the
# ground, so the trunk's YAW comes out of the two hip yaw joints and
# nothing else: left_hip_yaw is [-0.436, 0.524] and right_hip_yaw
# [-0.524, 0.436], so the expressive env's own reference test bounds the
# trunk yaw by min(-left.lo, right.hi) - 0.05 = 0.386 rad.
#
# A human pirouette is 344 degrees. The duck's hips give 22. A reference
# past that is not a hard target, it is a target the policy can never earn
# -- the same reason the swing clearance is capped at 25 mm and the foot
# travel at 45 mm. So the trunk is clamped to the envelope, and the
# clipping is REPORTED: a clip that loses its spin should be seen, not
# silently shipped as "a dance".
#
# Roll and pitch are looser: the ankle can absorb them (the hip roll is
# only +-0.384, but v3 shipped a 0.55 roll reference on a wider-hip-roll
# model), so the bounds are the widest the project has ever validated.
MAX_TRUNK_YAW = 0.386
MAX_TRUNK_ROLL = 0.55
MAX_TRUNK_PITCH = 0.75

# The env's own overspeed threshold (expressive_motions.DataMotion.overspeed,
# 5 rad/s by default). The expressive reference's rates must stay under it --
# tests/test_expressive_dance.py asserts |rate| <= overspeed * 1.1 -- and a
# 25 cm robot tumbles at 3.5-5.5 rad/s naturally, so a mocap clip that asks
# for a 75 rad/s trunk spin is asking for something no policy can track.
# The rate limiter is the safety net: it turns a spike in the source into a
# ramp the duck can actually follow.
DEFAULT_MAX_RATE = 5.0       # rad/s, the angular channels
DEFAULT_MAX_RATE_DZ = 0.30   # m/s, the height channel

DEFAULT_XML = "src/mjlab_microduck/robot/microduck/robot_groundcontact.xml"


# ---------------------------------------------------------------- helpers

def _norm(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _orthonormalise(left_axis: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a right-handed (x=forward, y=left, z=up) frame.

    `left_axis` and `up` need not be perpendicular; `up` is re-orthogonalised
    against `left_axis`. Returns (forward, left, up).
    """
    u = up - left_axis * float(np.dot(left_axis, up))
    u = _norm(u)
    fwd = np.cross(left_axis, u)        # x = left x up
    fwd = _norm(fwd)
    left = np.cross(u, fwd)             # y = up x forward
    left = _norm(left)
    return fwd, left, u


def _fit_permutation(R_file: np.ndarray, R_t: np.ndarray) -> tuple[np.ndarray, float]:
    """The signed permutation M with R_file[n] @ M ~= R_t[n], and its error.

    A motion file's joint frames all share the ROOT's rest axes, and the
    duck's convention is x = forward, y = left, z = up. The two differ by
    one fixed signed permutation -- but WHICH one depends on the file
    (CMU's BVH is z-up with the character along +X, LAFAN1's is y-up along
    +Z), and guessing it is how a head ends up 90 degrees out. So the data
    decides: try all 48 signed permutations and keep the one that fits the
    trunk's geometric frame best.
    """
    n = len(R_file)
    step = max(1, n // 400)          # a few hundred frames are plenty
    Rf, Rt = R_file[::step], R_t[::step]
    best: tuple[np.ndarray, float] | None = None
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            M = np.zeros((3, 3))
            for a, c in enumerate(perm):
                M[c, a] = signs[a]
            err = float(np.median(np.linalg.norm(
                np.einsum("nij,jk->nik", Rf, M) - Rt, axis=(1, 2))))
            if best is None or err < best[1]:
                best = (M, err)
    assert best is not None
    return best


def _axis_convention(R_t: np.ndarray, rotations: np.ndarray, rot_names: list[str],
                     idx: dict[str, int]) -> np.ndarray:
    """The motion file's axis convention, as a signed permutation.

    The reference joint is the one whose accumulated FK rotation tracks the
    geometric trunk frame best: the neck follows the spine's bend, the
    pelvis does not.
    """
    best: tuple[np.ndarray, float] | None = None
    for name in ("neck", "pelvis"):
        if name not in idx or name not in rot_names:
            continue
        cand = _fit_permutation(rotations[:, rot_names.index(name)], R_t)
        if best is None or cand[1] < best[1]:
            best = cand
    if best is None:
        raise ValueError("no reference joint with FK rotations")
    return best[0]


def _frames(joints: np.ndarray, idx: dict[str, int], want_ears: bool,
            rotations: np.ndarray | None = None,
            rot_names: list[str] | None = None
            ) -> tuple[np.ndarray, np.ndarray]:
    """Trunk and head rotation matrices per frame, columns = (fwd, left, up).

    Both frames are built from the SKELETON, never from the file's world
    axes: the up direction comes from the neck, the left from the
    shoulders. That makes the result independent of whatever axis
    convention the motion file happens to use -- CMU's BVH is z-up,
    LAFAN1's is y-up, and reading the latter's world axes as z-up turns a
    standing human into a 90-degree lean.

    `rotations` (the FK joint rotations, when the source has them) supplies
    the head's twist. Without it -- and without ear joints -- the head's
    yaw and roll cannot be recovered from positions alone, because the head
    is a single rigid body hanging off the neck.
    """
    n = joints.shape[0]
    R_t = np.zeros((n, 3, 3))
    pelvis = joints[:, idx["pelvis"]]
    ls = joints[:, idx["l_shoulder"]]
    rs = joints[:, idx["r_shoulder"]]
    head = joints[:, idx["head"]]
    neck = joints[:, idx["neck"]] if "neck" in idx else 0.5 * (ls + rs)
    have_ears = want_ears and "l_ear" in idx and "r_ear" in idx

    head_rot = None
    if rotations is not None and rot_names is not None and "head" in rot_names:
        head_rot = rotations[:, rot_names.index("head")]

    for i in range(n):
        # --- trunk -------------------------------------------------------
        left = _norm(ls[i] - rs[i])                 # right shoulder -> left shoulder
        up_raw = _norm(neck[i] - pelvis[i])
        fwd, lft, up = _orthonormalise(left, up_raw)
        R_t[i] = np.stack([fwd, lft, up], axis=1)

    # --- head ------------------------------------------------------------
    if head_rot is not None:
        # The head is one rigid body hanging off the neck, so its twist has
        # to come from the FK rotations -- but they are in the FILE's axis
        # convention, which is not the duck's. One fixed signed permutation
        # maps one onto the other, and the trunk's geometric frame says
        # which one it is.
        M = _axis_convention(R_t, rotations, rot_names, idx)
        R_h = np.einsum("nij,jk->nik", head_rot, M)
        return R_t, R_h

    R_h = np.zeros((n, 3, 3))
    for i in range(n):
        up_h_raw = _norm(head[i] - neck[i])
        if have_ears:
            left_h = _norm(joints[i, idx["l_ear"]] - joints[i, idx["r_ear"]])
        else:
            # No ears and no rotations: the head's twist is unrecoverable.
            left_h = _norm(ls[i] - rs[i])
        fwd_h, lft_h, up_h = _orthonormalise(left_h, up_h_raw)
        R_h[i] = np.stack([fwd_h, lft_h, up_h], axis=1)
    return R_t, R_h


def to_reference_frame(joints: np.ndarray, R_ref: np.ndarray) -> np.ndarray:
    """Move positions into the gravity-aligned reference frame.

    The motion file's world axes mean nothing: CMU's BVH is z-up, LAFAN1's
    is y-up. Once the frame is built from the body's own up direction, z in
    THIS frame is vertical and x, y are horizontal -- which is what the
    duck's env measures, and what the height and travel channels need.

    The start of the motion is moved to the origin by ONE offset for the
    whole body, not one per joint. A per-joint offset subtracts the first
    frame's joint-TO-JOINT offsets as well, and those are the skeleton's own
    geometry: the 16 cm ankle-to-toe vector -- which is how the foot's
    heading is read -- would shrink to the difference between two frames of
    it, which is noise, and the foot's yaw channel would spin on it.
    Everything this frame is read for is a DIFFERENCE (a height, a
    displacement, a contact), so one uniform offset leaves those untouched.
    """
    return (joints - joints[0].mean(axis=0)) @ R_ref


def gravity_frame(R_t: np.ndarray) -> np.ndarray:
    """A constant reference frame with z along the body's own up direction.

    The motion file's world axes mean nothing (CMU's BVH is z-up,
    LAFAN1's is y-up), but the BODY's up direction is unambiguous: it is
    the direction the neck is from the pelvis. Averaging it over the motion
    gives the gravity direction, and with it a reference frame in which a
    standing human is at roll = pitch = 0 -- which is what the duck's env
    expects, since it measures the trunk's roll and pitch absolutely.
    """
    up = _norm(R_t[:, :, 2].mean(axis=0))
    fwd = R_t[:, :, 0].mean(axis=0)
    fwd = _norm(fwd - up * float(np.dot(fwd, up)))
    left = _norm(np.cross(up, fwd))        # fwd x left = up
    return np.stack([fwd, left, up], axis=1)


def zyx_euler(R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ZYX (yaw-pitch-roll) decomposition of rotation matrices.

    Matches the env's `_ex_trunk_rpy`: roll about forward, pitch about left,
    yaw about up.
    """
    roll = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    pitch = np.arcsin(np.clip(-R[:, 2, 0], -1.0, 1.0))
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    return roll, pitch, yaw


# ---------------------------------------------------------------- loading

def load_joints(path: Path, fps: float | None = None
                 ) -> tuple[np.ndarray, float, list[str] | None, tuple | None]:
    """Load (N, J, 3) joint positions.

    Returns (positions, fps, names, rotations) where `rotations` is
    (array (N, J, 3, 3), names) when the source carries per-joint
    orientations, else None. The head's twist needs them: a head is one
    rigid body, so without its rotation (or without ear joints) its yaw and
    roll cannot be recovered from positions alone.

    Accepted:
      .npy   -> array (N, J, 3)
      .npz   -> "joints" (plus optional "joint_names", "fps"), or the first
                3-D array with a trailing 3
      .json  -> {"joints": [...], "joint_names": [...], "fps": ...}
      .csv   -> rows of J*3 numbers
    """
    p = Path(path)
    sidecar = p.with_suffix(".joints.json")
    if sidecar.exists():
        d = json.loads(sidecar.read_text(encoding="utf-8"))
        if isinstance(d, list):
            # A bare list of joint names.
            names = [str(x) for x in d]
        else:
            names = [str(x) for x in d["joint_names"]]
        if fps is None:
            fps = float(d.get("fps", 30.0)) if isinstance(d, dict) else 30.0
    if p.suffix == ".npy":
        return np.load(p).astype(np.float64), (fps or 30.0), names, None
    if p.suffix == ".npz":
        z = np.load(p, allow_pickle=True)
        names = [str(x) for x in z["joint_names"]] if "joint_names" in z else None
        if "joints" in z:
            arr = z["joints"]
        else:
            arr = next(z[k] for k in z.files if z[k].ndim == 3 and z[k].shape[-1] == 3)
        if fps is None:
            fps = float(z["fps"]) if "fps" in z else 30.0
        rot = None
        if "rotations" in z:
            # The joint rotations, for the head's twist: a head is one rigid
            # body, so its yaw and roll cannot be recovered from positions.
            rot = np.asarray(z["rotations"], dtype=np.float64)
            rot_names = ([str(x) for x in z["rot_names"]] if "rot_names" in z
                         else names)
        return np.asarray(arr, dtype=np.float64), fps, names, \
            ((rot, rot_names) if rot is not None else None)
    if p.suffix == ".json":
        d = json.loads(p.read_text(encoding="utf-8"))
        if fps is None:
            fps = float(d.get("fps", 30.0))
        return np.asarray(d["joints"], dtype=np.float64), fps, d.get("joint_names"), None
    if p.suffix == ".csv":
        raw = np.loadtxt(p, delimiter=",", comments="#")
        if raw.ndim == 1:
            raw = raw[None, :]
        return raw.reshape(raw.shape[0], -1, 3).astype(np.float64), (fps or 30.0), names, None
    if p.suffix == ".bvh":
        # A BVH stores a skeleton, not positions: this runs the forward
        # kinematics to get the world positions.
        from bvh import load_bvh

        pos, rot, bvh_fps, bvh_names = load_bvh(p)
        return pos, (fps or bvh_fps), bvh_names, (rot, bvh_names)
    raise ValueError(f"unsupported file type: {p.suffix}")


def resolve_joints(names: list[str] | None) -> dict[str, int]:
    """Map our canonical joint names to column indices."""
    if names is None:
        raise ValueError(
            "no joint names: the retargeter needs to know which column is the "
            "pelvis, the shoulders, the ears and the feet. Pass --joint-names "
            f"with a JSON list. Accepted aliases: {JOINT_ALIASES}"
        )
    lower = [str(n).strip().lower() for n in names]
    out: dict[str, int] = {}
    for canon, aliases in JOINT_ALIASES.items():
        for a in aliases:
            if a in lower:
                out[canon] = lower.index(a)
                break
    missing = [c for c in ("pelvis", "l_shoulder", "r_shoulder", "head") if c not in out]
    if missing:
        raise ValueError(f"missing required joints {missing}; got {names}")
    if "l_ear" not in out or "r_ear" not in out:
        out.pop("l_ear", None)
        out.pop("r_ear", None)
    return out


# ---------------------------------------------------------------- resampling

def resample(x: np.ndarray, t_in: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    t_out = np.arange(t_in[0], t_in[-1] + 1e-9, 1.0 / fps)
    out = np.stack([np.interp(t_out, t_in, x[:, c]) for c in range(x.shape[1])], axis=1)
    return t_out, out


def smooth(x: np.ndarray, fps: float, window_s: float = 0.08) -> np.ndarray:
    """Zero-phase moving average: removes mocap jitter, keeps the shape."""
    w = max(1, int(round(window_s * fps)))
    if w <= 1:
        return x
    pad = w // 2
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    ker = np.ones(w) / w
    out = np.empty_like(x)
    for c in range(x.shape[1]):
        out[:, c] = np.convolve(xp[:, c], ker, mode="same")[pad: pad + x.shape[0]]
    return out


def rate_limit(x: np.ndarray, fps: float, max_rate: np.ndarray) -> np.ndarray:
    """Clamp each channel's rate to `max_rate` (one limit per column).

    A causal limiter: the output follows the input but never moves faster
    than the limit, so a spike in the source becomes a ramp. That is what
    makes the reference trackable -- the duck physically cannot spin its
    trunk at 75 rad/s, and a reference that asks for it is worth exactly
    zero tracking reward, every frame.

    The lag it adds is the point: where the source is within the limit the
    limiter is transparent, and where it is not, the reference becomes the
    fastest turn the duck could actually hold.
    """
    lim = np.asarray(max_rate, dtype=float)
    if np.any(lim <= 0):
        raise ValueError("every channel needs a positive rate limit")
    step = lim / float(fps)
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = y[i - 1] + np.clip(x[i] - y[i - 1], -step, step)
    return y


def enforce_single_support(contacts, foot_z):
    """A duck with both feet in the air falls over.

    Where the schedule would leave both feet swinging, keep the LOWER one
    planted. Real gaits have a short flight phase, but the duck has no
    ability to absorb it, and the env's "unscheduled lift" cost punishes a
    foot that leaves the ground when it was told to stay.

    `foot_z` is (N, 2): the height of each foot over time.
    """
    out = [np.array(c, dtype=np.float64) for c in contacts]
    both = (out[0] < 0.5) & (out[1] < 0.5)
    if both.any():
        lower_is_left = foot_z[:, 0] <= foot_z[:, 1]
        for i in np.where(both)[0]:
            out[0 if lower_is_left[i] else 1][i] = 1.0
    return out


def blend_to_zero(x: np.ndarray, tail_frac: float = 0.12,
                 ramp_frac: float = 0.08, hold_frac: float = 0.05) -> np.ndarray:
    """Ease the motion in and out with a raised-cosine window, holding still
    at both ends.

    The env wants every reference channel to read 0 at phi = 0 AND to be
    back at 0 before phi = 1, with the RATE at zero at both ends -- a
    linear fade has a slope discontinuity at its joints, so the motion would
    jerk when the episode starts and when the duck is handed back. A
    raised cosine has zero slope at its endpoints, which is what upstream's
    own envelope (expressive_motions._E) does.

    The `hold_frac` holds matter because the reference's rate is a FINITE
    difference of the stored values: a channel that merely starts at zero
    still has a non-zero first rate. Holding it at zero for a few frames
    makes the rate exactly zero there, the way the shipped motions do.
    """
    n = x.shape[0]
    if n < 8:
        return x
    T = n - 1
    w = np.ones(n)
    hold = int(hold_frac * T)
    up = int(ramp_frac * T)
    if hold > 0:
        w[: hold + 1] = 0.0
    if up > 0:
        i = np.arange(up + 1)
        seg = slice(hold + 1, min(hold + up + 1, n))
        w[seg] = 0.5 - 0.5 * np.cos(np.pi * i[: seg.stop - seg.start] / up)
    dn = int(ramp_frac * T)
    if dn > 0:
        i = np.arange(dn + 1)
        seg = slice(max(0, T - dn - hold), max(0, T - dn - hold) + dn + 1)
        w[seg] = 0.5 + 0.5 * np.cos(np.pi * i[: seg.stop - seg.start] / dn)
    if hold > 0:
        w[max(0, T - hold):] = 0.0
    return x * w[:, None]


# ---------------------------------------------------------------- main

def pick_active_window(joints: np.ndarray, names: list[str] | None, fps: float,
                window_s: float = 10.0) -> tuple[int, int]:
    """The stretch of a mocap clip with the most foot travel.

    Mocap libraries are minutes long and most of it is standing around; a
    fixed offset lands on dead air half the time. This picks the window
    where the feet travel the most -- the most "active" stretch.

    It is a separate function because the showcase has to find the SAME
    window: it plays the human's source clip next to the duck's reference,
    and the reference is that window and not the whole clip.
    """
    idx = resolve_joints(names)
    feet_idx = [idx[k] for k in ("l_foot", "r_foot") if k in idx]
    if not feet_idx:
        return 0, len(joints)
    step = np.linalg.norm(np.diff(joints[:, feet_idx, :2], axis=0), axis=2).sum(axis=1)
    cum = np.concatenate([[0.0], np.cumsum(step)])
    w = int(window_s * fps)
    if not (0 < w < len(cum)):
        return 0, len(joints)
    travel = cum[w:] - cum[:-w]
    i0 = int(np.argmax(travel))
    return i0, i0 + w


def retarget(joints: np.ndarray, names: list[str] | None, fps: float,
             ik: DuckHeadIK,
             height_scale: float = DEFAULT_HEIGHT_SCALE,
             smooth_s: float = 0.08,
             tail_frac: float = 0.12,
             full_body: bool = False,
             length_scale: float | None = None,
             time_scale: float | None = None,
             contact_height: float = DEFAULT_CONTACT_HEIGHT,
             max_clearance: float = DEFAULT_MAX_CLEARANCE,
             start_seconds: float = 0.0,
             max_seconds: float = 0.0,
             auto_window: float = 0.0,
             rotations: np.ndarray | None = None,
             rot_names: list[str] | None = None,
             max_rate: float = DEFAULT_MAX_RATE,
             max_rate_dz: float = DEFAULT_MAX_RATE_DZ):
    """Human joints -> (t, values(8), info, head_joints, steps).

    `head_joints` is the solved (neck_pitch, head_pitch, head_yaw, head_roll)
    at the source rate, for checking the head orientation against the truth.
    `steps` is the 12 step channels (None unless `full_body`).

    `start_seconds` / `max_seconds` cut a window out of the motion. Mocap
    libraries are often minutes long (LAFAN1's clips are 100-240 s); a
    training reference wants one coherent action.
    """
    idx = resolve_joints(names)
    i0, i1 = 0, len(joints)
    if auto_window and not max_seconds:
        # Pick the window with the most foot travel -- the most "active" stretch
        # of the clip. Mocap libraries are minutes long and most of it is
        # standing around; a fixed offset lands on dead air half the time.
        i0, i1 = pick_active_window(joints, names, fps, auto_window)
    if start_seconds or max_seconds:
        i0 = max(0, int(start_seconds * fps))
        i1 = len(joints) if not max_seconds else min(len(joints), i0 + int(max_seconds * fps))
    joints = joints[i0:i1]
    if rotations is not None:
        # The FK rotations are per frame, so the window has to cut them too.
        rotations = rotations[i0:i1]
    n = joints.shape[0]
    t_in = np.arange(n) / float(fps)

    # --- trunk orientation, in a gravity-aligned frame --------------------
    # The file's own world axes are not the duck's (CMU's BVH is z-up,
    # LAFAN1's is y-up), so the attitude is expressed in a frame built from
    # the BODY's up direction. A standing human then reads roll = pitch = 0,
    # which is what the env expects: it measures the trunk's roll and pitch
    # ABSOLUTELY and only takes the yaw relative to the motion's start.
    R_t, R_h = _frames(joints, idx, want_ears=True,
                       rotations=rotations, rot_names=rot_names)
    R_ref = gravity_frame(R_t)
    # Everything positional (height, foot targets, travel) is measured in the
    # gravity-aligned frame, so "up" is up whatever the file's axes are.
    P = to_reference_frame(joints, R_ref)
    roll, pitch, yaw = zyx_euler(np.einsum("ij,njk->nik", R_ref.T, R_t))
    # The trunk's heading is CONTINUOUS even where the per-frame Euler
    # decomposition wraps at +-pi, so unwrap it over time BEFORE taking it
    # relative to the motion's start. Wrapping first (the old way) put a
    # 2*pi jump in the middle of every pirouette, and the smoothing then
    # smeared that jump into a 75 rad/s ramp -- five frames of a trunk spin
    # no duck can track.
    yaw = np.unwrap(yaw)
    yaw0 = float(yaw[0])
    roll = roll + ik.trunk_rpy_home[0]
    pitch = pitch + ik.trunk_rpy_home[1]
    yaw = yaw - yaw0                       # continuous, relative to the start

    # Clamp the trunk to what the duck can actually hold (planted feet).
    excursion = {
        "roll": float(np.abs(roll).max()),
        "pitch": float(np.abs(pitch).max()),
        "yaw": float(np.abs(yaw).max()),
    }
    roll = np.clip(roll, -MAX_TRUNK_ROLL, MAX_TRUNK_ROLL)
    pitch = np.clip(pitch, -MAX_TRUNK_PITCH, MAX_TRUNK_PITCH)
    yaw = np.clip(yaw, -MAX_TRUNK_YAW, MAX_TRUNK_YAW)
    clipped = {k: bool(excursion[k] > lim + 1e-9) for k, lim in (
        ("roll", MAX_TRUNK_ROLL), ("pitch", MAX_TRUNK_PITCH), ("yaw", MAX_TRUNK_YAW))}

    # --- trunk height ------------------------------------------------------
    feet = [idx[k] for k in ("l_foot", "r_foot") if k in idx]
    foot_z = P[:, feet, 2].mean(axis=1) if feet else np.zeros(n)
    dz = (P[:, idx["pelvis"], 2] - foot_z)
    dz = (dz - dz[0]) * height_scale

    # --- head: solve the four joints against the real robot ----------------
    # The human's head motion is measured RELATIVE TO THE HUMAN'S OWN neutral
    # head, and applied ON TOP OF the duck's standing head pose. That way the
    # reference starts at zero (the duck stands) and the human's neutral head
    # maps onto the duck's HOME head.
    R_rel = np.einsum("nji,njk->nik", R_t, R_h)      # trunk^-1 @ head
    R_delta = R_rel @ R_rel[0].T                      # head motion vs the human's neutral
    R_target = ik.R_rel_home[None] @ R_delta          # what the duck's head must be
    q_head, residuals = ik.solve_series(R_target)
    head_offsets = q_head - ik.q_home                 # channel = offset from HOME
    # The IK stops at the joint's hard limit, but a reference that sits ON
    # the limit is one the policy can never quite earn, and the expressive
    # env's own reference test wants a margin inside it. So the head
    # channels stop short of the limit: the offset is bounded by the limit
    # minus the margin, measured from HOME.
    margin = 0.05
    lo_off = ik.lo - ik.q_home + margin
    hi_off = ik.hi - ik.q_home - margin
    head_offsets = np.clip(head_offsets, lo_off[None, :], hi_off[None, :])

    vals = np.concatenate([
        np.stack([roll, pitch, yaw, dz], axis=1),
        head_offsets,
    ], axis=1)

    # --- full body: the 12 step channels, at the source rate ---------------
    steps = None
    step_info = {}
    steps_t = None
    if full_body:
        steps_t, steps, step_info = retarget_full_body(
            P, names, fps, yaw0,
            length_scale=length_scale,
            time_scale=time_scale,
            contact_height=contact_height,
            max_clearance=max_clearance,
        )
        # A single time axis for the whole CSV: the step channels and the
        # trunk channels must share it, so the motion is re-timed (slowed) for
        # both when time_scale > 1. `steps_t` is the step channels' OWN time
        # base (already scaled); the trunk channels use the scaled t_in.
        # The EFFECTIVE time scale is the one the step computation chose --
        # it derives it from the length scale when the caller did not pass one.
        time_scale = step_info["time_scale"]
        if time_scale != 1.0:
            t_in = t_in * time_scale

    # --- resample, smooth, normalise --------------------------------------
    t, vals = resample(vals, t_in, 50.0)
    vals = smooth(vals, 50.0, smooth_s)
    # Rate limit: the last gate before the reference becomes a target. It
    # runs BEFORE the blend, so the blend (which eases the motion in and out
    # and holds it still at both ends) is the last thing to touch the
    # signal -- a causal limiter applied last would lag the tail and the
    # reference would not be back at the stand before the hand-back.
    lim = np.full(len(REF_CHANNELS), float(max_rate))
    lim[REF_CHANNELS.index("dz")] = max_rate_dz
    vals = rate_limit(vals, 50.0, lim)
    # The blend is what puts the reference at exactly zero at phi = 0 and
    # back at zero before the hand-back, with a zero rate at both ends: its
    # window holds the first and last 5 % at zero and eases the rest in and
    # out with a raised cosine (zero slope at the ends).
    vals = blend_to_zero(vals, tail_frac)

    if steps is not None:
        # Resample once, against the step channels' own time base. The contact
        # columns are a hard 0/1, so they take the NEAREST sample --
        # interpolating between "planted" and "swing" would smear the
        # transition and blur the schedule.
        t_out = np.arange(t_in[0], t_in[-1] + 1e-9, 1.0 / 50.0)
        out_steps = np.empty((len(t_out), steps.shape[1]))
        for c in range(steps.shape[1]):
            name = STEP_COLS[c]
            if name in ("l_contact", "r_contact"):
                j = np.clip(np.searchsorted(steps_t, t_out, side="left"), 0, len(steps_t) - 1)
                out_steps[:, c] = steps[j, c]
            else:
                out_steps[:, c] = np.interp(t_out, steps_t, steps[:, c])
        steps = out_steps
        # A planted foot is on the ground, so its target clearance is 0. This
        # has to happen AFTER the resample: the clearance is interpolated while
        # the contact channel is nearest-neighbour, so zeroing before the
        # resample would let the two drift apart at the transitions.
        for clear_c, contact_c in (("lf_z", "l_contact"), ("rf_z", "r_contact")):
            kc = STEP_COLS.index(clear_c)
            kt = STEP_COLS.index(contact_c)
            steps[:, kc] = steps[:, kc] * (1.0 - steps[:, kt])
        # The swing clearance is measured from the foot's start height, so the
        # first frame is 0 by construction; the foot travel likewise.
        for c in ("lf_x", "lf_y", "rf_x", "rf_y", "root_x", "root_y"):
            k = STEP_COLS.index(c)
            steps[:, k] -= steps[0, k]
        step_info["resampled_frames"] = int(len(t))

    info = {
        "frames_in": n,
        "fps_in": fps,
        "frames_out": int(len(t)),
        "duration_s": round(float(t[-1] - t[0]), 3),
        "height_scale": height_scale,
        "resolved_joints": idx,
        "used_ears": "l_ear" in idx,
        "head_ik_residual_deg": {
            "mean": round(float(np.degrees(residuals.mean())), 3),
            "max": round(float(np.degrees(residuals.max())), 2),
            "frames_over_5deg": int((np.degrees(residuals) > 5.0).sum()),
        },
        "peak": {c: round(float(np.abs(vals[:, i]).max()), 4)
                 for i, c in enumerate(REF_CHANNELS)},
        "max_rate": {c: round(float(np.abs(np.gradient(vals[:, i], t[1] - t[0])).max()), 3)
                     for i, c in enumerate(REF_CHANNELS)},
        "trunk_excursion_rad": {k: round(v, 4) for k, v in excursion.items()},
        "trunk_clipped": clipped,
        "yaw0": round(float(yaw0), 5),
    }
    if step_info:
        info["steps"] = step_info
    return t, vals, info, q_head, steps


def _moving_median(x: np.ndarray, window: int) -> np.ndarray:
    """The local level of a path, as a moving median.

    A moving average lags behind a corner; a moving median sits on it. The
    subject's root path turns and stops -- a person who stops walking and
    starts again -- and what the reference wants is the path's local LEVEL,
    not a smoothed version that trails behind the turn.
    """
    window = max(1, int(window))
    if window <= 1:
        return x.copy()
    pad = window // 2
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = np.median(xp[i:i + window], axis=0)
    return out


def retarget_full_body(joints: np.ndarray, names: list[str] | None, fps: float,
                       yaw0: float,
                       length_scale: float | None = None,
                       time_scale: float | None = None,
                       contact_height: float = DEFAULT_CONTACT_HEIGHT,
                       max_clearance: float = DEFAULT_MAX_CLEARANCE,
                       drift_seconds: float = 1.0):
    """Human motion -> the 12 step channels (STEP_COLS order).

    `joints` must already be in the gravity-aligned reference frame (see
    `to_reference_frame`), so z is vertical and x, y horizontal.

    The channels are, per foot: the horizontal DISPLACEMENT of the foot from
    where it began, in the start heading frame; the swing clearance above the
    start height; and the contact schedule (1 = loaded/planted). Plus the
    root's horizontal displacement.

    The displacements are measured IN PLACE -- relative to the body's own
    frame, not to the lab's. A mocap clip travels: the subject walks metres
    away from where they started, and a raw displacement from that start
    would ask the duck to cross the room once scaled down. The duck's
    stepping task is in place (its foot targets live in a ~45 mm window
    around where its feet began), so the reference has to be too: the feet
    step around the body, and the body stays put, keeping its sway.

    Length and time scaling
    -----------------------
    A human's leg is ~85 cm, the duck's ~12 cm, so the duck's stride is about
    an eighth of the human's -- but a stride that short at the human's tempo
    would be a shuffle. Biped robots are dynamically similar at different
    sizes when time scales with the SQUARE ROOT of length (Froude), so:

        length_scale = duck_leg / human_leg      (k)
        time_scale   = 1 / sqrt(k)

    A 60 cm human step becomes a ~8 cm duck step taken ~2.9x longer. The
    length scale is additionally capped so the foot travel stays inside the
    workspace the stepping env's rewards were tuned against
    (REFERENCE_FOOT_TRAVEL), because a reference the policy cannot reach
    teaches it nothing.

    Pass `length_scale` / `time_scale` explicitly to override.
    """
    idx = resolve_joints(names)
    for need in ("l_foot", "r_foot"):
        if need not in idx:
            raise ValueError(
                f"full-body retargeting needs the {need} joint; add it to the "
                "joint names (see JOINT_ALIASES)"
            )
    n = joints.shape[0]
    t_in = np.arange(n) / float(fps)

    lf = joints[:, idx["l_foot"]]
    rf = joints[:, idx["r_foot"]]
    pelvis = joints[:, idx["pelvis"]]

    # --- contact schedule ---------------------------------------------------
    # The ground is the foot's own low percentile (robust to a noisy clip).
    # The threshold is RELATIVE to the foot's own height range: a fixed 3 cm
    # would swallow the start and end of every swing (a 12 cm swing is a third
    # of it), which blurs the schedule the env rewards against.
    # The ground has to be tracked LOCALLY. One global floor does not work:
    # the person walks UP a ramp (their whole body rises metres, so the
    # "ground" is metres below where they actually are) and also squats
    # (their pelvis drops while the feet stay put). A ROLLING MINIMUM over a
    # fraction of a second finds the floor the foot is standing on right now,
    # whatever the terrain is doing.
    def local_ground(z: np.ndarray) -> np.ndarray:
        w = max(1, int(0.4 * fps))
        out = np.empty_like(z)
        for i in range(len(z)):
            out[i] = z[max(0, i - w + 1): i + 1].min()
        return out

    def contact_of(foot):
        z = foot[:, 2]
        ground = local_ground(z)
        rng = float((z - ground).max())
        thr = min(max(0.05 * rng, 0.005), contact_height)
        state = np.zeros(len(z))
        planted = 0
        for i in range(len(z)):
            if planted:
                # Release late: a foot that is lifting off stays loaded a
                # little longer than one that is landing.
                if z[i] > ground[i] + 1.15 * thr:
                    planted = 0
            else:
                if z[i] < ground[i] + thr:
                    planted = 1
            state[i] = planted
        return state, local_ground

    l_contact, l_ground = contact_of(lf)
    r_contact, _ = contact_of(rf)
    # A duck cannot fly: never leave both feet off the ground.
    l_contact, r_contact = enforce_single_support(
        [l_contact, r_contact], np.stack([lf[:, 2], rf[:, 2]], axis=1))

    # --- horizontal displacements in the start heading frame -----------------
    c, s = math.cos(-yaw0), math.sin(-yaw0)

    def to_start(xy):
        return np.stack((c * xy[:, 0] + s * xy[:, 1],
                         -s * xy[:, 0] + c * xy[:, 1]), axis=1)

    # The reference is measured IN PLACE -- in the body's own frame, not in
    # the lab's. A mocap clip travels: the subject walks metres away from
    # where they started, so the raw displacement from that start grows to
    # metres (half a metre once scaled to the duck). The duck's stepping task
    # is in place -- its foot targets live in a ~45 mm window around where its
    # feet began -- so a reference carrying the lab's travel asks the duck to
    # cross the room. That target is unreachable, and it is past the step
    # reward's error clamp, so the stepping term hands back no gradient at
    # all: the policy learns to stand still instead.
    #
    # So the feet are measured RELATIVE TO THE BODY (they step around it) and
    # the body is measured RELATIVE TO ITS OWN SMOOTH PATH (it stays where it
    # is, with the sway and the pace bob left in).
    lf_rel = lf[:, :2] - pelvis[:, :2]
    rf_rel = rf[:, :2] - pelvis[:, :2]
    drift = _moving_median(pelvis[:, :2], max(1, int(round(drift_seconds * fps))))
    root_rel = pelvis[:, :2] - drift
    root_disp = to_start(root_rel - root_rel[0])
    # The foot's absolute displacement is the body's plus the foot's own
    # motion relative to the body -- the same identity the duck lives by, so
    # the two channels stay mutually reachable.
    lf_disp = root_disp + to_start(lf_rel - lf_rel[0])
    rf_disp = root_disp + to_start(rf_rel - rf_rel[0])
    max_travel = max(float(np.abs(lf_disp).max()), float(np.abs(rf_disp).max()), 1e-6)

    # --- length scale -------------------------------------------------------
    # The characteristic scale of the reference is the distance a foot travels
    # RELATIVE TO THE BODY during one stance -- the body walks on over a
    # planted foot. That is what the upstream reference encodes (its foot
    # moves ~45 mm back while the root moves ~40 mm forward). It is NOT the
    # total distance the foot covers over the motion, which for a walk grows
    # without bound.
    leg_k = DUCK_LEG_LENGTH / HUMAN_LEG_LENGTH

    def stance_travel(foot_xy, contact):
        """Median per-stance travel of the foot relative to the body (m)."""
        rel = foot_xy - pelvis[:, :2]
        travels = []
        i = 0
        n = len(contact)
        while i < n:
            if contact[i] < 0.5:
                i += 1
                continue
            j = i
            while j < n and contact[j] >= 0.5:
                j += 1
            seg = rel[i:j]
            if len(seg) >= 3:
                travels.append(float(np.linalg.norm(seg[-1] - seg[0])))
            i = j
        return float(np.median(travels)) if travels else 0.0

    l_stance = stance_travel(lf[:, :2], l_contact)
    r_stance = stance_travel(rf[:, :2], r_contact)
    stance = float(np.median([v for v in (l_stance, r_stance) if v > 0])) if max(l_stance, r_stance) > 0 else 0.0
    if stance <= 1e-6:
        # No walking in this motion (feet planted): fall back to the total
        # travel, which is then just the small in-place movement.
        stance = max_travel

    if length_scale is None:
        # Cap so the reference's travel lands inside the workspace the stepping
        # env's rewards were tuned against. The cap has to cover the travel
        # the reference actually carries -- the foot's motion in place -- not
        # just one stance of it, or the cap binds on the wrong quantity.
        length_scale = min(leg_k, REFERENCE_FOOT_TRAVEL / max(stance, max_travel, 1e-6))
    if time_scale is None:
        time_scale = 1.0 / math.sqrt(length_scale)

    # --- foot yaw (stored by the env but not read by any reward) ------------
    # NOT clamped, unlike the trunk's yaw. The trunk's yaw is a reward
    # TARGET, so a reference past the duck's hip envelope is a target the
    # policy can never earn and the reward hands back no gradient; the
    # clipping there is reported for that reason. The foot's heading is not
    # a target -- no reward reads it, and the env gives it to the CRITIC as
    # a feature, not to the actor. Clamping it would misdescribe the human
    # (the foot really did turn that far) and hide the fact, so the
    # excursion is REPORTED instead: `duck_max_foot_yaw_deg` in the step
    # info, against the same hip envelope as the trunk's yaw.
    def foot_yaw(foot):
        if "l_toe" in idx and "r_toe" in idx:
            toe = joints[:, idx["l_toe" if foot is lf else "r_toe"]]
            fwd = toe[:, :2] - foot[:, :2]
        else:
            # No toe marker: use the foot's own velocity direction.
            vel = np.gradient(foot[:, :2], 1.0 / fps, axis=0)
            fwd = vel
        ang = np.arctan2(fwd[:, 1], fwd[:, 0])
        return np.mod(ang - ang[0] + math.pi, 2 * math.pi) - math.pi

    lf_yaw = foot_yaw(lf)
    rf_yaw = foot_yaw(rf)

    # --- clearance ----------------------------------------------------------
    # A PLANTED foot is on the ground: its target clearance is 0, not the few
    # millimetres it happens to float at. Only the swing has a clearance to
    # track, and that is the swing height above the ground.
    def clearance(foot, contact):
        z = foot[:, 2]
        ground = local_ground(z)
        c = (z - ground) * length_scale
        c = c - c[0]                       # the env measures from the start height
        c = np.maximum(c, 0.0)
        # A human's swing can be a metre up (a kick, a jump). Scaled down
        # that is still far past what the duck can do: its own recorded
        # motions lift a foot 16-18 mm, and the stepping reward taxes a
        # lift beyond 50 mm. Past the cap the reference asks for something
        # unreachable, so the reward can never be earned.
        if max_clearance is not None:
            c = np.minimum(c, max_clearance)
        c[contact >= 0.5] = 0.0             # planted -> on the ground
        return c

    lf_clear = clearance(lf, l_contact)
    rf_clear = clearance(rf, r_contact)

    steps = np.concatenate([
        lf_disp * length_scale, lf_yaw[:, None], lf_clear[:, None],
        rf_disp * length_scale, rf_yaw[:, None], rf_clear[:, None],
        l_contact[:, None], r_contact[:, None],
        root_disp * length_scale,
    ], axis=1)

    info = {
        "length_scale": round(length_scale, 5),
        "time_scale": round(time_scale, 4),
        "contact_height_m": contact_height,
        "human_stance_travel_m": round(stance, 4),
        "human_total_foot_travel_m": round(max_travel, 4),
        "duck_total_foot_travel_m": round(max_travel * length_scale, 4),
        "duck_max_clearance_mm": round(float(max(lf_clear.max(), rf_clear.max()) * 1000), 2),
        "duck_root_travel_mm": round(float(np.abs(root_disp * length_scale).max() * 1000), 1),
        # How far the foot's heading turned, against the duck's hip envelope
        # (the same MAX_TRUNK_YAW the trunk's yaw is clipped to). Nothing
        # reads this channel, so it is reported rather than clipped -- but a
        # value past the envelope is a heading the duck could not hold, and
        # it would matter if the channel were ever wired to a reward.
        "duck_max_foot_yaw_deg": round(float(np.degrees(
            max(np.abs(lf_yaw).max(), np.abs(rf_yaw).max()))), 1),
        "duck_hip_yaw_envelope_deg": round(float(np.degrees(MAX_TRUNK_YAW)), 1),
        # How far the subject travelled through the lab -- the travel the
        # reference deliberately does NOT carry. Kept for the record: it is
        # what used to make these references unreachable.
        "human_lab_travel_m": round(float(
            np.linalg.norm(pelvis[:, :2] - pelvis[0, :2], axis=1).max()), 3),
        "left_planted_frac": round(float(l_contact.mean()), 3),
        "right_planted_frac": round(float(r_contact.mean()), 3),
        "left_contact_switches": int(np.sum(np.abs(np.diff(l_contact)) > 0.5)),
        "right_contact_switches": int(np.sum(np.abs(np.diff(r_contact)) > 0.5)),
    }
    if info["duck_total_foot_travel_m"] > REFERENCE_FOOT_TRAVEL:
        info["warning"] = (
            "even measured in place, the foot travels more than the duck's "
            "step reach -- the stepping reward cannot be earned on this clip."
        )
    return t_in * time_scale, steps, info


def check_limits(vals: np.ndarray, ik: DuckHeadIK) -> list[str]:
    """Report channels that leave what the duck can do."""
    problems = []
    for i, c in enumerate(REF_CHANNELS):
        if c not in ik.lo_names:
            continue
        k = ik.lo_names.index(c)
        lo, hi = ik.lo[k], ik.hi[k]
        # The channel is an OFFSET from the standing pose, so the joint
        # angle it asks for is HOME + offset -- comparing the offset with
        # the joint's limit would flag everything.
        joint = ik.q_home[k] + vals[:, i]
        if joint.max() > hi or joint.min() < lo:
            problems.append(
                f"{c}: joint angle [{joint.min():.3f}, {joint.max():.3f}] "
                f"(HOME {ik.q_home[k]:.3f} + offset) leaves the joint "
                f"limit [{lo:.3f}, {hi:.3f}]"
            )
    return problems


def write_csv(path: Path, t: np.ndarray, vals: np.ndarray, name: str, info: dict,
              steps: np.ndarray | None = None) -> None:
    """Write the CSV the expressive env reads: t, 8 values, 8 derivatives.

    With `steps`, also the 12 step channels (foot targets, contact schedule,
    root displacement), in the order the env's STEP_COLS expects.
    """
    dt = float(t[1] - t[0])
    der = np.gradient(vals, dt, axis=0)
    out = np.concatenate([t[:, None], vals, der], axis=1)
    header = (
        f"# {name}, retargeted from human joint positions "
        f"(height_scale={info['height_scale']}, {info['fps_in']:g} Hz -> 50 Hz). "
        "columns: t, " + ", ".join(REF_CHANNELS) + ", d_" + ", d_".join(REF_CHANNELS)
    )
    if steps is not None:
        out = np.concatenate([out, steps], axis=1)
        header += ", " + ", ".join(STEP_COLS)
        s = info.get("steps", {})
        header += (
            f"  [length_scale={s.get('length_scale')}, time_scale={s.get('time_scale')}, "
            f"l_planted={s.get('left_planted_frac')}, r_planted={s.get('right_planted_frac')}]"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, out, delimiter=",", fmt="%.6f")
    body = path.read_text(encoding="utf-8")
    path.write_text(header + "\n" + body, encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joints", required=True, type=Path,
                    help=".npy/.npz/.json/.csv of 3D joint positions (N, J, 3)")
    ap.add_argument("--joint-names", type=Path, default=None,
                    help="JSON file with a list of joint names, in column order")
    ap.add_argument("--fps", type=float, default=None, help="source frame rate")
    ap.add_argument("--out", required=True, type=Path, help="output CSV")
    ap.add_argument("--name", default="Retargeted", help="motion name for the header")
    ap.add_argument("--xml", default=DEFAULT_XML, help="the duck's MJCF (for the head IK)")
    ap.add_argument("--height-scale", type=float, default=DEFAULT_HEIGHT_SCALE)
    ap.add_argument("--smooth-s", type=float, default=0.08)
    ap.add_argument("--tail-frac", type=float, default=0.12)
    ap.add_argument("--full-body", action="store_true",
                    help="also produce the 12 step channels (foot targets, contact "
                         "schedule, root displacement)")
    ap.add_argument("--length-scale", type=float, default=None,
                    help="foot travel scale (default: the duck/human leg ratio, "
                         "capped to the workspace the stepping env expects)")
    ap.add_argument("--time-scale", type=float, default=None,
                    help="time scale (default: Froude, 1/sqrt(length_scale))")
    ap.add_argument("--contact-height", type=float, default=DEFAULT_CONTACT_HEIGHT,
                    help="a human foot within this of the ground counts as planted (m)")
    ap.add_argument("--max-clearance", type=float, default=DEFAULT_MAX_CLEARANCE,
                    help="cap on the swing clearance (m): the duck's own motions "
                         "lift a foot 16-18 mm, so anything higher is unreachable")
    ap.add_argument("--start-seconds", type=float, default=0.0,
                    help="skip this much of the motion before retargeting")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="keep only this much of the motion (0 = the whole thing)")
    ap.add_argument("--auto-window", type=float, default=0.0,
                    help="take this many seconds from the most active stretch "
                         "of the motion (most foot travel)")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args(argv)

    joints, fps, names, rot = load_joints(args.joints, args.fps)
    if args.joint_names is not None:
        names = json.loads(args.joint_names.read_text(encoding="utf-8"))
    elif names is None:
        jn = args.joints.with_suffix(".joints.json")
        if jn.exists():
            names = json.loads(jn.read_text(encoding="utf-8"))

    ik = DuckHeadIK(args.xml)
    t, vals, info, _q_head, steps = retarget(
        joints, names, fps, ik,
        height_scale=args.height_scale,
        smooth_s=args.smooth_s,
        tail_frac=args.tail_frac,
        full_body=args.full_body,
        length_scale=args.length_scale,
        time_scale=args.time_scale,
        contact_height=args.contact_height,
        max_clearance=args.max_clearance,
        start_seconds=args.start_seconds,
        max_seconds=args.max_seconds,
        auto_window=args.auto_window,
        rotations=rot[0] if rot else None,
        rot_names=rot[1] if rot else None,
    )

    print(json.dumps(info, indent=2, ensure_ascii=False))
    problems = check_limits(vals, ik)
    if problems:
        print("\nOUT OF RANGE (the env clamps and taxes these):", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
    else:
        print("\nall channels inside the duck's joint limits")

    if not args.dry_run:
        write_csv(args.out, t, vals, args.name, info, steps)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
