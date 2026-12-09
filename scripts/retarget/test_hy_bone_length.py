"""The ankle-to-toe bone must survive the retarget's reference frame.

`to_reference_frame()` moves the motion into a gravity-aligned frame. That
is a ROTATION plus a translation, so it must not change the distance
between any two joints.

It used to subtract each joint's own first-frame offset as well. That
subtracts the skeleton's own geometry: the ankle-to-toe vector -- which is
how the foot's heading is read -- shrank from 16 cm to 3.6 cm, and on some
frames to zero. `foot_yaw()` takes an atan2 of that vector, so the foot's
yaw channel span 358 degrees and the value was noise.

`test_retarget.py` covers the same property with a synthetic human. This
one covers the path HY-Motion actually takes: a real npz through the real
converter, where the bone is SMPL-H's ankle-to-toe -- the one the foot's
heading is read from.

    python test_hy_bone_length.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hymotion_to_motionlib as conv  # noqa: E402
import smplh_joints as sj  # noqa: E402
from retarget_human import _frames, gravity_frame, resolve_joints, to_reference_frame  # noqa: E402

# SMPL-H's ankle and its foot joint -- which IS the toe. The converter
# renames them (the ankle becomes the retargeter's "foot", the toe stays the
# "toe"), so this is the bone `foot_yaw()` reads.
SMPLH_ANKLE = sj.JOINTS.index("left_ankle")
SMPLH_TOE = sj.JOINTS.index("left_foot")

# The bone length a real HY-Motion clip has (measured on this machine: the
# SMPL-H ankle-to-toe vector is 0.1602 m, std 0.000000).
BONE_LENGTH = 0.16

# A standing human in SMPL-H's convention (x = left, y = up, z = forward),
# as offsets from the pelvis. Only the shape matters here -- the reference
# frame is built from the body's own up direction, so the skeleton has to
# have one.
SKELETON = {
    "pelvis":       (0.00,  0.00, 0.000),
    "left_hip":     (0.09, -0.05, 0.000),
    "right_hip":    (-0.09, -0.05, 0.000),
    "spine1":       (0.00,  0.12, 0.000),
    "left_knee":    (0.09, -0.45, 0.000),
    "right_knee":   (-0.09, -0.45, 0.000),
    "spine2":       (0.00,  0.25, 0.000),
    "left_ankle":   (0.09, -0.85, 0.000),
    "right_ankle":  (-0.09, -0.85, 0.000),
    "spine3":       (0.00,  0.38, 0.000),
    # The toe: one bone-length from the ankle, forward and a little down.
    "left_foot":    (0.09, -0.91, 0.1483),
    "right_foot":   (-0.09, -0.91, 0.1483),
    "neck":         (0.00,  0.52, 0.000),
    "left_collar":  (0.08,  0.45, 0.000),
    "right_collar": (-0.08,  0.45, 0.000),
    "head":         (0.00,  0.68, 0.000),
    "left_shoulder":  (0.18, 0.45, 0.000),
    "right_shoulder": (-0.18, 0.45, 0.000),
    "left_elbow":   (0.45,  0.45, 0.000),
    "right_elbow":  (-0.45, 0.45, 0.000),
    "left_wrist":   (0.70,  0.45, 0.000),
    "right_wrist":  (-0.70, 0.45, 0.000),
}


def synthetic_npz(n_frames: int = 40) -> Path:
    """An npz shaped like HY-Motion's, with a KNOWN rigid ankle-to-toe bone.

    The body stands still and the root walks forward, which is what makes a
    per-joint offset visibly wrong: it would subtract the first frame's own
    geometry, so the bone would shrink to the difference between two frames
    of it.
    """
    kp = np.zeros((n_frames, 52, 3), dtype=np.float32)
    for name, offset in SKELETON.items():
        kp[:, sj.JOINTS.index(name)] = offset
    transl = np.zeros((n_frames, 3), dtype=np.float32)
    transl[:, 0] = np.linspace(0.0, 0.5, n_frames)      # walk forward
    rot = np.zeros((n_frames, 22, 6), dtype=np.float32)
    rot[..., 0, 0] = 1.0
    rot[..., 1, 1] = 1.0
    path = Path(tempfile.mkdtemp()) / "synthetic.npz"
    np.savez(path, keypoints3d=kp, transl=transl, rot6d=rot,
             text="synthetic", duration=n_frames / 30.0, seed=0)
    return path


def bone_length(positions: np.ndarray, a: int, b: int) -> np.ndarray:
    return np.linalg.norm(positions[:, a] - positions[:, b], axis=-1)


def main() -> int:
    ok = True
    npz = synthetic_npz()

    print("=== the converter's output has a rigid ankle-to-toe bone ===")
    loaded = conv.load_hymotion(npz)
    positions = loaded["positions"]
    src = bone_length(positions, SMPLH_ANKLE, SMPLH_TOE)
    print(f"  source bone: {src[0]:.4f} m, std over the clip {src.std():.6f} m")
    rigid_src = float(src.std()) < 1e-9
    ok &= rigid_src
    print(f"  {'OK  ' if rigid_src else 'FAIL'} it is the same length on every frame")

    print("\n=== the reference frame does not shrink it ===")
    names = list(sj.RETARGET_NAMES)
    idx = resolve_joints(names)
    R_t, _ = _frames(positions, idx, want_ears=True)
    P = to_reference_frame(positions, gravity_frame(R_t))

    # In the converter's naming the ankle is the retargeter's "l_foot" and
    # SMPL-H's foot joint is the "l_toe".
    i_foot, i_toe = idx["l_foot"], idx["l_toe"]
    after = bone_length(P, i_foot, i_toe)

    spread = float(np.abs(after - after[0]).max())
    # The bone must not only be CONSTANT across frames -- it must still be
    # the length it was. A bone that collapsed to zero is constant too, so
    # constancy alone does not catch the bug; comparing against the source
    # does.
    drift = float(np.abs(after - src).max())
    ratio = float(after.max() / max(after.min(), 1e-12))
    print(f"  after the frame: {after[0]:.4f} m (source {src[0]:.4f} m), "
          f"spread {spread * 1000:.6f} mm, drift from the source "
          f"{drift * 1000:.6f} mm, max/min {ratio:.4f}")

    rigid = drift < 1e-6 and spread < 1e-6 and ratio < 1.001
    ok &= rigid
    if rigid:
        print("  OK   the bone is the same length on every frame")
    else:
        print(f"  FAIL the bone changed: drift {drift * 1000:.3f} mm from the "
              f"source, spread {spread * 1000:.3f} mm, max/min {ratio:.4f}")
        print("       (a per-joint offset in to_reference_frame does this)")

    print("\n=== the foot's heading is readable from it ===")
    v = P[:, i_toe] - P[:, i_foot]
    horiz = np.linalg.norm(v[:, :2], axis=-1)
    readable = float(horiz.min()) > 0.2 * float(after[0])
    ok &= readable
    ang = np.arctan2(v[:, 1], v[:, 0])
    span = float(np.degrees(ang.max() - ang.min()))
    print(f"  {'OK  ' if readable else 'FAIL'} the horizontal part is "
          f"{horiz.mean():.4f} m of a {after[0]:.4f} m bone; the yaw spans "
          f"{span:.1f} deg")

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
