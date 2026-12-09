"""Ground-truth test for the HY-Motion converter.

Builds a synthetic HY-Motion npz -- SMPL-H's 22 joints in SMPL-H's world
frame, with a head that turns -- runs it through
`hymotion_to_motionlib.py`, and checks what comes out the other side: the
joint positions and their names, the scale, the CSV's shape, and above all
that the head's TWIST survives the trip. SMPL-H has no ears, so without the
rotations the head's yaw is unrecoverable and the whole point of the
converter is lost.

    python test_hymotion_convert.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hymotion_to_motionlib import (  # noqa: E402
    RETARGET_JOINT_NAMES, SMPLH_JOINTS, forward_kinematics, human_scale,
    rot6d_to_matrix,
)

XML = None
for _base in (HERE.parent.parent, Path.cwd(), HERE.parent,
              HERE.parent.parent.parent):
    if not _base:
        continue
    _cand = _base / "src/mjlab_microduck/robot/microduck/robot_groundcontact.xml"
    if _cand.exists():
        XML = str(_cand)
        break
if XML is None:
    raise SystemExit("cannot find the duck's MJCF; run from the repo root")

# A standing human in SMPL-H's world frame: x = the character's left,
# y = up, z = forward. The distances are SMPL-H's own (the model's template
# has a 0.87 m pelvis-to-ankle leg), so the converter takes them as metres.
REST = {
    "pelvis":       (0.00,  0.00, 0.00),
    "left_hip":     (0.09, -0.05, 0.00),
    "right_hip":    (-0.09, -0.05, 0.00),
    "spine1":       (0.00,  0.10, 0.00),
    "left_knee":    (0.09, -0.45, 0.00),
    "right_knee":   (-0.09, -0.45, 0.00),
    "spine2":       (0.00,  0.20, 0.00),
    "left_ankle":   (0.09, -0.87, 0.00),
    "right_ankle":  (-0.09, -0.87, 0.00),
    "spine3":       (0.00,  0.30, 0.00),
    "left_foot":    (0.09, -0.90, 0.12),
    "right_foot":   (-0.09, -0.90, 0.12),
    "neck":         (0.00,  0.52, 0.00),
    "left_collar":  (0.08,  0.44, 0.00),
    "right_collar": (-0.08, 0.44, 0.00),
    "head":         (0.00,  0.60, 0.00),
    "left_shoulder":  (0.17, 0.44, 0.00),
    "right_shoulder": (-0.17, 0.44, 0.00),
    "left_elbow":   (0.42,  0.44, 0.00),
    "right_elbow":  (-0.42, 0.44, 0.00),
    "left_wrist":   (0.66,  0.44, 0.00),
    "right_wrist":  (-0.66, 0.44, 0.00),
}

HEAD = SMPLH_JOINTS.index("head")
PELVIS = SMPLH_JOINTS.index("pelvis")


def rot_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def make_npz(path: Path, frames: int = 40, head_turn_deg: float = 90.0,
             squat: bool = True, with_rotations: bool = True,
             scale: float = 1.0) -> Path:
    """Write a synthetic HY-Motion npz.

    The head turns about the vertical over the clip; the body also squats,
    so the height channel has something to report.
    """
    base = np.array([REST[n] for n in SMPLH_JOINTS], dtype=np.float64)
    pos = np.tile(base, (frames, 1, 1))
    if squat:
        # The pelvis drops 25 cm in the middle of the clip; the feet stay.
        drop = 0.25 * np.sin(np.linspace(0.0, np.pi, frames)) ** 2
        pos[:, PELVIS, 1] -= drop
        pos[:, SMPLH_JOINTS.index("spine1"), 1] -= drop
        pos[:, SMPLH_JOINTS.index("spine2"), 1] -= drop
        pos[:, SMPLH_JOINTS.index("spine3"), 1] -= drop
        pos[:, SMPLH_JOINTS.index("neck"), 1] -= drop
        pos[:, SMPLH_JOINTS.index("head"), 1] -= drop
        pos[:, SMPLH_JOINTS.index("left_collar"), 1] -= drop
        pos[:, SMPLH_JOINTS.index("right_collar"), 1] -= drop
        pos[:, SMPLH_JOINTS.index("left_shoulder"), 1] -= drop
        pos[:, SMPLH_JOINTS.index("right_shoulder"), 1] -= drop
    pos *= scale

    # The body model hands out 52 joints: the 22 body joints and 30 more for
    # the fingers and the face, which it pads with identity rotations.
    full = np.zeros((frames, 52, 3))
    full[:, :len(SMPLH_JOINTS)] = pos
    full[:, len(SMPLH_JOINTS):] = pos[:, SMPLH_JOINTS.index("left_wrist")][:, None, :]

    # The root's world translation: the height that puts the feet on the
    # ground, plus a slow drift forward.
    transl = np.zeros((frames, 3))
    transl[:, 1] = 0.90
    transl[:, 2] = 0.01 * np.arange(frames)

    data = {"keypoints3d": full,
            "transl": transl,
            "text": "a person turns their head to the left",
            "duration": frames / 30.0,
            "seed": 0}
    if with_rotations:
        # Every joint's local rotation is the identity except the head's,
        # which turns about the vertical. The head's own position does not
        # move -- it turns about its own centre.
        local = np.tile(np.eye(3), (frames, len(SMPLH_JOINTS), 1, 1))
        for i, t in enumerate(np.linspace(0.0, np.deg2rad(head_turn_deg), frames)):
            local[i, HEAD] = rot_y(t)
        data["rot6d"] = local[:, :, :, :2].reshape(frames, len(SMPLH_JOINTS), 6)
        data["root_rotations_mat"] = np.tile(np.eye(3), (frames, 1, 1))
    np.savez(path, **data)
    return path


def read_csv(path: Path) -> np.ndarray:
    return np.loadtxt(path, delimiter=",", comments="#")


def main() -> int:
    from hymotion_to_motionlib import main as convert

    ok = True
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        npz = make_npz(td / "headturn.npz")
        out_dir = td / "motions"
        csv_path = td / "headturn.csv"

        print("=== the converter ===")
        rc = convert(["--input", str(npz), "--out-dir", str(out_dir),
                      "--name", "HeadTurn", "--fps", "30",
                      "--csv-out", str(csv_path), "--xml", XML])
        print(f"  exit code {rc}")
        ok &= (rc == 0)

        print("\n=== the .npy and .joints.json ===")
        npy = out_dir / "HeadTurn.npy"
        js = out_dir / "HeadTurn.joints.json"
        print(f"  {npy.exists()} {npy}")
        print(f"  {js.exists()} {js}")
        ok &= npy.exists() and js.exists()
        joints = np.load(npy)
        print(f"  joints {joints.shape} (frames, joints, 3)")
        ok &= joints.shape == (40, 22, 3)
        import json
        meta = json.loads(js.read_text())
        print(f"  joint_names {len(meta['joint_names'])}: {meta['joint_names'][:4]} ...")
        print(f"  fps {meta['fps']}")
        ok &= len(meta["joint_names"]) == 22
        ok &= abs(float(meta["fps"]) - 30.0) < 1e-9
        ok &= meta["joint_names"] == list(RETARGET_JOINT_NAMES)

        print("\n=== the world position ===")
        # The file's keypoints3d is the POSE: the root's translation lives in
        # 'transl' and has to be added, or the body ends up below its feet.
        pelvis_y = joints[:, PELVIS, 1]
        ankle_y = joints[:, SMPLH_JOINTS.index("left_ankle"), 1]
        toe_y = joints[:, SMPLH_JOINTS.index("left_foot"), 1]
        print(f"  the pelvis is at y {pelvis_y[0]:.3f} m, the ankle at "
              f"{ankle_y[0]:.3f} m, the toe at {toe_y[0]:.3f} m "
              f"(the file's translation is 0.90 m up)")
        print(f"  the leg is {pelvis_y[0] - ankle_y[0]:.3f} m tall")
        ok &= abs(pelvis_y[0] - 0.90) < 1e-6
        ok &= abs(toe_y[0]) < 1e-6
        # Without the translation the same file reads as a body sunk 90 cm
        # under its own feet.
        sunk_dir = td / "sunk"
        convert(["--input", str(npz), "--out-dir", str(sunk_dir),
                 "--name", "Sunk", "--fps", "30", "--no-transl", "--xml", XML])
        sunk = np.load(sunk_dir / "Sunk.npy")
        print(f"  with --no-transl the pelvis is at y {sunk[0, PELVIS, 1]:.3f} m")
        ok &= abs(sunk[0, PELVIS, 1]) < 1e-6

        print("\n=== the CSV ===")
        csv = read_csv(csv_path)
        print(f"  {csv.shape[0]} frames, {csv.shape[1]} columns "
              f"(t + 8 values + 8 derivatives = 17)")
        ok &= csv.shape[1] == 17
        ok &= csv.shape[0] > 10
        # The head channels are columns 5..8 (roll, pitch, yaw, dz, then the
        # four head joints); head_yaw is the seventh value, i.e. column 7.
        head_yaw = csv[:, 7]
        mid = head_yaw[len(head_yaw) // 2]
        print(f"  head_yaw at the middle: {mid:+.3f} rad "
              f"({np.degrees(mid):+.1f} deg)")
        print(f"  head_yaw range: {head_yaw.min():+.3f} .. {head_yaw.max():+.3f} rad")
        # The synthetic head turns 90 deg over the clip, so half-way through
        # it has turned 45 deg = 0.785 rad. The duck's head_yaw joint is
        # +-2.967 rad, so it can follow all of it.
        turned = abs(mid - 0.785) < 0.25 and head_yaw.max() > 1.0
        print(f"  {'OK  ' if turned else 'FAIL'} the head's twist survived "
              f"(45 deg expected at the middle, "
              f"{np.degrees(0.785):.0f} deg)")
        ok &= turned

        print("\n=== the joint names still resolve ===")
        # The retargeter's alias table is its own and can change under us.
        # If it did, the foot would silently resolve to the toe.
        from smplh_joints import EXPECTED, check_aliases
        resolved = check_aliases()
        print(f"  {resolved}")
        print(f"  the foot is the ankle ({resolved['l_foot']}), the toe is "
              f"{resolved['l_toe']}")
        ok &= resolved == EXPECTED

        print("\n=== the dz channel (the squat) ===")
        dz = csv[:, 4]
        print(f"  dz {dz.min():+.4f} .. {dz.max():+.4f} m "
              f"(a 25 cm squat at height_scale 0.035 is ~9 mm)")
        ok &= abs(dz.min()) > 0.002

        print("\n=== without the rotations the twist is lost ===")
        npz2 = make_npz(td / "norot.npz", with_rotations=False)
        csv2 = td / "norot.csv"
        convert(["--input", str(npz2), "--out-dir", str(out_dir),
                 "--name", "NoRot", "--fps", "30", "--csv-out", str(csv2),
                 "--xml", XML])
        yaw2 = read_csv(csv2)[:, 7]
        print(f"  head_yaw range: {yaw2.min():+.3f} .. {yaw2.max():+.3f} rad")
        print("  (SMPL-H has no ears, so this is the shoulder-line fallback)")
        ok &= abs(yaw2).max() < 0.2

        print("\n=== the scale ===")
        scale, leg = human_scale(np.load(npz)["keypoints3d"])
        print(f"  a human in metres: leg {leg:.3f} m, scale {scale:.4f}")
        ok &= abs(scale - 1.0) < 1e-9
        npz3 = make_npz(td / "big.npz", scale=10.0)
        scale3, leg3 = human_scale(np.load(npz3)["keypoints3d"])
        print(f"  the same motion x10: leg {leg3:.3f} m, scale {scale3:.4f} "
              f"-> leg {(leg3 * scale3):.3f} m")
        ok &= abs(leg3 * scale3 - 0.85) < 0.01

        print("\n=== a batched npz (the official pipeline's own output) ===")
        raw = dict(np.load(npz))
        batched = td / "batched.npz"
        np.savez(batched, **{k: np.expand_dims(v, 0) for k, v in raw.items()})
        from hymotion_to_motionlib import load_hymotion
        loaded = load_hymotion(batched)
        print(f"  keypoints3d {loaded['positions'].shape}, "
              f"rotations {loaded['rotations'].shape}")
        ok &= loaded["positions"].shape == (40, 22, 3)
        ok &= loaded["rotations"].shape == (40, 22, 3, 3)

        print("\n=== the rotations round-trip ===")
        rot6d = np.load(npz)["rot6d"]
        back = rot6d_to_matrix(rot6d)
        glob = forward_kinematics(back)
        # The turn is about SMPL-H's vertical (y), so the angle comes out of
        # the first row: atan2(m02, m00) is the rotation that takes the
        # forward axis (z) towards the left axis (x).
        turned = np.degrees(np.arctan2(glob[-1, HEAD, 0, 2], glob[-1, HEAD, 0, 0]))
        print(f"  the head's world frame turns {turned:+.1f} deg about the vertical")
        ok &= abs(turned - 90.0) < 1.0

    print("\n" + ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
