"""HY-Motion (Tencent Hunyuan) npz -> the MicroDuck motion library.

Tencent's HY-Motion 1.0 is a text-to-motion model: it writes a SMPL-H body
motion -- 22 joints, no fingers -- and saves it as an npz. This script is
the bridge from that npz to the "Tremendous" reference the expressive and
stepping envs read.

What HY-Motion gives us
------------------------
The npz that the ComfyUI plugin (`jtydhr88/ComfyUI-HY-Motion1`) and the
official pipeline write carries:

    keypoints3d        (L, 52, 3)  joint positions -- the POSE only
    rot6d              (L, 22, 6)  per-joint 6D rotations, parent-relative
    transl             (L, 3)      the root's world translation
    root_rotations_mat (L, 3, 3)   the root's rotation matrix
    text / duration / seed

The joints are SMPL-H's, in SMPL-H's order: pelvis, left_hip, right_hip,
spine1, left_knee, right_knee, spine2, left_ankle, right_ankle, spine3,
left_foot, right_foot, neck, left_collar, right_collar, head, left_shoulder,
right_shoulder, left_elbow, right_elbow, left_wrist, right_wrist -- and then
30 more for the fingers and the face, which the body model pads with identity
rotations because the model only ever predicts the 22 body joints. The world
frame is SMPL-H's too: x = the character's left, y = up, z = forward.

Four things have to be settled before the retargeter can read it:

  * **the world position.** `keypoints3d` is the body model's LBS output,
    which is the POSE: the root's translation is added to the vertices, not
    to the joints. The world positions are `keypoints3d + transl`, and
    reading `keypoints3d` alone leaves the body sunk below its own feet.
  * **the joint names.** The retargeter wants a human's FOOT at the ankle
    (CMU's "LeftFoot" is the ankle; the toe is a separate joint), but
    SMPL-H's foot joint is the toe -- and the retargeter tries "left_foot"
    before "left_ankle", so SMPL-H's names unchanged would resolve the foot
    to the toe and drop the ankle. The renaming lives in `smplh_joints.py`,
    with the other SMPL-H facts (the joint order, the kinematic tree), and
    `smplh_joints.check_aliases()` re-checks it against the retargeter's
    alias table.
  * **the head's twist.** SMPL-H has no ears, so the head's yaw and roll
    cannot be recovered from joint positions alone -- `retarget_human`
    says so and falls back to the shoulder line, which loses every head
    turn. HY-Motion ships the rotations, so they are run through the
    SMPL-H kinematic tree into world-space joint frames and handed over.
  * **the scale.** SMPL-H's template is already a human in metres (its leg
    bones add up to 0.78 m), so the positions are used as they are. A file
    that is NOT (a re-scaled export) is normalised to the retargeter's own
    human, the same way `asf_amc.py` and `bvh.py` do it.

Usage
-----
    python hymotion_to_motionlib.py --input motion.npz --out-dir motions/
    python hymotion_to_motionlib.py --input motion.npz --out-dir motions/ \
        --csv-out motion.csv --full-body

The `.npy` + `.joints.json` it writes are exactly what
`make_motion_library.py` reads, so the whole chain is:

    python hymotion_to_motionlib.py --input motion.npz --out-dir motions/
    python make_motion_library.py --src motions/ \
        --out src/mjlab_microduck/tasks/motion_data --full-body --register
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from duck_head_ik import DuckHeadIK  # noqa: E402
from retarget_human import retarget, write_csv  # noqa: E402
from smplh_joints import (  # noqa: E402
    JOINTS as SMPLH_JOINTS, PARENTS as SMPLH_PARENTS,
    RETARGET_NAMES as RETARGET_JOINT_NAMES, check_aliases,
)

DEFAULT_XML = "src/mjlab_microduck/robot/microduck/robot_groundcontact.xml"

# A human's leg, pelvis to ankle. The retargeter scales the foot travel by
# DUCK_LEG_LENGTH / HUMAN_LEG_LENGTH, so this is the length a source human
# is expected to have.
HUMAN_LEG_LENGTH = 0.85

# The leg length a source must fall inside to be taken as "already a human
# in metres". Outside it, the file is scaled to a human.
LEG_LENGTH_OK = (0.6, 1.2)

# The npz keys the positions might be under, best first.
POSITION_KEYS = ("keypoints3d", "joints", "joint_positions", "positions", "keypoints")

# The npz keys the rotations might be under.
ROT6D_KEYS = ("rot6d",)
ROT_MAT_KEYS = ("rotations", "joint_rotations", "rotations_mat", "rotation_matrices")


# --------------------------------------------------------------- the npz side

def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """6D rotation representation -> 3x3 matrices.

    Zhou et al., "On the Continuity of Rotation Representations in Neural
    Networks", CVPR 2019 -- the same convention HY-Motion's own
    `hymotion/utils/geometry.py` uses: the first three numbers are a
    (not-quite-normalised) first column and the second three a second
    column, Gram-Schmidt'd into an orthonormal frame.
    """
    x = rot6d.reshape(*rot6d.shape[:-1], 3, 2)
    a1, a2 = x[..., 0], x[..., 1]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-9)
    b2 = a2 - b1 * np.sum(b1 * a2, axis=-1, keepdims=True)
    b2 = b2 / np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-9)
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-1)


def forward_kinematics(local: np.ndarray) -> np.ndarray:
    """Parent-relative joint rotations -> world-space joint frames.

    `local` is (L, J, 3, 3); the result is (L, J, 3, 3). The root's frame is
    its own rotation; every other joint composes its parent's frame with its
    own.
    """
    out = np.empty_like(local)
    for i in range(local.shape[1]):
        p = SMPLH_PARENTS[i]
        out[:, i] = local[:, i] if p < 0 else out[:, p] @ local[:, i]
    return out


def _squeeze_batch(arr: np.ndarray, ndim_with_batch: int) -> np.ndarray:
    """Drop a leading batch axis of 1, if the array has one.

    `ndim_with_batch` is what the array's shape would be WITH a batch axis,
    so a one-frame motion is not mistaken for a batch of one.
    """
    arr = np.asarray(arr)
    if arr.ndim == ndim_with_batch and arr.shape[0] == 1:
        return arr[0]
    return arr


def load_hymotion(path: Path, add_translation: bool = True) -> dict:
    """Read the npz HY-Motion wrote.

    Returns a dict with the joint positions (L, 22, 3) in WORLD coordinates,
    the world-space joint frames (L, 22, 3, 3) when the rotations are there,
    and whatever metadata the file carried.

    Two things about the file's geometry, both read off the upstream source
    rather than guessed:

    * `keypoints3d` is the body model's LBS output, and that is the POSE
      ONLY -- the global translation is added to the vertices, not to the
      joints (`hymotion/pipeline/body_model.py`, the `forward` method:
      `vertices = vertices + trans[:, None, :]` while `keypoints3d` stays
      `posed_joints`). So the world positions are
      `keypoints3d + transl[:, None, :]`, and reading `keypoints3d` alone
      leaves the body sunk below its own feet.
    * the body model has 52 joints (22 body + 30 finger/face). `forward`
      pads the rotations with identity when the model is asked for 22, so
      `keypoints3d` comes out with all 52 -- the first 22 are the body
      joints, the rest are the fingers hanging off the wrists.
    """
    z = np.load(path, allow_pickle=True)
    names = list(z.files)

    pos = None
    for key in POSITION_KEYS:
        if key in names:
            pos = np.asarray(_squeeze_batch(z[key], 4), dtype=np.float64)
            break
    if pos is None:
        raise ValueError(
            f"{path}: no joint positions. Expected one of {POSITION_KEYS}; "
            f"the file has {names}. HY-Motion's npz normally carries "
            "'keypoints3d'."
        )
    if pos.ndim != 3 or pos.shape[-1] != 3:
        raise ValueError(f"{path}: joint positions must be (L, J, 3), got {pos.shape}")
    if pos.shape[1] < len(SMPLH_JOINTS):
        raise ValueError(
            f"{path}: expected at least {len(SMPLH_JOINTS)} SMPL-H joints, "
            f"got {pos.shape[1]}"
        )
    if pos.shape[1] > len(SMPLH_JOINTS):
        # The 30 finger and face joints that follow the body joints are not
        # part of the motion the duck tracks.
        pos = pos[:, :len(SMPLH_JOINTS)]

    # The root's world translation, if the file has it.
    transl = None
    if "transl" in names:
        transl = np.asarray(_squeeze_batch(z["transl"], 3), dtype=np.float64)
        if transl.shape[-1] != 3 or transl.shape[0] != pos.shape[0]:
            transl = None
    if transl is not None and add_translation:
        pos = pos + transl[:, None, :]

    # The rotations, if the file has them: 6D (parent-relative) or matrices.
    rot = None
    for key in ROT6D_KEYS:
        if key in names:
            rot6d = np.asarray(_squeeze_batch(z[key], 4), dtype=np.float64)
            if rot6d.shape[-1] == 6:
                if rot6d.shape[1] > len(SMPLH_JOINTS):
                    rot6d = rot6d[:, :len(SMPLH_JOINTS)]
                rot = forward_kinematics(rot6d_to_matrix(rot6d))
            break
    if rot is None:
        for key in ROT_MAT_KEYS:
            if key in names:
                rot = np.asarray(_squeeze_batch(z[key], 5), dtype=np.float64)
                if rot.shape[-2:] != (3, 3):
                    rot = None
                break

    meta = {}
    for key in ("text", "duration", "seed"):
        if key in names:
            try:
                meta[key] = z[key].tolist() if hasattr(z[key], "tolist") else z[key]
            except Exception:  # noqa: BLE001 - metadata is optional
                pass
    if "fps" in names:
        try:
            meta["fps"] = float(z["fps"])
        except Exception:  # noqa: BLE001
            pass

    return {"positions": pos, "rotations": rot, "transl": transl, "meta": meta}


# ------------------------------------------------------------- the scale side

def human_scale(positions: np.ndarray) -> tuple[float, float]:
    """Metres per source unit, from the skeleton itself.

    The leg is measured by its two BONES -- hip to knee, knee to ankle --
    because a bone's length does not change with the pose, while the
    pelvis-to-ankle distance does (it shrinks in a squat). A skeleton that
    already looks like a human in metres is taken as it is; anything else
    is scaled so the leg is `HUMAN_LEG_LENGTH`.

    Returns (scale, leg_length).
    """
    def bone(a: str, b: str) -> float:
        pa = positions[:, SMPLH_JOINTS.index(a)]
        pb = positions[:, SMPLH_JOINTS.index(b)]
        return float(np.median(np.linalg.norm(pb - pa, axis=1)))

    leg = bone("left_hip", "left_knee") + bone("left_knee", "left_ankle")
    if leg <= 1e-6:
        return 1.0, 0.0
    if LEG_LENGTH_OK[0] <= leg <= LEG_LENGTH_OK[1]:
        return 1.0, leg
    return HUMAN_LEG_LENGTH / leg, leg


# ------------------------------------------------------------------- the CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path,
                    help="the npz HY-Motion wrote")
    ap.add_argument("--out-dir", required=True, type=Path,
                    help="where to write the .npy and .joints.json")
    ap.add_argument("--name", default=None,
                    help="the motion's name (default: the npz's stem)")
    ap.add_argument("--fps", type=float, default=None,
                    help="the source frame rate (default: the file's, else 30 -- "
                         "HY-Motion renders at 30 Hz)")
    ap.add_argument("--csv-out", type=Path, default=None,
                    help="also write the Tremendous CSV here")
    ap.add_argument("--full-body", action="store_true",
                    help="the CSV also carries the 12 step channels (foot "
                         "targets, contact schedule, root displacement)")
    ap.add_argument("--xml", default=DEFAULT_XML, help="the duck's MJCF (for the head IK)")
    ap.add_argument("--no-transl", action="store_true",
                    help="do NOT add the root's world translation to the joint "
                         "positions. HY-Motion's keypoints3d is the pose only, "
                         "so by default the translation IS added -- use this "
                         "only for a file whose positions already carry it")
    ap.add_argument("--scale", type=float, default=None,
                    help="force the metres-per-unit factor (default: measured "
                         "from the skeleton)")
    ap.add_argument("--no-scale", action="store_true",
                    help="use the positions as they are, whatever their scale")
    ap.add_argument("--height-scale", type=float, default=None)
    ap.add_argument("--smooth-s", type=float, default=0.08)
    ap.add_argument("--tail-frac", type=float, default=0.12)
    ap.add_argument("--length-scale", type=float, default=None)
    ap.add_argument("--time-scale", type=float, default=None)
    ap.add_argument("--contact-height", type=float, default=0.03)
    ap.add_argument("--max-clearance", type=float, default=0.025)
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args(argv)

    name = args.name or args.input.stem
    # Fail loudly if the retargeter's alias table moved under us: the names
    # below resolve through it, and a silent mis-resolution would read the
    # toe as the foot.
    check_aliases()
    motion = load_hymotion(args.input, add_translation=not args.no_transl)
    positions = motion["positions"]
    rotations = motion["rotations"]
    transl = motion["transl"]

    scale, leg = human_scale(positions)
    if args.no_scale:
        scale = 1.0
    elif args.scale is not None:
        scale = args.scale
    if scale != 1.0:
        positions = positions * scale

    fps = float(args.fps) if args.fps is not None else 0.0
    if fps <= 0.0:
        fps = float(motion["meta"].get("fps") or 30.0)

    print(f"motion      {name}")
    print(f"frames      {positions.shape[0]} at {fps:g} Hz "
          f"({positions.shape[0] / max(fps, 1e-9):.2f} s)")
    print(f"leg         {leg:.3f} m in the source, scale {scale:.4f}")
    if transl is None:
        print("translation none in the file -- the positions are read as world "
              "coordinates already")
    else:
        travel = float(np.abs(transl - transl[0]).max())
        print(f"translation {transl[0].round(3).tolist()} at the first frame, "
              f"{travel:.3f} m of travel; added to the joint positions")
    if rotations is None:
        print("rotations   none in the file -- the head's yaw and roll cannot "
              "be recovered (SMPL-H has no ears), so they fall back to the "
              "shoulder line")
    else:
        print(f"rotations   {rotations.shape[0]} frames, world-space joint frames")
    if motion["meta"].get("text"):
        print(f"prompt      {motion['meta']['text']!r}")

    out_dir = args.out_dir
    npy_path = out_dir / f"{name}.npy"
    json_path = out_dir / f"{name}.joints.json"
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(npy_path, positions.astype(np.float64))
        json_path.write_text(json.dumps(
            {"joint_names": list(RETARGET_JOINT_NAMES), "fps": fps}, indent=2),
            encoding="utf-8")
        print(f"\nwrote {npy_path}")
        print(f"wrote {json_path}")

    if args.csv_out is None:
        return 0

    # The CSV: the same call `make_motion_library.py` makes, so the two
    # paths cannot drift apart.
    kw = {}
    if args.height_scale is not None:
        kw["height_scale"] = args.height_scale
    if args.length_scale is not None:
        kw["length_scale"] = args.length_scale
    if args.time_scale is not None:
        kw["time_scale"] = args.time_scale

    ik = DuckHeadIK(args.xml)
    t, vals, info, _q, steps = retarget(
        positions, list(RETARGET_JOINT_NAMES), fps, ik,
        smooth_s=args.smooth_s,
        tail_frac=args.tail_frac,
        full_body=args.full_body,
        contact_height=args.contact_height,
        max_clearance=args.max_clearance,
        rotations=rotations,
        rot_names=list(RETARGET_JOINT_NAMES),
        **kw,
    )
    print(json.dumps(info, indent=2))
    if not args.dry_run:
        write_csv(args.csv_out, t, vals, name, info, steps)
        print(f"wrote {args.csv_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
