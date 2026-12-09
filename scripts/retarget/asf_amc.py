"""CMU's ASF + AMC -> joint positions and joint rotations.

Why not BVH
-----------
CMU's mocap site stopped serving BVH: a subject is ASF/AMC (and C3D) now.
The retargeter does not care -- it wants joint POSITIONS and, for the
head's twist, the joint ROTATIONS. Both come out of an ASF/AMC pair, so
this reads them directly and writes the same `.npz` the retargeter takes.

The ASF format
--------------
`:bonedata` gives every bone a `direction` (a unit vector), a `length`, an
`axis` (the bone's own local frame, as three Euler angles) and its `dof`
(which rotations it has). `:hierarchy` gives the tree. `:units length 0.45`
says one ASF unit is 0.45 m.

The forward kinematics is the one every reference implementation uses (CMU's
own asfamc, cgkit's reader, polymelt, the HumanML3D CMU converter):

    M[bone] = M[parent] @ C @ L @ C^T        # the bone's world orientation
    E[bone] = E[parent] + length * (M[bone] @ direction)

where `C` is the bone's `axis` frame and `L` the product of its DOF
rotations. Two details are easy to get wrong and both wreck the motion:

  * the link is carried by the BONE, not by its parent -- a bone's DOFs
    swing the bone, and the bone's own direction and length say how far
    along that bone its child sits;
  * the ASF spells its DOF axes "rx", "ry", "rz", and a rotation helper
    that only knows "x", "y", "z" silently turns every one of them into a
    rotation about Z -- which turns every leg's flexion into a sideways
    swing.

The AMC file is one frame per block: a line per bone with DOFs, in the
hierarchy's order, with the values in that bone's `dof` order, in degrees.

    python asf_amc.py --asf 01.asf --amc 01_01.amc --out walk01.npz
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

# The bones the retargeter needs, and the names this skeleton gives them.
# CMU's subjects use two naming schemes: the standard one (Hips,
# LeftUpLeg, LeftFoot, ...) and the "FoxedUp" one (lhipjoint, lfemur,
# lfoot, ...) that some subjects ship.
CANONICAL = {
    "pelvis":     ("root", "hips", "pelvis"),
    "l_hip":      ("lhipjoint", "leftupleg", "l_upleg"),
    "r_hip":      ("rhipjoint", "rightupleg", "r_upleg"),
    "l_shoulder": ("lhumerus", "leftarm", "leftshoulder"),
    "r_shoulder": ("rhumerus", "rightarm", "rightshoulder"),
    "neck":       ("lowerneck", "neck", "spine", "spine1", "spine2"),
    "head":       ("head",),
    "l_foot":     ("lfoot", "leftfoot"),
    "r_foot":     ("rfoot", "rightfoot"),
    "l_toe":      ("ltoes", "lefttoebase", "lefttoe"),
    "r_toe":      ("rtoes", "righttoebase", "righttoe"),
}


# ------------------------------------------------------------------ ASF

class Bone:
    """One bone of an ASF skeleton."""

    __slots__ = ("name", "direction", "length", "axis", "axis_order", "dof",
                 "parent", "children", "id")

    def __init__(self, name):
        self.name = name
        self.direction = np.zeros(3)
        self.length = 0.0
        self.axis = np.zeros(3)       # Euler angles, degrees
        self.axis_order = "XYZ"
        self.dof: list[str] = []
        self.parent: int | None = None
        self.children: list[int] = []
        self.id = 0


class Skeleton:
    def __init__(self):
        self.bones: list[Bone] = []
        self.root_order: list[str] = []
        self.root_axis = np.zeros(3)
        self.root_axis_order = "XYZ"
        self.unit_length = 1.0

    def index(self, name: str) -> int:
        for i, b in enumerate(self.bones):
            if b.name.lower() == name.lower():
                return i
        raise KeyError(name)


def _euler_matrix(angles_deg: np.ndarray, order: str = "XYZ") -> np.ndarray:
    """Intrinsic Euler angles (degrees) -> rotation matrix.

    `order` names the axes in the order they are applied, so "XYZ" is
    Rz @ Ry @ Rx -- the same convention BVH uses.
    """
    mats = {}
    for axis, ang in zip(order.upper(), angles_deg):
        c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        if axis == "X":
            mats["X"] = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        elif axis == "Y":
            mats["Y"] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        else:
            mats["Z"] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    R = np.eye(3)
    for axis in order.upper():          # pre-multiply: the first axis ends up rightmost
        R = mats[axis] @ R
    return R


def load_asf(path: str | Path) -> Skeleton:
    """Parse an ASF file into a Skeleton.

    The file is a sequence of sections (":units", ":root", ":bonedata",
    ":hierarchy"), each with a body of indented key-value lines. The body of
    ":units" and ":root" is read here; ":bonedata" and ":hierarchy" are
    block-structured ("begin ... end") and are read in their own passes.
    """
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    skel = Skeleton()

    # --- split the file into sections ---------------------------------
    sections: list[tuple[str, list[str]]] = []
    name = None
    body: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith(":"):
            if name is not None:
                sections.append((name, body))
            name = stripped[1:].split()[0].lower()
            body = []
        elif name is not None:
            body.append(stripped)
    if name is not None:
        sections.append((name, body))

    for sec, body in sections:
        if sec == "units":
            for line in body:
                parts = line.split()
                if len(parts) >= 2 and parts[0] == "length":
                    # "length 0.45": one ASF unit is 0.45 m.
                    skel.unit_length = float(parts[1])
        elif sec == "root":
            for line in body:
                parts = line.split()
                if not parts:
                    continue
                if parts[0] == "order":
                    skel.root_order = parts[1:]
                elif parts[0] == "axis":
                    angles, order = _parse_axis(parts[1:])
                    skel.root_axis = angles
                    skel.root_axis_order = order
        elif sec == "bonedata":
            for block in _blocks(body):
                bone = Bone("")
                for line in block:
                    parts = line.split()
                    if not parts:
                        continue
                    key = parts[0]
                    if key == "name":
                        bone.name = parts[1]
                    elif key == "direction":
                        bone.direction = np.array([float(x) for x in parts[1:4]])
                    elif key == "length":
                        bone.length = float(parts[1])
                    elif key == "axis":
                        angles, order = _parse_axis(parts[1:])
                        bone.axis = angles
                        bone.axis_order = order
                    elif key == "dof":
                        bone.dof = parts[1:]
                    elif key == "id":
                        bone.id = int(parts[1])
                if bone.name:
                    skel.bones.append(bone)
        elif sec == "hierarchy":
            for line in body:
                parts = line.split()
                if len(parts) < 2:
                    continue
                parent_name, kids = parts[0], parts[1:]
                pid = -1 if parent_name == "root" else skel.index(parent_name)
                for kid in kids:
                    cid = skel.index(kid)
                    skel.bones[cid].parent = pid
                    if pid >= 0:
                        skel.bones[pid].children.append(cid)

    if not skel.bones:
        raise ValueError(f"{path}: no bones found")
    return skel


def _parse_axis(tokens: list[str]) -> tuple[np.ndarray, str]:
    """An "axis" line: three angles (degrees) and an order word, or just
    the order word."""
    angles = []
    order = "XYZ"
    for t in tokens:
        if _is_num(t):
            angles.append(float(t))
        else:
            order = t.upper()
    while len(angles) < 3:
        angles.append(0.0)
    return np.array(angles[:3]), order


def _blocks(body: list[str]) -> list[list[str]]:
    """The "begin ... end" blocks of a section body."""
    out: list[list[str]] = []
    cur: list[str] | None = None
    for line in body:
        if line == "begin":
            cur = []
        elif line == "end":
            if cur is not None:
                out.append(cur)
            cur = None
        elif cur is not None:
            cur.append(line)
    return out


def _is_num(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


# ------------------------------------------------------------------ AMC

_FRAME_RE = re.compile(r"^\s*(\d+)\s*$")


def load_amc(path: str | Path, skel: Skeleton) -> list[dict[str, list[float]]]:
    """Parse an AMC file into a list of frames; each frame maps a bone name
    to its DOF values (in the bone's own `dof` order)."""
    frames: list[dict[str, list[float]]] = []
    current: dict[str, list[float]] = {}
    pending = False
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(":"):
                continue
            if _FRAME_RE.match(line):
                # A frame number: the previous block is a complete frame.
                if pending:
                    frames.append(current)
                    current = {}
                    pending = False
                continue
            parts = line.split()
            name, values = parts[0], [float(v) for v in parts[1:]]
            current[name] = values
            pending = True
    if pending:
        frames.append(current)
    return frames


# ------------------------------------------------------------------ FK

def forward_kinematics(skel: Skeleton, frames: list[dict[str, list[float]]],
                       fps: float = 120.0) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Joint positions (N, J, 3) in metres and world rotations (N, J, 3, 3).

    The bone order is the ASF's own order; `root` is not a bone, so the
    positions are the bones' origins.

    The bones are listed parent-first, so the tree can be walked in order.
    Each bone is solved for ALL the frames at once (the bones' local frames
    do not change from frame to frame), which keeps a five-megabyte AMC
    file to a few seconds.

    The bone's origin is its parent's origin plus the bone's own direction
    and length, carried by the BONE's world rotation -- so the bone's DOFs
    swing the bone and everything below it. See the module docstring.
    """
    names = [b.name for b in skel.bones]
    n_bones = len(skel.bones)
    n = len(frames)

    pos = np.zeros((n, n_bones, 3))
    rot = np.zeros((n, n_bones, 3, 3))

    # --- the root, for every frame ------------------------------------
    root_R_axis = _euler_matrix(skel.root_axis, skel.root_axis_order)
    root_pos = np.zeros((n, 3))
    root_R = np.zeros((n, 3, 3))
    for f, frame in enumerate(frames):
        vals = frame.get("root", [])
        t = np.zeros(3)
        R = np.eye(3)
        k = 0
        for ch in skel.root_order:
            if k >= len(vals):
                break
            v = vals[k]
            k += 1
            if ch == "TX":
                t[0] = v
            elif ch == "TY":
                t[1] = v
            elif ch == "TZ":
                t[2] = v
            elif ch in ("RX", "RY", "RZ"):
                R = _axis_rotation(ch[1].lower(), v) @ R
        root_pos[f] = t
        root_R[f] = root_R_axis @ R @ root_R_axis.T

    # --- each bone's local rotation, for every frame -------------------
    for i, bone in enumerate(skel.bones):
        R_axis = _euler_matrix(bone.axis, bone.axis_order)
        dof_vals = np.zeros((n, len(bone.dof)))
        for f, frame in enumerate(frames):
            vals = frame.get(bone.name.lower(), [])
            for d, v in enumerate(bone.dof[:len(vals)]):
                dof_vals[f, d] = vals[d]
        R_dof = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        for d, axis in enumerate(bone.dof):
            R_dof = _axis_rotation_batch(axis, dof_vals[:, d]) @ R_dof
        local = R_axis @ R_dof @ R_axis.T

        # --- and its place in the world --------------------------------
        pid = bone.parent
        if pid is None or pid < 0:
            p_pos, p_R = root_pos, root_R
        else:
            p_pos, p_R = pos[:, pid], rot[:, pid]
        rot[:, i] = p_R @ local
        # The bone's link is carried by the BONE, not by its parent: a bone's
        # dofs swing the bone, and the bone's own direction and length say how
        # far along that bone its child sits. This is the convention every
        # reference implementation uses (CMU's own asfamc, cgkit's reader,
        # polymelt, the HumanML3D CMU converter):
        #
        #     M[bone] = M[parent] @ C @ L @ C^T
        #     E[bone] = E[parent] + length * (M[bone] @ direction)
        #
        # Placing the link with the PARENT's rotation instead loses every
        # bone's swing: the femur's rx (the thigh's flexion) then moves the
        # shin about the knee and leaves the knee itself where it was, so the
        # leg never swings fore-aft and the retargeted gait is a shuffle.
        pos[:, i] = p_pos + np.einsum("nij,j->ni", rot[:, i],
                                      bone.direction * bone.length)

    return pos, rot, names


def _axis_rotation(axis: str, degrees: float) -> np.ndarray:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    axis = axis[-1].lower()          # the ASF spells its dofs "rx", "ry", "rz"
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _axis_rotation_batch(axis: str, degrees: np.ndarray) -> np.ndarray:
    """(N,) angles -> (N, 3, 3) rotation matrices.

    `axis` may be spelled "x" or the ASF's "rx"; both mean the same axis.
    """
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    n = len(degrees)
    M = np.zeros((n, 3, 3))
    axis = axis[-1].lower()
    if axis == "x":
        M[:, 0, 0] = 1.0
        M[:, 1, 1] = c
        M[:, 1, 2] = -s
        M[:, 2, 1] = s
        M[:, 2, 2] = c
    elif axis == "y":
        M[:, 0, 0] = c
        M[:, 0, 2] = s
        M[:, 1, 1] = 1.0
        M[:, 2, 0] = -s
        M[:, 2, 2] = c
    else:
        M[:, 0, 0] = c
        M[:, 0, 1] = -s
        M[:, 1, 0] = s
        M[:, 1, 1] = c
        M[:, 2, 2] = 1.0
    return M


def detect_scale(joints: np.ndarray, names: list[str]) -> float:
    """Metres per ASF unit, from the skeleton's own proportions.

    The ASF's ":units length" line does NOT mean what it looks like: the
    stock CMU skeletons say "length 0.45", which would make a femur five
    metres long. The real conversion is about 0.045 m per unit, and it
    differs between skeletons -- so it is measured from the data instead:
    the pelvis-to-head distance is fixed by the skeleton, not the pose, so
    its 90th percentile over the motion scales it to a human's.
    """
    lower = [n.lower() for n in names]
    if "pelvis" not in lower or "head" not in lower:
        return 1.0
    p, h = lower.index("pelvis"), lower.index("head")
    d = np.linalg.norm(joints[:, h] - joints[:, p], axis=1)
    ref = float(np.percentile(d, 90))
    if ref <= 1e-6:
        return 1.0
    s = 0.52 / ref
    return 1.0 if 0.2 <= s <= 5.0 else s


def canonical_index(names: list[str]) -> dict[str, int]:
    """Map the retargeter's canonical joint names onto this skeleton."""
    lower = [n.lower() for n in names]
    out: dict[str, int] = {}
    for canon, aliases in CANONICAL.items():
        for a in aliases:
            if a in lower:
                out[canon] = lower.index(a)
                break
    return out


def add_pelvis(pos: np.ndarray, rot: np.ndarray, names: list[str],
               idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    """Synthesize a pelvis joint when the skeleton has none.

    Some CMU skeletons hang the legs off the root directly, so there is no
    pelvis bone -- the pelvis IS the midpoint between the two hips (that is
    how the retargeter expects it: the trunk frame is built from the
    shoulders and the neck measured against the pelvis).
    """
    if "pelvis" in idx:
        return pos, rot, names, idx
    if "l_hip" not in idx or "r_hip" not in idx:
        return pos, rot, names, idx
    l, r = idx["l_hip"], idx["r_hip"]
    mid = 0.5 * (pos[:, l] + pos[:, r])                 # (N, 3)
    pos = np.concatenate([pos, mid[:, None, :]], axis=1)
    # The pelvis's own rotation is never used (the retargeter builds the
    # trunk frame from the shoulders and the neck), so the hip's stands in.
    rot = np.concatenate([rot, rot[:, l:l + 1]], axis=1)
    names = list(names) + ["pelvis"]
    idx = dict(idx)
    idx["pelvis"] = len(names) - 1
    return pos, rot, names, idx


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asf", required=True, type=Path)
    ap.add_argument("--amc", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fps", type=float, default=120.0)
    ap.add_argument("--names", type=Path, default=None,
                    help="write the joint names here as JSON (for the "
                         "retargeter's --joint-names)")
    args = ap.parse_args(argv)

    skel = load_asf(args.asf)
    frames = load_amc(args.amc, skel)
    pos, rot, names = forward_kinematics(skel, frames, args.fps)
    idx = canonical_index(names)
    pos, rot, names, idx = add_pelvis(pos, rot, names, idx)
    missing = [c for c in ("pelvis", "l_shoulder", "r_shoulder", "head") if c not in idx]
    if missing:
        print(f"cannot find {missing} in this skeleton; bones are {names}", file=sys.stderr)
        return 1
    scale = detect_scale(pos, names)
    pos = pos * scale

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out,
                        joints=pos,
                        rotations=rot,
                        joint_names=np.array(names),
                        fps=np.float64(args.fps))
    if args.names:
        args.names.write_text(json.dumps(names), encoding="utf-8")
    print(f"{args.out}: {pos.shape[0]} frames, {pos.shape[1]} joints, {args.fps:g} Hz")
    print(f"  scale: {scale:.5f} m per ASF unit (measured from the skeleton)")
    print(f"  canonical joints: "
          + ", ".join(f"{k}={names[v]}" for k, v in sorted(idx.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
