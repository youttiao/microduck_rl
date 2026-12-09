"""SMPL-H's skeleton, and how it maps onto the retargeter's joint names.

SMPL-H is one of the skeletons a human motion can arrive in -- HY-Motion's
output is the one that reaches this folder most often -- and it disagrees
with the retargeter about two things:

  * **what a "foot" is.** The retargeter reads a human's FOOT at the ankle:
    CMU's `LeftFoot` IS the ankle and the toe is a separate joint. SMPL-H's
    foot joint is the toe, and `retarget_human.JOINT_ALIASES` tries
    `left_foot` BEFORE `left_ankle` -- so SMPL-H's names unchanged would
    resolve the foot to the toe and quietly drop the ankle.
  * **the order.** The 22 body joints come in SMPL-H's order, and the body
    model pads 30 more (the fingers and the face) behind them.

So the source-dataset facts live HERE, in one place, and the tools that
read SMPL-H ask this module instead of keeping their own copy. The alias
table itself stays in `retarget_human` -- it is the retargeter's, and it
can change under us -- so `check_aliases()` re-verifies the mapping
against it, and the test suite runs that check.
"""

from __future__ import annotations

# SMPL-H's 22 body joints, in the order the model emits them.
JOINTS = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
)

# SMPL-H's kinematic tree: joint i hangs off its parent, the root's parent
# is itself. The rotations in an npz's `rot6d` are parent-relative, so
# running this tree turns them into world-space joint frames.
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14,
           16, 17, 18, 19)

# The names the retargeter reads, for the same 22 joints. Only two of
# SMPL-H's are renamed: the ankle keeps the ankle's name and becomes the
# FOOT (the retargeter's convention), and SMPL-H's foot joint -- which IS
# the toe -- is offered as the toe marker, which the retargeter reads for
# the foot's heading. Both names are in `retarget_human.JOINT_ALIASES`.
RETARGET_NAMES = tuple(
    "l_ankle" if n == "left_ankle" else
    "r_ankle" if n == "right_ankle" else
    "l_toe" if n == "left_foot" else
    "r_toe" if n == "right_foot" else n
    for n in JOINTS
)

# What the retargeter must find in those names: its canonical joint -> the
# index it resolves to. This is what `check_aliases` verifies.
EXPECTED = {
    "pelvis": 0, "head": 15, "neck": 12,
    "l_hip": 1, "r_hip": 2,
    "l_shoulder": 16, "r_shoulder": 17,
    "l_foot": 7, "r_foot": 8,      # the ankles
    "l_toe": 10, "r_toe": 11,      # SMPL-H's foot joints
}


def check_aliases() -> dict:
    """Resolve `RETARGET_NAMES` through the retargeter's alias table.

    Raises if the mapping stopped working -- which happens if
    `retarget_human.JOINT_ALIASES` changes underneath us. Returns the
    resolved mapping (canonical joint name -> index).
    """
    from retarget_human import resolve_joints

    got = resolve_joints(list(RETARGET_NAMES))
    wrong = {k: (got.get(k), v) for k, v in EXPECTED.items() if got.get(k) != v}
    if wrong:
        raise ValueError(
            "SMPL-H's joint names no longer resolve to the retargeter's "
            f"joints: {wrong} (got {got}). Either `JOINT_ALIASES` changed "
            "or `RETARGET_NAMES` needs renaming."
        )
    return got
