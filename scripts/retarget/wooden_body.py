"""The wooden body model HY-Motion ships, driven from an npz's rot6d.

HY-Motion writes a SMPL-H body motion, and its ComfyUI plugin carries the
body model that turns that into a mesh: a rigged "wooden boy" with 52
joints, a vertex template, skin weights and a face list, in
`assets/dump_wooden/`.

This module reads that model and applies the motion to it, so a viewer can
show the human as a MESH rather than as a stick figure. The retargeted
duck, by contrast, has a real robot mesh, and a bone-bones human next to it
reads as two different things.

The skinning is the plugin's own `simple_lbs`, reimplemented in numpy so it
runs in the retarget toolchain's environment (which has no torch). The
convention it uses is worth stating, because it is not the usual one:

  * the rotations are PARENT-RELATIVE, so the chain is accumulated from the
    root down;
  * the joint offsets are the REST offsets (child minus parent in the
    template), so the chain's translation is the posed joint position
    measured from the template's own origin;
  * the skinning transform for a vertex is that joint's chain transform
    MINUS the rest pose's contribution -- `transforms - R * j_template` --
    which is what makes the mesh follow the skeleton without the template's
    absolute offset leaking in.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_model(model_dir: Path) -> dict:
    """The wooden body's template, skinning and face data.

    Returns the arrays `skin()` needs, plus the joint names so a caller can
    find the SMPL-H joints it cares about.
    """
    model_dir = Path(model_dir)

    def read(name, dtype):
        return np.fromfile(model_dir / name, dtype=dtype)

    v_template = read("v_template.bin", np.float32).reshape(-1, 3)
    j_template = read("j_template.bin", np.float32).reshape(-1, 3)
    parents = read("kintree.bin", np.int32)
    faces = read("faces.bin", np.uint16).reshape(-1, 3)
    skin_weights = read("skinWeights.bin", np.float32).reshape(len(v_template), 4)
    skin_indices = read("skinIndice.bin", np.uint16).reshape(len(v_template), 4).astype(np.int64)
    names_path = model_dir / "joint_names.json"
    joint_names = json.loads(names_path.read_text()) if names_path.exists() else []
    return {
        "v_template": v_template.astype(np.float64),
        "j_template": j_template.astype(np.float64),
        "parents": parents.astype(np.int64),
        "faces": faces.astype(np.uint32),
        "skin_weights": skin_weights.astype(np.float64),
        "skin_indices": skin_indices,
        "joint_names": joint_names,
    }


def rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    """6D rotation representation -> 3x3 matrices.

    Zhou et al. 2019, the same convention HY-Motion's own
    `hymotion/utils/geometry.py` uses: the first three numbers are a first
    column and the second three a second, Gram-Schmidt'd into an
    orthonormal frame.
    """
    x = rot6d.reshape(*rot6d.shape[:-1], 3, 2)
    a1, a2 = x[..., 0], x[..., 1]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-9)
    b2 = a2 - b1 * np.sum(b1 * a2, axis=-1, keepdims=True)
    b2 = b2 / np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-9)
    b3 = np.cross(b1, b2)
    return np.stack((b1, b2, b3), axis=-1)


def skin(model: dict, rot6d: np.ndarray, transl: np.ndarray | None = None) -> dict:
    """Pose the wooden body with a motion.

    `rot6d` is (L, 22, 6) -- SMPL-H's 22 body joints -- and `transl` is
    (L, 3), the root's world translation. The 30 joints past the body ones
    (the fingers and the face) are padded with identity, exactly as the
    plugin does: the model only ever predicts the body.

    Returns the posed vertices (L, V, 3), the posed joint positions
    (L, 52, 3) and the world-space joint frames (L, 52, 3, 3).

    The VERTICES are not computed here. A viewer that supports a skinned
    mesh (viser does) does the linear blend skinning in the browser from
    these joints and the model's skin weights, and pushing 24 000 vertices
    per frame over a websocket is what made the first attempt crawl.
    """
    j_template = model["j_template"]
    parents = model["parents"]
    n_joints = len(j_template)

    L = rot6d.shape[0]
    rot_mats = rot6d_to_matrix(np.asarray(rot6d, dtype=np.float64))
    if rot_mats.shape[1] == 22 and n_joints > 22:
        eye = np.broadcast_to(np.eye(3), (L, n_joints - 22, 3, 3))
        rot_mats = np.concatenate([rot_mats, eye], axis=1)

    # The rest offsets: child minus parent.
    rel_joints = j_template.copy()
    rel_joints[1:] = j_template[1:] - j_template[parents[1:]]

    # Forward kinematics: the chain from the root down. The chain's rotation
    # is the joint's WORLD rotation and its translation is the joint's world
    # position -- which is what a skinned viewer wants.
    chain = np.zeros((L, n_joints, 4, 4))
    chain[:, :, :3, :3] = rot_mats
    chain[:, :, :3, 3] = rel_joints[None, :, :]
    chain[:, :, 3, 3] = 1.0
    for i in range(1, n_joints):
        chain[:, i] = chain[:, parents[i]] @ chain[:, i]
    posed_joints = chain[:, :, :3, 3].copy()

    if transl is not None:
        posed_joints = posed_joints + np.asarray(transl, dtype=np.float64)[:, None, :]

    return {
        "joints": posed_joints,
        "rotations": chain[:, :, :3, :3],
    }


def dense_skin_weights(model: dict) -> np.ndarray:
    """The model's skin weights as a (V, J) matrix.

    The template carries four weights and four bone indices per vertex;
    viser's skinned mesh wants the dense form and picks the four largest
    itself.
    """
    weights = model["skin_weights"]
    indices = model["skin_indices"]
    n_joints = len(model["j_template"])
    dense = np.zeros((len(weights), n_joints))
    rows = np.arange(len(weights))[:, None]
    np.add.at(dense, (rows, indices), weights)
    return dense


def body_joint_indices(model: dict) -> list[int]:
    """The indices of the 22 SMPL-H body joints in the 52-joint model.

    The wooden body's first 22 joints ARE SMPL-H's, in SMPL-H's order (the
    model was built from it), and the 30 after them are the fingers and the
    face. This returns the first 22, so a caller can index the body's own
    joints without assuming.
    """
    names = model.get("joint_names") or []
    if len(names) >= 22:
        return list(range(22))
    return list(range(min(22, len(model["j_template"]))))
