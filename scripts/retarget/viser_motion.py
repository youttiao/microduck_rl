"""Watch a retargeted motion: the human on one side, the duck on the other.

This is the local viewer for the motion library -- the thing you open when
you want to know whether a retarget is RIGHT. The website's /motions page
shows the same pair, but offline: this one is interactive, and it draws the
things that decide whether a retarget is good:

  * the human as a MESH (HY-Motion's own rigged body), not a stick figure,
    so the pose reads the way a body reads;
  * the duck as its real mesh, posed by the reference channels, so what the
    duck is being asked to do is visible;
  * the ROOT TRAJECTORY of both, drawn on the floor -- the path the human
    actually took and the path the duck was asked to take;
  * the FOOT PATHS, coloured by contact, so foot skating and double support
    are visible at a glance;
  * the human at the retargeting's OWN length scale, so the two are one
    motion twice and the human's feet land exactly where the duck's do.

The layout is the one NVIDIA's Kimodo demo uses (viser, a light theme, a
grid floor, the character next to its path), because it is a good one and
because it makes the same point: a motion is a trajectory plus a pose, and
you want to see both.

    python scripts/retarget/viser_motion.py --batch ../tools/comfyui-hymotion/out/batch1

then open http://127.0.0.1:8080/.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import viser  # noqa: E402

from build_motion_showcase import Duck  # noqa: E402
from retarget_human import (  # noqa: E402
    STEP_COLS, _frames, _moving_median, gravity_frame, resolve_joints,
)
from wooden_body import dense_skin_weights, load_model, skin  # noqa: E402

REPO = HERE.parents[2]
XML_DEFAULT = REPO / "microduck_rl" / "src" / "mjlab_microduck" / "robot" / "microduck" / "robot_groundcontact.xml"
SCENE_DEFAULT = REPO / "microduck-platform" / "app" / "static" / "replay"
WOODEN_DEFAULT = (REPO / "tools" / "comfyui-hymotion" / "comfyui" / "custom_nodes"
                  / "ComfyUI-HY-Motion1" / "assets" / "dump_wooden")

# The human stands BEHIND the duck, far enough that the two do not overlap.
# The duck faces +x and the camera looks along +y, so this is to the LEFT on
# screen: the human and the duck are seen from the same side, one motion
# twice, at the same scale.
HUMAN_OFFSET = (-0.30, 0.0)

HUMAN_COLOR = (150, 186, 255)
HUMAN_TRAIL_COLOR = (150, 186, 255)
TRAJECTORY_COLOR = (214, 64, 64)
PLANTED_COLOR = (236, 138, 44)
SWING_COLOR = (58, 132, 214)

# The duck's leg over the human's: the scale at which a human and a duck
# are the same size, and so can be compared pose against pose.
DUCK_LEG_LENGTH = 0.117
HUMAN_LEG_LENGTH = 0.85
DUCK_LEG_RATIO = DUCK_LEG_LENGTH / HUMAN_LEG_LENGTH


# ---------------------------------------------------------------- quaternions

def _quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrices -> (w, x, y, z), one quaternion per matrix."""
    m = np.asarray(R, dtype=np.float64)
    flat = m.reshape(-1, 3, 3)
    n = len(flat)
    q = np.empty((n, 4))
    for i, mm in enumerate(flat):
        t = float(np.trace(mm))
        if t > 0.0:
            s = math.sqrt(t + 1.0) * 2.0
            q[i] = (0.25 * s, (mm[2, 1] - mm[1, 2]) / s,
                    (mm[0, 2] - mm[2, 0]) / s, (mm[1, 0] - mm[0, 1]) / s)
        elif mm[0, 0] > mm[1, 1] and mm[0, 0] > mm[2, 2]:
            s = math.sqrt(1.0 + mm[0, 0] - mm[1, 1] - mm[2, 2]) * 2.0
            q[i] = ((mm[2, 1] - mm[1, 2]) / s, 0.25 * s,
                    (mm[0, 1] + mm[1, 0]) / s, (mm[0, 2] + mm[2, 0]) / s)
        elif mm[1, 1] > mm[2, 2]:
            s = math.sqrt(1.0 + mm[1, 1] - mm[0, 0] - mm[2, 2]) * 2.0
            q[i] = ((mm[0, 2] - mm[2, 0]) / s, (mm[0, 1] + mm[1, 0]) / s,
                    0.25 * s, (mm[1, 2] + mm[2, 1]) / s)
        else:
            s = math.sqrt(1.0 + mm[2, 2] - mm[0, 0] - mm[1, 1]) * 2.0
            q[i] = ((mm[1, 0] - mm[0, 1]) / s, (mm[0, 2] + mm[2, 0]) / s,
                    (mm[1, 2] + mm[2, 1]) / s, 0.25 * s)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q.reshape(m.shape[:-2] + (4,))


def _slerp(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Spherical interpolation between two sets of quaternions."""
    d = np.sum(q0 * q1, axis=-1)
    q1 = np.where((d < 0.0)[..., None], -q1, q1)
    d = np.abs(d)
    theta = np.arccos(np.clip(d, -1.0, 1.0))
    st = np.sin(theta)
    lin = st < 1e-6
    s0 = np.where(lin, 1.0 - t, np.sin((1.0 - t) * theta) / np.where(lin, 1.0, st))
    s1 = np.where(lin, t, np.sin(t * theta) / np.where(lin, 1.0, st))
    out = s0[..., None] * q0 + s1[..., None] * q1
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


# ---------------------------------------------------------------- the duck

def duck_geometry(scene_dir: Path, duck: Duck) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """The duck's visual mesh, one merged mesh per rigid body.

    The site publishes the duck's geometry as a flattened scene: a list of
    geoms, each with the mesh it uses and the transform that places it in
    its body. The bodies are the MJCF's own bodies, in the MJCF's own
    order, so a body's world pose -- which the reference gives us -- puts
    its mesh in the world.

    A body's geoms are merged into ONE mesh, because a body moves as one
    piece: a body with twelve geoms would otherwise cost twelve transform
    updates per frame.
    """
    doc = json.loads((scene_dir / "scene-walk.json").read_text(encoding="utf-8"))
    blob = (scene_dir / "scene-walk.bin").read_bytes()
    vb, fb = doc["vertexBytes"], doc["faceBytes"]
    verts = np.frombuffer(blob[:vb], dtype=np.float32).reshape(-1, 3)
    # The face indices are 16-bit unless the scene says otherwise: the
    # scene's own reader has to agree, or the triangles point at vertices
    # that are not there.
    face_dtype = np.uint16 if int(doc.get("faceIndexBytes", 2)) == 2 else np.uint32
    faces = np.frombuffer(blob[vb:vb + fb], dtype=face_dtype).reshape(-1, 3)

    # The scene's body names -> the MJCF's body ids, by name: the scene's
    # own indices are only meaningful inside the scene.
    import mujoco
    body_id = {name: int(mujoco.mj_name2id(duck.model, mujoco.mjtObj.mjOBJ_BODY, name))
               for name in doc["bodies"]}

    per_body: dict[int, list] = {}
    for g in doc["geoms"]:
        m = doc["meshes"][g["mesh"]]
        v = verts[m["vertexOffset"]:m["vertexOffset"] + m["vertexCount"]].astype(np.float64)
        f = faces[m["faceOffset"]:m["faceOffset"] + m["faceCount"]]
        # The geom's own transform inside its body.
        w, x, y, z = g["quat"]
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ])
        v = v @ R.T + np.asarray(g["pos"], dtype=np.float64)
        per_body.setdefault(body_id[doc["bodies"][g["body"]]], []).append((v, f))

    out = []
    for name, bid in body_id.items():
        parts = per_body.get(bid)
        if not parts:
            continue
        vs, fs, off = [], [], 0
        for v, f in parts:
            vs.append(v)
            fs.append(f.astype(np.int64) + off)
            off += len(v)
        out.append((bid, np.concatenate(vs), np.concatenate(fs).astype(np.uint32)))
    return out


# ---------------------------------------------------------------- one motion

class Clip:
    """One retargeted motion, with everything the viewer draws.

    The human and the duck are the SAME motion twice. The human is drawn at
    the retargeting's own length scale, in the reference's own frame, on the
    reference's own (slowed) time base -- so the human's feet land exactly
    where the duck's feet land, frame for frame. That correspondence is the
    whole point: it is what lets you SEE whether the retarget is right
    instead of taking it on faith.
    """

    def __init__(self, directory: Path, model: dict, duck: Duck):
        self.dir = directory
        self.slug = directory.name
        info = json.loads((directory / f"{self.slug}.info.json").read_text(encoding="utf-8"))
        self.info = info

        cols, data, header = _read_csv(directory / f"{self.slug}.csv")
        self.t = data[:, cols.index("t")]
        ref = data[:, cols.index("roll"):cols.index("roll") + 8]
        steps = data[:, cols.index("lf_x"):cols.index("lf_x") + len(STEP_COLS)]
        self.frames = len(self.t)
        self.length_scale = float(info["steps"]["length_scale"])
        self.time_scale = float(info["steps"]["time_scale"])
        self.fps_in = float(info["fps_in"])

        # -- the duck ------------------------------------------------------
        self.duck_bodies = duck.poses(ref, steps, duck.home_foot)
        self.contacts = np.stack([steps[:, STEP_COLS.index("l_contact")],
                                  steps[:, STEP_COLS.index("r_contact")]], axis=1)
        self.duck_feet = np.stack([
            np.stack([duck.home_foot["left_foot"][0] + steps[:, 0],
                      duck.home_foot["left_foot"][1] + steps[:, 1]], axis=1),
            np.stack([duck.home_foot["right_foot"][0] + steps[:, 4],
                      duck.home_foot["right_foot"][1] + steps[:, 5]], axis=1),
        ], axis=1)                                    # (F, 2, 2)

        # -- the human -----------------------------------------------------
        self.disp, self.bones_quat, self.joint_index, self.reference_frame, self.human_base = \
            _human_bones(directory / f"{self.slug}.npz", model, info, self.t,
                         self.length_scale, self.time_scale, duck.home_foot)
        # The human is drawn at the DUCK's leg ratio by default, so the
        # two are the same size and their poses can be read against each
        # other. The reference's own scale is the other choice: at that
        # scale the human's feet land exactly where the duck's feet land,
        # which is the proof that the two are one motion -- but the
        # human is then as small as the duck's (capped) step.
        self.scale = DUCK_LEG_RATIO

    def human_positions(self) -> np.ndarray:
        """The human's bones, in world coordinates, at the chosen scale."""
        return self.human_base[None, None, :] + self.scale * self.disp

    @property
    def human_feet(self) -> np.ndarray:
        """The human's two feet, in world coordinates, per frame."""
        pos = self.human_positions()
        idx = self.joint_index
        return np.stack([pos[:, idx["l_foot"], :2],
                         pos[:, idx["r_foot"], :2]], axis=1)

    @property
    def human_root(self) -> np.ndarray:
        return self.human_positions()[:, self.joint_index["pelvis"], :2]

    @property
    def duck_root(self) -> np.ndarray:
        return self.duck_bodies[:, 1, 0:2]


def _read_csv(path: Path) -> tuple[list[str], np.ndarray, dict]:
    """The reference CSV: its columns, its rows, and its header's parameters."""
    lines = path.read_text(encoding="utf-8").splitlines()
    header = {}
    for line in lines[:2]:
        if not line.startswith("#"):
            continue
        for k, v in re.findall(r"(\w+)=([-\d.]+)", line):
            header[k] = float(v)
    cols = [c.strip() for c in
            re.search(r"columns: (.*?)\s*\[", lines[0]).group(1).split(",")]
    data = np.loadtxt(path, delimiter=",", comments="#")
    return cols, data, header


def _human_bones(npz_path: Path, model: dict, info: dict, t: np.ndarray,
                 length_scale: float, time_scale: float, home_foot: dict):
    """The human's bones -- positions and rotations -- in world coordinates.

    The mesh is HY-Motion's own rigged body: 52 joints, a vertex template
    and skin weights, driven by the npz's rotations. The bones are put in
    the DUCK's frame (the gravity-aligned reference frame the retargeting
    measured in), scaled by the retargeting's own length scale, and placed
    so that the human's left foot starts on the duck's left foot.

    The transform is the same one the retargeting used, in the same order,
    because it is the only way the human's feet land where the duck's do:

      1. the world's axes mean nothing, so the frame is built from the
         BODY's own up direction;
      2. the body is put on the ground (its lowest foot is the floor);
      3. the travel through the lab is removed -- the reference is in
         place, so the human beside it has to be in place too;
      4. the reference's own start heading is applied;
      5. everything is scaled by the reference's own length scale.

    Returns the bone positions (F, 52, 3), the bone quaternions (F, 52, 4),
    the joint index map and the reference frame the bones are in.
    """
    with np.load(npz_path, allow_pickle=True) as z:
        rot6d = np.asarray(z["rot6d"], dtype=np.float64)
        transl = np.asarray(z["transl"], dtype=np.float64)

    posed = skin(model, rot6d, transl=None)
    tpl_joints = posed["joints"]            # (L, 52, 3), the template's own frame
    tpl_rots = posed["rotations"]           # (L, 52, 3, 3), the same frame
    world = tpl_joints + transl[:, None, :]

    names = list(info["joint_names"]) if "joint_names" in info else None
    if names is None:
        # The retargeting's own resolved map: the canonical joint name ->
        # the column it used. It is what the reference was measured with,
        # so it is what the display has to agree with.
        idx = {k: int(v) for k, v in info["resolved_joints"].items()}
    else:
        idx = resolve_joints(names)
    # The body's 22 joints are the model's first 22, in SMPL-H's order.
    body = world[:, :22, :]

    r_t, _ = _frames(body, idx, want_ears=False)
    r_ref = gravity_frame(r_t)

    yaw0 = float(info["yaw0"])
    c, s = math.cos(yaw0), math.sin(yaw0)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    M = Rz @ r_ref.T                       # the human's world -> the duck's frame

    # -- 1. into the reference frame ------------------------------------
    P = (world - world[0:1, 0, :]) @ r_ref
    # -- 2. onto the ground ----------------------------------------------
    feet = [idx[k] for k in ("l_foot", "r_foot", "l_toe", "r_toe") if k in idx]
    P[:, :, 2] -= float(P[:, feet, 2].min())
    # -- 3. in place ------------------------------------------------------
    drift = _moving_median(P[:, 0, :2], max(1, int(round(1.0 * float(info["fps_in"])))))
    P[:, :, :2] -= (drift - drift[0])[:, None, :]

    # -- 4/5. the reference's heading and scale ---------------------------
    # The display position of a joint is a uniform offset plus the joint's
    # own offset, scaled:
    #
    #     display = base + scale * (Rz @ (P[joint] - P[left_foot]))
    #
    # The scale is the VIEWER's choice (the human can be drawn at the
    # reference's own scale, or at the duck's), so the offsets are kept
    # unscaled here and the scale is applied when the frame is drawn.
    base = np.array([home_foot["left_foot"][0] + HUMAN_OFFSET[0],
                     home_foot["left_foot"][1] + HUMAN_OFFSET[1], 0.0])
    disp_src = np.einsum("ij,lkj->lki", Rz, P - P[0:1, idx["l_foot"], :])

    # The positions go through Rz (the reference's own heading) and the
    # rotations through M (the heading AND the gravity frame). They are
    # different matrices on purpose: the positions have already been
    # brought into the gravity frame, and the rotations have not.
    rot_src = np.einsum("ir,ljrc->ljic", M, tpl_rots)
    quat_src = _quat(rot_src)

    # -- onto the reference's time base -----------------------------------
    # The reference is the duck's motion, stretched: the duck moves at the
    # duck's speed, so the human beside it plays the same stretch of the
    # clip, slowed by the same factor.
    src_t = np.arange(len(disp_src)) / float(info["fps_in"])
    t_src = np.asarray(t, dtype=float) / max(time_scale, 1e-9)
    j = np.clip(np.searchsorted(src_t, t_src) - 1, 0, max(len(src_t) - 2, 0))
    frac = np.clip((t_src - src_t[j]) / np.maximum(src_t[j + 1] - src_t[j], 1e-9), 0.0, 1.0)

    disp = ((1.0 - frac)[:, None, None] * disp_src[j]
            + frac[:, None, None] * disp_src[j + 1])
    quat = _slerp(quat_src[j], quat_src[j + 1], frac[:, None])
    return disp, quat, idx, r_ref, base


# ---------------------------------------------------------------- the viewer

class Viewer:
    """The viser scene: the human, the duck, the paths, the controls."""

    def __init__(self, clips: list[Clip], model: dict, duck: Duck,
                 scene_dir: Path, host: str, port: int, fps: float = 50.0):
        self.clips = clips
        self.model = model
        self.duck = duck
        self.scene_dir = scene_dir
        self.fps = fps
        self.server = viser.ViserServer(host=host, port=port, label="MicroDuck motions")
        self.server.gui.configure_theme(
            control_layout="collapsible", control_width="medium", dark_mode=False)

        # The floor: a grid, like Kimodo's. A light floor with a soft grid
        # reads the motion's SHADOW, and a shadow is the fastest way to see
        # that a foot is not touching the ground.
        self.server.scene.add_grid(
            "/floor", width=8.0, height=8.0, plane="xy",
            cell_color=(214, 214, 214), cell_thickness=1.0, cell_size=0.05,
            section_color=(168, 168, 168), section_thickness=1.0, section_size=0.25,
            infinite_grid=True, fade_distance=14.0, fade_strength=1.0,
            shadow_opacity=0.22, position=(0.0, 0.0, 0.0))

        self.server.initial_camera.position = (-0.14, -0.78, 0.36)
        self.server.initial_camera.look_at = (-0.14, 0.0, 0.12)
        self.server.initial_camera.fov = 45.0 * math.pi / 180.0

        self._build_duck()
        self._build_human()
        self._build_markers()

        self.path_handles = []
        self.trail_handles = []
        self.frame = 0
        self.playing = True
        self.show_human = True
        self.show_paths = True
        self.rate = 0.0
        self.readout = None
        self.dropdown = None
        self._moving_slider = False
        self._build_controls()
        self.set_clip(0)
        self._thread = threading.Thread(target=self._play_loop, daemon=True)
        self._thread.start()

    def _build_markers(self):
        """The four feet, as markers on the floor.

        The duck's markers change colour with the reference's contact
        schedule -- orange planted, blue swinging -- so the contact is
        legible without reading the trails. The human's markers are one
        colour: they say where the person put their feet, which is the
        thing the duck's markers are supposed to match.
        """
        scene = self.server.scene
        self.markers = {}
        for who, colour in (("human", HUMAN_TRAIL_COLOR), ("duck", SWING_COLOR)):
            for side, name in enumerate(("left", "right")):
                self.markers[(who, name)] = scene.add_icosphere(
                    f"/marker/{who}_{name}", radius=0.008, color=colour,
                    subdivisions=2, cast_shadow=False)

    # -- the duck ------------------------------------------------------------

    def _build_duck(self):
        """The duck's mesh, one piece per rigid body, posed by the reference."""
        scene = self.server.scene
        self.duck_handles = {}
        for bid, verts, faces in duck_geometry(self.scene_dir, self.duck):
            name = self.duck.model.body(bid).name or f"body{bid}"
            handle = scene.add_mesh_simple(
                f"/duck/{name}", vertices=verts, faces=faces,
                color=(226, 231, 240), cast_shadow=True, receive_shadow=True)
            self.duck_handles[bid] = handle
        # The names the site's scene uses, for the frame order.
        self.duck_body_names = [self.duck.model.body(i).name for i in range(self.duck.model.nbody)]

    # -- the human -----------------------------------------------------------

    def _build_human(self):
        """The human's mesh is built per clip.

        The mesh's REST POSE has to be rotated into the duck's frame and
        scaled by the reference's own length scale, and both of those are
        per-reference -- so the mesh is built when a clip is chosen, not
        here. The empty dict is the handle the rebuild replaces.
        """
        self.human_handles = {}

    def _make_human_mesh(self, length_scale: float) -> None:
        """(Re)build the human's mesh at a given scale.

        The mesh's REST POSE stays in the model's own frame: the browser's
        skinning works out where a vertex goes as

            bone_rotation * (vertex - rest_joint) + bone_position

        so the rest joints and the vertices have to agree about the frame
        they are in, and the BONE ROTATIONS are what carry the model into
        the duck's frame. Rotating the rest pose as well would put the
        rotation in twice.

        Only the scale is applied here: the rest offsets have to be in the
        same units as the bone positions, and the bone positions are in the
        duck's frame, scaled.
        """
        model = self.model
        scene = self.server.scene
        for handle in self.human_handles.values():
            handle.remove()
        self.human_handles = {}

        verts = model["v_template"] * length_scale
        bind = model["j_template"] * length_scale
        wxyzs = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(bind), 1))
        handle = scene.add_mesh_skinned(
            "/human/body",
            vertices=verts.astype(np.float32),
            faces=model["faces"].astype(np.uint32),
            bone_wxyzs=wxyzs,
            bone_positions=bind,
            skin_weights=dense_skin_weights(model),
            color=HUMAN_COLOR,
        )
        self.human_handles["body"] = handle
        self.human_bones = handle.bones

    # -- the paths -----------------------------------------------------------

    def _build_paths(self):
        """The trajectories and the foot paths, on the floor.

        The human's root path is what the person did; the duck's is what the
        duck was asked to do. They are the same motion at two scales, so
        they should have the same SHAPE -- and when they do not, the
        retarget dropped something.

        The foot paths are coloured by CONTACT: orange where the foot is
        planted, blue where it is swinging. That is the reference's own
        schedule, so a foot that skates -- slides along the floor while
        it is supposed to be planted -- shows up as a stretch of orange
        that is not going anywhere.

        Only the CURRENT clip's paths are drawn: they depend on the scale
        the human is drawn at, so they are rebuilt when that changes.
        """
        scene = self.server.scene
        for handle in list(self.path_handles) + list(self.trail_handles):
            handle.remove()
        self.path_handles = []
        self.trail_handles = []
        clip = self.clip

        self.path_handles = [
            scene.add_line_segments(
                "/path/human", points=_flat(clip.human_root),
                colors=TRAJECTORY_COLOR, line_width=3.0),
            scene.add_line_segments(
                "/path/duck", points=_flat(clip.duck_root),
                colors=(70, 140, 220), line_width=3.0),
        ]

        # The human's feet, in one colour: this is what the person did.
        for side, name in enumerate(("left", "right")):
            pts = _flat(clip.human_feet[:, side, :])
            cols = np.tile(np.array(HUMAN_TRAIL_COLOR, dtype=np.uint8),
                           (len(pts), 2, 1))
            self.trail_handles.append(scene.add_line_segments(
                f"/trail/human_{name}", points=pts, colors=cols, line_width=4.0))

        # The duck's feet, coloured by the reference's contact schedule.
        for side, name in enumerate(("left", "right")):
            pts = _flat(clip.duck_feet[:, side, :])
            contact = clip.contacts[:, side]
            cols = np.zeros((len(pts), 2, 3), dtype=np.uint8)
            for i in range(len(pts)):
                c = PLANTED_COLOR if contact[min(i, len(contact) - 1)] > 0.5 else SWING_COLOR
                cols[i, 0] = cols[i, 1] = c
            self.trail_handles.append(scene.add_line_segments(
                f"/trail/duck_{name}", points=pts, colors=cols, line_width=5.0))

    # -- the controls --------------------------------------------------------

    def _build_controls(self):
        gui = self.server.gui
        with gui.add_folder("动作"):
            self.dropdown = gui.add_dropdown(
                "动作", options=[c.slug for c in self.clips],
                initial_value=self.clips[0].slug)
            self.dropdown.on_update(self._on_motion)
            gui.add_markdown(f"**{len(self.clips)}** 条动作")
        with gui.add_folder("播放"):
            self.play_button = gui.add_button("播放 / 暂停")
            self.play_button.on_click(self._on_play)
            self.slider = gui.add_slider("帧", min=0, max=self.clips[0].frames - 1,
                                         step=1, initial_value=0)
            self.slider.on_update(self._on_slider)
            self.speed = gui.add_slider("速度", min=0.1, max=2.0, step=0.1,
                                        initial_value=1.0)
        with gui.add_folder("显示"):
            gui.add_checkbox("人", initial_value=True).on_update(self._on_human)
            gui.add_checkbox("轨迹", initial_value=True).on_update(self._on_paths)
            self.scale_dropdown = gui.add_dropdown(
                "人缩放", options=["与鸭同比例", "跟随参考"],
                initial_value="与鸭同比例")
            self.scale_dropdown.on_update(self._on_scale)
        self.readout = gui.add_markdown("")

    def _on_play(self, _event=None):
        self.playing = not self.playing

    def _on_slider(self, _event=None):
        if getattr(self, "_moving_slider", False):
            return
        self.playing = False
        self.set_frame(int(self.slider.value))

    def _on_motion(self, event=None):
        if event is not None:
            slug = event.target.value
        else:
            slug = self.clips[self.index].slug
        i = next((k for k, c in enumerate(self.clips) if c.slug == slug), 0)
        self.set_clip(i)

    def _on_human(self, event=None):
        on = bool(event.target.value) if event else True
        self.show_human = on
        for handle in self.human_handles.values():
            handle.visible = on

    def _on_scale(self, event=None):
        """Draw the human at the duck's size, or at the reference's.

        The two are the same motion either way -- the scale changes how
        BIG the human is drawn, not what the motion is. At the duck's
        size the two can be read pose against pose; at the reference's
        own scale the human's feet land exactly where the duck's feet
        land, which is the proof that they are one motion, but the human
        is then as small as the duck's (capped) step.
        """
        mode = event.target.value if event else "与鸭同比例"
        self.clip.scale = (self.clip.length_scale if mode == "跟随参考"
                           else DUCK_LEG_RATIO)
        self._make_human_mesh(self.clip.scale)
        self._build_paths()
        self._on_paths()
        self.set_frame(self.frame)

    def _on_paths(self, event=None):
        on = bool(event.target.value) if event else True
        self.show_paths = on
        for handle in list(self.path_handles) + list(self.trail_handles):
            handle.visible = on

    def _play_loop(self):
        """Advance the frame while playing.

        The frame rate is the reference's own -- the motion is already
        slowed to the duck's speed, so playing it back at 50 Hz is playing
        it back at the speed the duck is asked to move.

        The clock is the WALL clock, not a sleep: the motion advances by
        the time that has passed, so it plays at the right SPEED even if
        the server cannot put out a frame every 20 ms. A motion judged on
        a playback that runs 40% fast is a motion judged wrong.

        The achieved rate is measured and shown, because it is the one
        thing that says whether the playback can be trusted.
        """
        deadline = time.monotonic()
        window = time.monotonic()
        count = 0
        cost = 0.0
        while True:
            now = time.monotonic()
            if now < deadline:
                time.sleep(deadline - now)
                continue
            # How much time has passed since the last frame was emitted.
            # The frame advances by that, so the motion plays at the right
            # SPEED even if the server cannot put out a frame every 20 ms.
            elapsed = now - deadline
            deadline += 1.0 / self.fps
            if deadline < now:
                deadline = now + 1.0 / self.fps
            if self.playing:
                speed = float(self.speed.value) if self.speed is not None else 1.0
                t0 = time.monotonic()
                self.set_frame(self.frame + max(1, int(round(elapsed * self.fps * speed))))
                cost += time.monotonic() - t0
                count += 1
            now = time.monotonic()
            if now - window >= 1.0:
                rate = count / (now - window)
                self.rate = rate
                self.cost = cost / max(count, 1)
                if self.readout is not None:
                    self.readout.content = (
                        f"播放 **{rate:.0f} / {self.fps:.0f} fps** · "
                        f"服务端 **{self.cost * 1000:.1f} ms/帧**\n\n"
                        f"人缩放 **{self.clip.scale:.4f}** · "
                        f"参考缩放 **{self.clip.length_scale:.4f}** · "
                        f"时间 **{self.clip.time_scale:.2f}x**\n\n"
                        f"帧 **{self.frame + 1} / {self.clip.frames}**")
                count = 0
                cost = 0.0
                window = now

    # -- the clip and the frame ----------------------------------------------

    def set_clip(self, index: int):
        """Show a different motion."""
        self.index = index
        self.clip = self.clips[index]
        # The human's mesh is rebuilt at the scale the human is drawn at:
        # the rest offsets and the bone positions have to agree about the
        # units.
        self._make_human_mesh(self.clip.scale)
        self._build_paths()
        self._moving_slider = True
        try:
            self.slider.max = self.clip.frames - 1
            self.slider.value = 0
            if self.dropdown is not None:
                self.dropdown.value = self.clip.slug
        finally:
            self._moving_slider = False
        self.set_frame(0)
        self._on_paths()

    def set_frame(self, frame: int):
        """Put the scene at one frame."""
        clip = self.clip
        self.frame = int(frame) % clip.frames
        f = self.frame

        # The duck: every body to its posed transform.
        poses = clip.duck_bodies[f]
        for bid, handle in self.duck_handles.items():
            handle.position = poses[bid, 0:3]
            handle.wxyz = poses[bid, 3:7]

        # The human: the bones, skinned in the browser.
        quat = clip.bones_quat[f]
        pos = clip.human_positions()[f]
        for i, bone in enumerate(self.human_bones):
            bone.wxyz = quat[i]
            bone.position = pos[i]

        # The feet, as markers on the floor. The duck's markers carry the
        # reference's contact colour; the human's carry the human's own
        # position, so the two can be read against each other.
        idx = clip.joint_index
        for side, name in enumerate(("left", "right")):
            self.markers[("human", name)].position = pos[idx[f"l_foot" if side == 0 else "r_foot"], 0:3]
            self.markers[("duck", name)].position = (
                clip.duck_feet[f, side, 0], clip.duck_feet[f, side, 1], 0.004)
            self.markers[("duck", name)].color = (
                PLANTED_COLOR if clip.contacts[f, side] > 0.5 else SWING_COLOR)

        # The slider is only moved if it is not already there: setting it
        # would fire its own update handler, and that handler STOPS the
        # playback -- which would stop the playback on the very first
        # frame.
        if self.slider is not None and int(self.slider.value) != self.frame:
            self._moving_slider = True
            try:
                self.slider.value = self.frame
            finally:
                self._moving_slider = False


def _flat(xy: np.ndarray) -> np.ndarray:
    """A planar path -> the (N-1, 2, 3) segment list viser's lines want."""
    out = np.zeros((max(len(xy) - 1, 0), 2, 3))
    if len(xy) > 1:
        out[:, 0, :2] = xy[:-1]
        out[:, 1, :2] = xy[1:]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", required=True, nargs="+", type=Path,
                    help="the batch directories (one sub-directory per motion)")
    ap.add_argument("--xml", type=Path, default=XML_DEFAULT)
    ap.add_argument("--scene", type=Path, default=SCENE_DEFAULT)
    ap.add_argument("--wooden-model", type=Path, default=WOODEN_DEFAULT)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--clip", default=None,
                    help="the motion to open (default: the first one)")
    args = ap.parse_args(argv)

    if not args.wooden_model.exists():
        print(f"no wooden body model at {args.wooden_model}", file=sys.stderr)
        return 1
    model = load_model(args.wooden_model)
    duck = Duck(args.xml)

    dirs = []
    by_name = {}
    for batch in args.batch:
        for p in sorted(batch.iterdir()):
            if not (p / f"{p.name}.csv").exists():
                continue
            if not (p / f"{p.name}.npz").exists():
                continue
            if not (p / f"{p.name}.info.json").exists():
                continue
            # A LATER batch wins a name: the batches are generations of the
            # same motions, and the later one is the one with the hands
            # bound.
            by_name[p.name] = p
    dirs = [by_name[k] for k in sorted(by_name)]
    if not dirs:
        print(f"no motions under {args.batch}", file=sys.stderr)
        return 1

    clips = []
    for d in dirs:
        try:
            clips.append(Clip(d, model, duck))
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {d.name}: {exc}", file=sys.stderr)
    if not clips:
        print("no usable motions", file=sys.stderr)
        return 1
    print(f"{len(clips)} motions")

    viewer = Viewer(clips, model, duck, args.scene, args.host, args.port)
    if args.clip:
        i = next((k for k, c in enumerate(clips) if c.slug == args.clip), None)
        if i is None:
            print(f"no motion named {args.clip}", file=sys.stderr)
            return 1
        viewer.set_clip(i)
        # A quarter of the way in, so the motion opens on a pose and not on
        # the clip's first frame.
        viewer.set_frame(clips[i].frames // 4)
    print(f"open http://{args.host}:{args.port}/")
    try:
        viewer.server.sleep_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
