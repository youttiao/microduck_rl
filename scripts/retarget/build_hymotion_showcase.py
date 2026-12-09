"""Build the motion showcase for HY-Motion clips: the human and the duck,
side by side, playing the SAME motion.

The CMU builder (`build_motion_showcase.py`) does this for mocap clips read
from CMU's own ASF/AMC files. This one does it for the clips HY-Motion
generates: the source is an npz with SMPL-H's 22 body joints, and the
reference is the Tremendous CSV the retargeter made of it.

What it writes is the same set of files the website's 3D viewer reads:

    scene-hymotion.json   the scene: the duck's bodies + the human's bones
    scene-hymotion.bin    the meshes
    <slug>.json           one motion's body poses, frame by frame
    <slug>.bin            the poses themselves
    <slug>.camera.bin     where the camera looked, frame by frame
    <slug>.svg            the poster: the human's motion as a stick figure
    motions-hymotion.json the manifest

The human and the duck are ONE motion twice: the human is drawn at the
retargeting's own length scale, so its feet land exactly where the duck's
feet land, and the human plays the same stretch of the source clip on the
duck's (slowed) time base. That correspondence is the whole point of the
page -- it is what lets a visitor see the retargeting instead of taking it
on faith.

Why a SEPARATE scene from the CMU ones
---------------------------------------
The human's bones come from the source skeleton, and the two sources do not
share one: CMU has 30 bones with fingers and a thumb, SMPL-H has 21 and no
fingers at all. A scene is a fixed list of bodies and a pose buffer fills
the first N of them, so the two families cannot share one scene without one
of them drawing a pile of boxes at the origin. The website's viewer already
hides the bodies a clip does not use, so a clip's own scene is enough.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# The Chinese one-liner for each clip, because the site is in Chinese and
# HY-Motion's prompts are not.
BLURBS = json.loads((HERE / "hymotion_blurbs.json").read_text(encoding="utf-8"))

from build_motion_showcase import (  # noqa: E402
    CAM_DISTANCE, CAM_FORWARD, CAM_FOVY, CAM_LOOKAT_Z, DEFAULT_XML,
    HUMAN_OFFSET, Duck, _align_quat, _box_mesh, _read_header, _zyx,
)
from retarget_human import (  # noqa: E402
    _frames, _moving_median, gravity_frame, resolve_joints, zyx_euler,
)
from smplh_joints import JOINTS as SMPLH_JOINTS  # noqa: E402

# The human is shown at the DUCK's own scale: the same fraction of its own
# size that the duck is of the human's. The retargeting scales the human's
# path by exactly this factor, so the human drawn at this scale walks the
# same distance as the duck -- and, because the reference's foot targets are
# the human's own foot positions times the same factor, the human's feet land
# where the duck's feet land. The pair is the same motion twice.
#
# The value is the retargeting's own duck-leg / human-leg ratio, which is
# what the CMU builder uses too.
HUMAN_SCALE = 0.13765
# The human stands BEHIND the duck, far enough that the two do not overlap.
# The duck walks towards +x and the camera looks along +y, so this is to the
# LEFT on screen.
HUMAN_OFFSET = (-0.36, 0.0)

# The human's bones, as the SEGMENTS between two SMPL-H joints.
#
# SMPL-H's 22 body joints: pelvis, both hips, three spines, both knees,
# both ankles, both feet (which are TOES -- there is no separate ankle-toe
# chain), the neck, both collars, the head, both shoulders, both elbows and
# both wrists. There are no fingers and no thumb, so this tree has 21 bones
# against CMU's 30.
SEGMENTS = (
    ("pelvis", "left_hip"), ("left_hip", "left_knee"),
    ("left_knee", "l_ankle"), ("l_ankle", "l_toe"),
    ("pelvis", "right_hip"), ("right_hip", "right_knee"),
    ("right_knee", "r_ankle"), ("r_ankle", "r_toe"),
    ("pelvis", "spine1"), ("spine1", "spine2"), ("spine2", "spine3"),
    ("spine3", "neck"), ("neck", "head"),
    ("spine3", "left_collar"), ("left_collar", "left_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("spine3", "right_collar"), ("right_collar", "right_shoulder"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
)

# The width of each bone, in metres at the human's display scale (the human
# stands about 20 cm tall there). Keyed by the joint the segment points AT.
# The cross-section is square, so the roll of a bone about its own axis does
# not show -- which is what lets the bones be aimed by their position alone.
BONE_WIDTH = {
    "head": 0.0115, "neck": 0.0045,
    "spine3": 0.0076, "spine2": 0.0070, "spine1": 0.0064,
    "left_collar": 0.0038, "right_collar": 0.0038,
    "left_shoulder": 0.0040, "right_shoulder": 0.0040,
    "left_elbow": 0.0033, "right_elbow": 0.0033,
    "left_wrist": 0.0028, "right_wrist": 0.0028,
    "left_hip": 0.0058, "right_hip": 0.0058,
    "left_knee": 0.0064, "right_knee": 0.0064,
    "l_ankle": 0.0046, "r_ankle": 0.0046,
    "l_toe": 0.0030, "r_toe": 0.0030,
}
BONE_WIDTH_DEFAULT = 0.0036


def build_human_scene():
    """The human's bodies, geoms and meshes, in the scene's flat-buffer format.

    One body per bone SEGMENT, and each body's mesh is a UNIT box along the
    body's own +X: the segment's real length differs between clips, and the
    scene is shared by every clip, so the length cannot live in the mesh. It
    lives in the clip's own pose instead, as the body's X scale -- so the
    box stretches from the joint it starts at to the joint it ends at.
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


def _human_motion(pos, names, src_t, times, time_scale, length_scale,
                  home_left_foot, fps):
    """The human's bone poses on the duck's time base.

    The source clip is cut to the SAME window the reference was cut to, and
    the time is stretched by the same factor, so the two play together: the
    human is doing exactly the motion the duck was asked to copy, slowed down
    to the speed the duck has to move at.

    The positions are put in the SAME frame the retargeting used -- the one
    built from the body's own up direction -- because that is the frame the
    duck's reference was measured in. A mocap file's own axes mean nothing
    (SMPL-H's are y-up), so drawing the human in the file's axes would show
    a person lying on their side next to a duck standing up.

    The scale is the retargeting's OWN length scale, and the heading is the
    reference's own start heading. That is what makes the pair one motion
    twice: the reference's foot targets are the human's foot positions times
    that scale, turned by that heading -- so the human's feet land exactly
    where the duck's feet land, and the human's pelvis follows the duck's
    root.
    """
    idx = resolve_joints(names)
    posw = pos
    r_t, _ = _frames(posw, idx, want_ears=False)
    r_ref = gravity_frame(r_t)
    _, _, yaw = zyx_euler(np.einsum("ij,njk->nik", r_ref.T, r_t))
    yaw0 = float(yaw[0])

    # The body's own shape, in the reference frame: the pelvis's start at the
    # origin, so the pose is not flattened.
    pelvis_i = names.index("pelvis")
    P = (posw - posw[0:1, pelvis_i, :]) @ r_ref
    # The lowest the feet ever get is the ground.
    feet = [names.index(n) for n in ("l_ankle", "r_ankle", "l_toe", "r_toe")
             if n in names]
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
    lfoot_i = names.index("l_ankle")
    origin = np.array([
        home_left_foot[0] + HUMAN_OFFSET[0] - W[0, lfoot_i, 0],
        home_left_foot[1] + HUMAN_OFFSET[1] - W[0, lfoot_i, 1],
        0.0,
    ])

    # The human plays the SAME stretch of the clip the reference came from,
    # on the duck's (slowed) time base.
    t_win = src_t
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", required=True, type=Path,
                    help="the batch directory (one sub-directory per motion)")
    ap.add_argument("--out", required=True, type=Path,
                    help="where to write the scene, the poses and the manifest")
    ap.add_argument("--scene", required=True, type=Path,
                    help="the platform's replay directory (scene-walk.json + .bin)")
    ap.add_argument("--xml", type=Path, default=Path(DEFAULT_XML))
    ap.add_argument("--name", default="motions-hymotion.json",
                    help="the manifest's file name")
    ap.add_argument("--merge", action="store_true",
                    help="merge into an existing manifest instead of replacing it "
                         "(the site's library is one manifest for every family)")
    args = ap.parse_args(argv)

    scene_doc = json.loads((args.scene / "scene-walk.json").read_text(encoding="utf-8"))
    scene_bin = (args.scene / "scene-walk.bin").read_bytes()
    vb = scene_doc["vertexBytes"]
    fb = scene_doc["faceBytes"]
    old_verts = np.frombuffer(scene_bin[:vb], dtype=np.float32).reshape(-1, 3)
    old_faces = np.frombuffer(scene_bin[vb:vb + fb], dtype=np.uint16).reshape(-1, 3)
    old_vertex_count = len(old_verts)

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
    merged["meshFile"] = "scene-hymotion.bin"
    merged["vertexBytes"] = vb + len(h_verts) * 12
    merged["faceBytes"] = fb + len(h_faces) * 6
    merged["vertexCount"] = old_vertex_count + len(h_verts)
    merged["faceCount"] = len(old_faces) + len(h_faces)
    merged["humanScale"] = HUMAN_SCALE
    merged["humanBodies"] = len(h_bodies)
    merged["humanOffset"] = list(HUMAN_OFFSET)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scene-hymotion.bin").write_bytes(
        old_verts.tobytes() + h_verts.astype(np.float32).tobytes()
        + old_faces.tobytes() + h_faces.astype(np.uint16).tobytes())
    (args.out / "scene-hymotion.json").write_text(
        json.dumps(merged, indent=1, ensure_ascii=False), encoding="utf-8")

    duck = Duck(args.xml)
    entries = []
    for d in sorted(p for p in args.batch.iterdir() if p.is_dir()):
        slug = d.name
        csv_path = d / f"{slug}.csv"
        npy_path = d / f"{slug}.npy"
        json_path = d / f"{slug}.joints.json"
        if not (csv_path.exists() and npy_path.exists() and json_path.exists()):
            print(f"  skip {slug}: missing csv / npy / joints.json", file=sys.stderr)
            continue

        a = np.loadtxt(csv_path, delimiter=",", comments="#")
        if a.shape[1] < 29:
            print(f"  skip {slug}: no step channels", file=sys.stderr)
            continue
        t = a[:, 0]
        ref = a[:, 1:9]
        steps = a[:, 17:17 + 12]
        header = _read_header(csv_path)

        pos = np.load(npy_path)
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        names = list(meta["joint_names"])
        fps = float(meta.get("fps", 30.0))
        src_t = np.arange(len(pos)) / fps

        # The prompt the motion was generated from. HY-Motion writes it into
        # the npz, so the card can say what the human was asked to do --
        # which is the only thing that tells two clips apart by name. The
        # Chinese one-liner comes from the translation map, because the site
        # is in Chinese and the prompt is not.
        blurb = ""
        with np.load(d / f"{slug}.npz", allow_pickle=True) as z:
            if "text" in z:
                blurb = str(z["text"]).strip()
        blurb = BLURBS.get(slug, blurb)

        time_scale = float(header.get("time_scale", 1.0))
        length_scale = float(header.get("length_scale", HUMAN_SCALE))

        human, joints = _human_motion(
            pos, names, src_t, t, time_scale, length_scale,
            duck.home_foot["left_foot"], fps)

        duck_poses = duck.poses(ref, steps, duck.home_foot)
        frames = duck_poses.shape[0]
        # The pose buffer carries a scale per body: the duck's own bodies do
        # not need one (1), but the human's bones do -- each bone's box is a
        # unit long and is stretched to the bone's real length, which differs
        # from clip to clip and so cannot live in the shared scene.
        duck_poses = np.concatenate(
            [duck_poses, np.ones((frames, duck_poses.shape[1], 1))], axis=2)
        poses = np.concatenate([duck_poses, human], axis=1)
        buf = poses.astype(np.float32)
        (args.out / f"{slug}.bin").write_bytes(buf.tobytes())
        # The camera follows the MIDDLE of the pair, so the human does not
        # walk out of the frame while the duck stays in it.
        duck_trunk = duck_poses[:, 1, 0:3]
        mid = 0.5 * (duck_trunk + joints[:, names.index("pelvis"), 0:3])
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
            "hasHuman": True,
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

        entry = {
            "slug": slug,
            "name": slug,
            "blurb": blurb,
            "source": "HY-Motion 1.0（Tencent Hunyuan）",
            "clip": None,
            "duration_s": doc["duration_s"],
            "hasHuman": True,
            "lengthScale": length_scale,
            "timeScale": time_scale,
            "scene": "scene-hymotion.json",
            "sceneFile": "scene-hymotion.json",
            "kind": "ai",
        }
        poster = _poster_svg(
            [{n: joints[f, i] for i, n in enumerate(names)} for f in range(len(joints))])
        if poster:
            (args.out / f"{slug}.svg").write_text(poster, encoding="utf-8")
            entry["poster"] = f"{slug}.svg"
        entries.append(entry)
        print(f"  {slug}: {frames} frames, {poses.shape[1]} bodies + human")

    manifest_path = args.out / args.name
    if args.merge and manifest_path.exists():
        # The site's library is ONE manifest with every family's motions in
        # it, so the generated clips are MERGED into it: an entry with the
        # same slug is replaced, the rest are kept. The two families need
        # different scenes (the human's skeleton differs), but they share
        # the folder and the vote count.
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = {}
        merged = [m for m in (existing.get("motions") or [])
                  if m.get("slug") not in {e["slug"] for e in entries}]
        merged.extend(entries)
        merged.sort(key=lambda m: m.get("slug") or "")
        entries = merged
        print(f"merged into {manifest_path} ({len(entries)} motions)")

    manifest_path.write_text(
        json.dumps({"motions": entries}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(entries)} motions to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
