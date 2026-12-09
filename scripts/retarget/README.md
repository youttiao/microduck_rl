# Retargeting human motions to the duck

Turn a human motion into the "Tremendous" reference channels this repo's
expressive / stepping envs track, so a policy can be trained to reproduce a
human action on the robot.

```
scripts/retarget/
├── retarget_human.py        human 3D joint positions -> the Tremendous CSV
├── duck_head_ik.py          head orientation -> the four neck joint angles,
│                            solved numerically against the real MJCF
├── bvh.py                   BVH reader: hierarchy + forward kinematics
├── asf_amc.py               CMU's ASF/AMC -> joint positions + rotations
├── make_motion_library.py   a directory of motions -> CSVs + task registrations
├── build_lafan1_library.py  the LAFAN1 clips -> a motion library (local only)
├── build_cmu_library.py     the CMU clips -> a motion library (publishable)
├── install_motions.py       copy the CSVs in and register the tasks (idempotent)
├── soma_to_motionlib.py     NVIDIA SOMA's CSV -> the same format
├── hymotion_to_motionlib.py Tencent HY-Motion's npz -> the same format
├── smplh_joints.py           SMPL-H's skeleton, and its names for the retargeter
├── test_retarget.py         ground-truth test: trunk / head / height
├── test_retarget_full.py    ground-truth test: contacts, step travel, timing
├── test_hymotion_convert.py ground-truth test: the HY-Motion converter
└── test_bvh.py              BVH forward kinematics, value by value
```

## Quick start

```bash
# the tests need no dataset -- they build a synthetic human with known truth
uv run python scripts/retarget/test_retarget.py
uv run python scripts/retarget/test_retarget_full.py
uv run python scripts/retarget/test_bvh.py
uv run python scripts/retarget/test_hymotion_convert.py
```

```bash
# a directory of your own motions (.bvh / .npy / .npz / .json / .csv)
uv run python scripts/retarget/make_motion_library.py --src motions/ \
    --out src/mjlab_microduck/tasks/motion_data --full-body --register
```

`--register` adds the `DataMotion` / `StepMotion` entries to
`src/mjlab_microduck/tasks/expressive_motions.py`; afterwards
`uv run list-envs` shows `Mjlab-Expressive-<Name>-MicroDuck` and that task
can be trained.

## A real dataset: LAFAN1

LAFAN1 (Ubisoft) ships 77 BVH clips; the ones worth having are the walking,
running, jumping, pushing and falling ones.

```bash
git clone https://github.com/ubisoft/LAFAN1.git
cd LAFAN1 && git lfs install && git lfs pull     # ~333 MB
```

Then retarget them and install the result:

```bash
uv run python scripts/retarget/build_lafan1_library.py \
    --src /path/to/lafan1_basic --out /path/to/retargeted/lafan1
uv run python scripts/retarget/install_motions.py \
    --src /path/to/retargeted/lafan1 --repo .
uv run list-envs
```

### Licensing -- read this before publishing anything

LAFAN1 is **CC BY-NC-ND 4.0**. "NoDerivatives" means a retargeted motion is
*modified material* that may **not** be distributed. So:

* the **toolchain** (this folder) is fine to publish -- it is original code;
* using the retargeted CSVs **locally**, to train, is fine;
* the retargeted CSVs must **not** be committed to a public repository or
  uploaded to the Hub.

`.gitignore` already excludes `motion_data/*_subject*.csv` so a local
install cannot be committed by accident. The same applies to the AMASS
family (academic, non-commercial, no redistribution): retargeting does not
clear the licence. CMU's mocap and OpenCap (CC BY 4.0) are the clean
sources if the library has to be shared.

## A real dataset: CMU (publishable)

CMU's Graphics Lab Motion Capture Database says it plainly: *"This dataset
of motions is free for all uses."* So the CMU-derived motions in
`motion_data/Cmu*.csv` **can** be redistributed -- they are the library to
publish.

CMU stopped serving BVH, so the clips come as ASF/AMC and
`asf_amc.py` reads them directly into joint positions and joint rotations.
The ASF's `:units length 0.45` does **not** mean 0.45 m per unit (that would
make a femur five metres long); the scale is measured from the skeleton
instead, the same way the BVH reader does it.

```bash
mkdir -p cmu_raw && cd cmu_raw
for s in 01 05 09 17 43; do
  curl -O "http://mocap.cs.cmu.edu/subjects/$s/$s.asf"
done
for s in 01 05 09 17 43; do for t in 01 02 05 08; do
  curl -f -O "http://mocap.cs.cmu.edu/subjects/$s/${s}_${t}.amc" || rm -f ${s}_${t}.amc
done; done

uv run python scripts/retarget/build_cmu_library.py \
    --src cmu_raw --out ../retargeted/cmu
uv run python scripts/retarget/install_motions.py \
    --src ../retargeted/cmu --repo . \
    --note "retargeted from CMU Graphics Lab mocap (free for all uses)"
```

The trial codes are **subject-specific** (trial 1 of subject 17 is "walk
with anger", trial 1 of subject 9 is "run"), so the library names carry the
subject and the trial: `Cmu05T01Walk`, `Cmu09T02Run`, `Cmu17T05Hobble`.

## A generated dataset: HY-Motion (text-to-motion)

Tencent's [HY-Motion 1.0](https://github.com/Tencent-Hunyuan/HY-Motion-1.0)
writes a prompt's worth of motion as an npz: SMPL-H's 22 joints, 30 Hz.
`hymotion_to_motionlib.py` is the bridge from that npz to the same `.npy` +
`.joints.json` pair `make_motion_library.py` reads.

```bash
uv run python scripts/retarget/hymotion_to_motionlib.py \
    --input /path/to/motion.npz --out-dir motions/ --name Wave
uv run python scripts/retarget/make_motion_library.py --src motions/ \
    --out src/mjlab_microduck/tasks/motion_data --full-body --register
```

(`--no-transl` is the escape hatch for a file whose positions already carry
the root's translation; HY-Motion's own files do not.)

Two things about SMPL-H are not what a mocap skeleton looks like, and the
converter has to settle both:

* **the world position.** `keypoints3d` is the body model's LBS output, and
  that is the POSE: the root's translation is added to the vertices, not to
  the joints. The world positions are `keypoints3d + transl`, and reading
  `keypoints3d` alone leaves the body sunk below its own feet. (The file
  also carries 52 joints, not 22 -- the body model pads the rotations with
  identity for the 30 finger and face joints. Only the first 22 matter.)
* **the foot.** The retargeter reads a human's FOOT at the ankle (CMU's
  `LeftFoot` IS the ankle; the toe is a separate joint), but SMPL-H's foot
  joint is the toe -- and the retargeter tries `left_foot` before
  `left_ankle`, so SMPL-H's names unchanged would resolve the foot to the
  toe and drop the ankle. So the ankle keeps the ankle's name and becomes
  the foot, and SMPL-H's foot joint is offered as the toe marker.

The SMPL-H facts -- the joint order, the kinematic tree, the renaming --
live in `smplh_joints.py`, in one place. `smplh_joints.check_aliases()`
re-resolves the names through `retarget_human.JOINT_ALIASES` and fails if
they stopped matching, so an alias table that moves under the converter is
caught instead of silently reading the toe as the foot.

And one thing that is worth a lot: **the head's twist.** SMPL-H has no ears,
so the head's yaw and roll cannot be recovered from joint positions alone --
`retarget_human` falls back to the shoulder line and loses every head turn.
HY-Motion ships the rotations, so they are run through SMPL-H's kinematic
tree into world-space joint frames and handed over, and the head turn
survives.

The scale is measured from the skeleton itself -- the leg's two bones, which
do not change with the pose -- so a file that is not in metres is normalised
to a human the same way `asf_amc.py` does it.

**Licensing.** HY-Motion's weights are under Tencent's Hunyuan community
licence: not valid in the EU, the UK or South Korea, not for products over
1M MAU, and its outputs may not be used to train other AI models.
Retargeting does not clear that. CMU's mocap and OpenCap (CC BY 4.0) remain
the clean sources for anything that gets published.

So a generated motion is **local only**, like LAFAN1's: name it with the
`Hy` prefix (`HyWalk`, `HyWave`, ...) and `.gitignore` keeps the CSV out of
the repo.

```bash
uv run python scripts/retarget/hymotion_to_motionlib.py \
    --input /path/to/motion.npz --out-dir motions/ --name HyWave
```

## Watching a retarget: the local viewer

A retarget can be wrong in ways a number does not show: the duck steps
where the human did not, the feet skate, the head stops following. So the
retarget has to be WATCHED, next to the motion it came from.

`viser_motion.py` is that viewer. It is a
[viser](https://github.com/viser-studio/viser) server -- the same library
NVIDIA's Kimodo demo uses -- and it draws, side by side:

* **the human as a mesh.** HY-Motion ships its own rigged body (52 joints, a
  vertex template, skin weights) in the ComfyUI plugin's `assets/dump_wooden`.
  `wooden_body.py` reads it and poses it from the npz's own rotations, and
  the browser does the skinning: 52 bone poses cross the wire per frame
  instead of 24 000 vertices. A stick figure reads the joints; a body reads
  the pose.
* **the duck as its real mesh**, posed by the reference channels, with the
  legs solved for the foot targets the reference gives it.
* **the trajectories and the foot paths on the floor**, the duck's coloured
  by the reference's contact schedule -- orange planted, blue swinging. A
  foot that skates is a stretch of orange that is not going anywhere.
* **the human at the duck's size** (`人缩放: 与鸭同比例`, the default), so the
  two poses can be read against each other. The other setting
  (`跟随参考`) draws the human at the reference's own scale, where the
  human's feet land exactly where the duck's feet land -- which is the
  proof that they are one motion, but the human is then as small as the
  duck's (capped) step.

```bash
uv run python scripts/retarget/viser_motion.py \
    --batch ../tools/comfyui-hymotion/out/batch1 ../tools/comfyui-hymotion/out/batch2 \
    --clip HyHighMarch --port 8080
```

Then open http://127.0.0.1:8080/.

The correspondence is not a claim, it is a number: the human's ankle, put
through the viewer's transform, lands on the duck's foot target to within
**0.012 mm** across every clip in the batch. The transform is the
retargeting's own, in the same order -- the gravity frame from the body's
own up direction, the body on the ground, the travel through the lab
removed, the reference's own start heading, the reference's own length
scale -- so the two are the same motion twice rather than two motions that
look similar.

## What the retargeter does

* **trunk orientation** -> `roll`, `pitch`, `yaw` (ZYX Euler of `trunk_base`),
  measured in a gravity-aligned frame built from the BODY's own up
  direction, so the motion file's world axes do not matter (CMU's BVH is
  z-up, LAFAN1's is y-up);
* **trunk height** -> `dz`, scaled;
* **head** -> the four neck joints, solved against the real MJCF. The
  joints are geared in opposite directions (`neck_pitch` back, `head_pitch`
  chin down), so the orientation is composed numerically, not by a formula;
* **feet** -> horizontal displacement, swing clearance and a contact
  schedule, with the length scaled to the duck's 117 mm leg and the time
  scaled by Froude (1/sqrt(length)).

Length and time are scaled independently: a human stride is about an
eighth of the duck's, but at the human's tempo that would be a shuffle, so
the time scale goes as 1/sqrt(length) (~2.7-3.3x here).

The swing clearance is capped (25 mm by default): the duck's own recorded
motions lift a foot 16-18 mm, and the stepping reward taxes a lift past
50 mm, so a reference asking for more is one the policy can never earn.
