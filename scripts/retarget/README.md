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
├── test_retarget.py         ground-truth test: trunk / head / height
├── test_retarget_full.py    ground-truth test: contacts, step travel, timing
└── test_bvh.py              BVH forward kinematics, value by value
```

## Quick start

```bash
# the tests need no dataset -- they build a synthetic human with known truth
uv run python scripts/retarget/test_retarget.py
uv run python scripts/retarget/test_retarget_full.py
uv run python scripts/retarget/test_bvh.py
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
