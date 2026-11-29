"""Build a MicroDuck motion library from CMU's ASF/AMC mocap.

CMU's Graphics Lab Motion Capture Database says it plainly: "This dataset
of motions is free for all uses." So unlike LAFAN1 (CC BY-NC-ND), the
retargeted CSVs built here CAN be redistributed -- which makes CMU the
library to publish.

    python build_cmu_library.py --src D:/duck/data/cmu_raw \
        --out D:/duck/data/retargeted/cmu

Each .asf/.amc pair in the source directory becomes one Tremendous CSV, and
the script prints the StepMotion lines to paste into
`src/mjlab_microduck/tasks/expressive_motions.py`.

The trial descriptions come from CMU's own search page; the codes are
subject-specific (trial 1 of subject 17 is "walk with anger", trial 1 of
subject 9 is "run"), so they are spelled out here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "tools" if (HERE.parent / "tools").is_dir() else HERE
sys.path.insert(0, str(TOOLS))

from asf_amc import (  # noqa: E402
    add_pelvis, canonical_index, detect_scale, forward_kinematics,
    load_amc, load_asf,
)
from duck_head_ik import DuckHeadIK  # noqa: E402
from retarget_human import retarget, write_csv  # noqa: E402

_XML_REL = Path("src/mjlab_microduck/robot/microduck/robot_groundcontact.xml")


def _find_xml() -> Path | None:
    roots = [HERE.parent.parent, Path.cwd(), HERE.parent, HERE,
             HERE.parent.parent.parent]
    for base in roots:
        if not base:
            continue
        for cand in (base / _XML_REL, base / "repos" / "microduck_rl" / _XML_REL):
            if cand.exists():
                return cand
    return None


# CMU's own trial descriptions, for the clips worth having on a 25 cm robot.
TRIALS = {
    "01_01": ("PlaygroundJump", "playground - forward jumps, turn around"),
    "05_01": ("Walk", "walk"),
    "05_02": ("DanceArms", "dance - expressive arms, pirouette"),
    "05_05": ("DanceHighKick", "dance - raised leg above hip-height"),
    "05_08": ("DanceRondDeJambe", "dance - rond de jambe in the air"),
    "09_01": ("Run", "run"),
    "09_02": ("Run", "run"),
    "09_05": ("Run", "run"),
    "09_08": ("Run", "run"),
    "17_01": ("AngryWalk", "walk with anger, frustration"),
    "17_02": ("AngryWalk", "walk with anger, frustration"),
    "17_05": ("Hobble", "walk/hobble"),
    "17_08": ("HeavyWalk", "muscular, heavyset person's walk"),
    "43_01": ("Walk", "walk"),
}


def load_motion(asf: Path, amc: Path, fps: float = 120.0):
    """An ASF/AMC pair -> (joint positions, joint rotations, joint names)."""
    skel = load_asf(asf)
    frames = load_amc(amc, skel)
    pos, rot, names = forward_kinematics(skel, frames, fps)
    pos, rot, names, _ = add_pelvis(pos, rot, names, canonical_index(names))
    pos = pos * detect_scale(pos, names)
    return pos, rot, names


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("D:/duck/data/cmu_raw"),
                    help="the directory of .asf / .amc pairs")
    ap.add_argument("--out", type=Path, default=Path("D:/duck/data/retargeted/cmu"))
    ap.add_argument("--xml", type=Path, default=_find_xml())
    ap.add_argument("--auto-window", type=float, default=10.0)
    ap.add_argument("--max-clearance", type=float, default=0.025)
    ap.add_argument("--fps", type=float, default=120.0)
    args = ap.parse_args(argv)
    if args.xml is None:
        print("cannot find the duck's MJCF; pass --xml " + str(_XML_REL), file=sys.stderr)
        return 1

    ik = DuckHeadIK(args.xml)
    args.out.mkdir(parents=True, exist_ok=True)

    pairs = sorted(args.src.glob("*.amc"))
    if not pairs:
        print(f"no .amc under {args.src}", file=sys.stderr)
        return 1

    entries = []
    for amc in pairs:
        key = amc.stem
        asf = args.src / f"{key[:2]}.asf"
        if not asf.exists():
            print(f"  SKIP {key}: no {asf.name}", file=sys.stderr)
            continue
        label, desc = TRIALS.get(key, (f"S{key[:2]}T{key[3:]}", "CMU mocap"))
        try:
            pos, rot, names = load_motion(asf, amc, args.fps)
            t, vals, info, _q, steps = retarget(
                pos, names, args.fps, ik,
                full_body=True,
                auto_window=args.auto_window,
                max_clearance=args.max_clearance,
                rotations=rot,
                rot_names=names,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"  SKIP {key}: {exc}", file=sys.stderr)
            continue

        # The trial code is part of the name: the codes are subject-specific
        # (trial 1 of subject 17 is "walk with anger", trial 1 of subject 9
        # is "run"), so two subjects can share a description.
        task = f"Cmu{key[:2]}T{key[3:]}{label}"
        csv_name = f"{task}.csv"
        write_csv(args.out / csv_name, t, vals, f"CMU {key}", info, steps)
        res = info["head_ik_residual_deg"]
        s = info["steps"]
        flag = "" if res["frames_over_5deg"] == 0 else "  <-- head unreachable in some frames"
        print(f"  {key}  {label:16s} {desc[:38]:38s} {info['duration_s']:6.2f}s  "
              f"head {res['mean']:.2f}/{res['max']:.1f} deg{flag}")
        print(f"       len x{s['length_scale']}  time x{s['time_scale']}  "
              f"clear {s['duck_max_clearance_mm']}mm  "
              f"planted l{s['left_planted_frac']} r{s['right_planted_frac']}  "
              f"root {s['duck_root_travel_mm']}mm")
        entries.append((task, csv_name, info))

    print()
    print("--- paste into src/mjlab_microduck/tasks/expressive_motions.py ---")
    print("from .expressive_motions import STEP_MOTIONS as _EXPRESSIVE_STEP_MOTIONS")
    print()
    for name, csv_name, info in entries:
        print(f'    "{name}": StepMotion("{name}", {info["duration_s"]:.2f}, "{csv_name}", '
              f'note="retargeted from CMU mocap (free for all uses)"),')
    print()
    print(f"CSVs written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
