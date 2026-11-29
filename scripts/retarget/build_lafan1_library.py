"""Retarget the LAFAN1 clips into the duck's Tremendous format.

The output goes to the DATA directory, not into the git repo, on purpose:
LAFAN1 is CC BY-NC-ND 4.0 -- "no derivatives" means a retargeted motion is
a modified material that may not be distributed. The CSVs are useful for
local training (copy them into the env's motion_data/ directory), but they
must never be committed to a public repository.

The TOOLCHAIN (this repository's tools/) is original work and is published
normally; the derived data is not.

    python build_lafan1_library.py [--out DIR] [--auto-window SECONDS]

For each clip it writes one CSV and prints the StepMotion lines to paste
into src/mjlab_microduck/tasks/expressive_motions.py.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "tools" if (HERE.parent / "tools").is_dir() else HERE
sys.path.insert(0, str(TOOLS))

from duck_head_ik import DuckHeadIK  # noqa: E402
from retarget_human import load_joints, retarget, write_csv  # noqa: E402

# The repo this tool lives in: <repo>/scripts/retarget/ -> <repo>. Falls back
# to the current directory when the tool sits in a standalone tools/ folder.
REPO = HERE.parent.parent if (HERE.parent.parent / "src").is_dir() else Path.cwd()
_XML_REL = Path("src/mjlab_microduck/robot/microduck/robot_groundcontact.xml")


def _find_xml() -> Path | None:
    """The duck's MJCF, found relative to the tool or to the working directory.

    The tool lives in two places: inside a training checkout
    (<repo>/scripts/retarget/) and in the standalone workspace repo, whose
    bootstrap lays the training checkout out next to it (<root>/repos/...).
    """
    roots = [REPO, Path.cwd(), HERE.parent, HERE, HERE.parent.parent.parent]
    env_root = os.environ.get("DUCK_ROOT")
    if env_root:
        roots.append(Path(env_root) / "repos" / "microduck_rl")
    for base in roots:
        if not base:
            continue
        for cand in (base / _XML_REL,
                     base / "repos" / "microduck_rl" / _XML_REL):
            if cand.exists():
                return cand
    return None


DEFAULT_XML = _find_xml()
DEFAULT_SRC = Path("D:/duck/data/lafan1_basic")
DEFAULT_OUT = Path("D:/duck/data/retargeted/lafan1")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC,
                    help="the directory of LAFAN1 .bvh files (the clips you "
                         "picked out of the 77)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT,
                    help="where to write the retargeted CSVs (keep this OUTSIDE "
                         "any git repo: LAFAN1 is CC BY-NC-ND)")
    ap.add_argument("--xml", type=Path, default=DEFAULT_XML,
                    help="the duck's MJCF, for the head IK")
    ap.add_argument("--auto-window", type=float, default=10.0)
    ap.add_argument("--max-clearance", type=float, default=0.025)
    args = ap.parse_args(argv)
    if args.xml is None:
        print("cannot find the duck's MJCF; pass --xml "
              "<repo>/src/mjlab_microduck/robot/microduck/robot_groundcontact.xml",
              file=sys.stderr)
        return 1

    sources = sorted(args.src.glob("*.bvh"))
    if not sources:
        print(f"no .bvh under {args.src}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    ik = DuckHeadIK(args.xml)

    entries = []
    for src in sources:
        name = src.stem
        joints, fps, names, rot = load_joints(src)
        t, vals, info, _q, steps = retarget(
            joints, names, fps, ik,
            full_body=True,
            auto_window=args.auto_window,
            max_clearance=args.max_clearance,
            rotations=rot[0] if rot else None,
            rot_names=rot[1] if rot else None,
        )
        csv_name = f"{name}.csv"
        write_csv(args.out / csv_name, t, vals, name, info, steps)
        res = info["head_ik_residual_deg"]
        s = info["steps"]
        flag = "" if res["frames_over_5deg"] == 0 else "   <-- head unreachable in some frames"
        print(f"  {name:24s} {info['duration_s']:6.2f}s  {info['frames_out']:4d} frames  "
              f"head err {res['mean']:.3f}/{res['max']:.2f} deg{flag}")
        print(f"       len x{s['length_scale']}  time x{s['time_scale']}  "
              f"step {s['duck_total_foot_travel_m']}m  clear {s['duck_max_clearance_mm']}mm  "
              f"planted l{s['left_planted_frac']} r{s['right_planted_frac']}")
        entries.append((name, csv_name, info))

    print("\n--- paste into src/mjlab_microduck/tasks/expressive_motions.py ---")
    print("from .expressive_motions import STEP_MOTIONS as _EXPRESSIVE_STEP_MOTIONS")
    print()
    for name, csv_name, info in entries:
        print(f'    "{name}": StepMotion("{name}", {info["duration_s"]:.2f}, "{csv_name}", '
              f'note="retargeted from LAFAN1 (CC BY-NC-ND: do not redistribute)"),')
    print()
    print(f"CSVs written to {args.out}")
    print("to train locally, copy them into the env's motion_data/ directory:")
    print(f"    cp {args.out}/*.csv "
          "D:/duck/repos/microduck_rl/src/mjlab_microduck/tasks/motion_data/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
