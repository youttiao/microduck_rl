#!/usr/bin/env python3
"""The recipe for a phase-driven policy the real daemon will actually play to the end.

A phase-driven policy (an expressive trick, a ground pick) is not run by the daemon from a
constant twist: the daemon generates the phase itself, writes `[cos 2*pi*phi, sin 2*pi*phi, 0]`
into the twist's first two slots, and hands the policy back at a fixed fraction of the cycle.

Three numbers decide whether that works, and they are not the ones a manifest carries:

1. **The window is `[0, 0.7)`.** `robotd-params`' `DEFAULT_GROUND_PICK_END_PHASE` is 0.7 and
   upstream's own rehearsal script (`scripts/infer_policy.py`) stops at `new_phase >= 0.7`.
   There is no config key for it: the daemon takes the official set's value, else 0.7.
   ⇒ **The move has to be over, and the duck standing, by phi = 0.7.**

2. **The period is the robot's, not the manifest's.** The community decoder parses
   `command.period_s` and then drops it before it reaches the controller. The daemon drives
   the phase at `[policy] ground_pick_period` from `robotd.toml` (else the official set's
   `period_s`, else 4.0 in walk mode). ⇒ **The user has to configure it.**

3. **The motion has to fill 70% of the phase.** The reference is sampled at
   `phi * motion.phase_period / dt`, so a CSV of duration T is used up at `phi = T / P`. For the
   move to finish exactly when the daemon hands back, the phase period is `P = T / 0.7`. The
   official set designs it this way: `alpha_ground_pick` has `period_s 4.0` and `duration_s 2.8`
   — a 2.8 s move inside a 4 s phase, exactly 70%.

   The training env has to use that same P, or the policy learns one phase-to-time mapping and
   meets another on the robot: the move plays at 70% of its speed and gets cut off at 70% of
   its content. `tasks/expressive_motions.py` derives it (`Motion.phase_period`), and the
   settle gate is rescaled with it (`Motion.settle_phase`), so nothing has to be set by hand.

So, for a motion of duration T:

    period            = T / 0.7        <- the phase period: the training env's command period
    ground_pick_period= T / 0.7        <- what the user puts in robotd.toml
    duration_s        = T               <- what the manifest says (0.7 * period)
    end_phase         = 0.7             <- what the daemon uses regardless
    settle_from       = 0.7 * the motion's own   <- the gate, rescaled with the phase

    python scripts/phase_recipe.py --task Mjlab-Expressive-Cmu43T01Walk-MicroDuck
    python scripts/phase_recipe.py --csv src/mjlab_microduck/tasks/motion_data/Cmu43T01Walk.csv
    python scripts/phase_recipe.py --all          # every task in TASKS.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

# The daemon's window. `robotd-params`' DEFAULT_GROUND_PICK_END_PHASE.
END_PHASE = 0.7

# The legs have to be home by the time the daemon hands back. The gate's width is
# `settle_ramp`, so the pull-back starts a little before the hand-back. These are what the
# DATA motions work out to (0.982 x 0.7 = 0.687, with a 0.01-wide gate); the env derives
# each motion's own pair from the phase, so nothing has to be set by hand.
SETTLE_FROM = 0.68
SETTLE_RAMP = 0.02

_REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Recipe:
    """Everything the numbers work out to."""

    name: str
    motion_duration_s: float
    """T: how long the motion itself lasts, from the CSV."""
    period_s: float
    """The training env's `motion.period` — the phase length."""
    ground_pick_period_s: float
    """What the user puts in `[policy] ground_pick_period` — the same number."""
    duration_s: float
    """`period_s * end_phase` — what the manifest's `duration_s` says."""
    settle_from: float | None = None
    """The motion's authored settle gate — a fraction of the CONTENT."""
    settle_ramp: float | None = None
    """The gate's width, as a fraction of the content."""
    source: str = ""

    @property
    def settle_phase(self) -> float | None:
        """Where the gate opens, in the phase convention the robot plays (φ of the cycle).

        The gate is rescaled with the phase: the content now fills the first 70% of the
        cycle, so a gate that opened at 0.98 of the content opens at 0.69 of the cycle —
        the same wall-clock moment, in the units the robot counts in.
        """
        return None if self.settle_from is None else END_PHASE * self.settle_from

    @property
    def settle_open_by(self) -> float | None:
        """When the gate is fully open. It has to be before the hand-back."""
        if self.settle_from is None:
            return None
        return END_PHASE * (self.settle_from + (self.settle_ramp or 0.0))

    @property
    def period_text(self) -> str:
        """The period, as the user should write it: six decimals, so it round-trips the
        training value to well under the precision the motion is timed to."""
        return f"{self.period_s:.6f}"

    def toml_snippet(self) -> str:
        return (
            "[policy]\n"
            "allow_community = true\n"
            f"ground_pick_period = {self.period_text}\n"
        )

    def manifest_fields(self) -> dict:
        return {
            "kind": "episodic",
            "duration_s": round(self.duration_s, 6),
            "slot": "ground_pick",
            "command": {
                "encoding": "phase",
                "period_s": round(self.period_s, 6),
                "end_phase": END_PHASE,
            },
        }

    def publish_command(self, repo: str, run_dir: str | None = None) -> str:
        source = f"--from-run-dir {run_dir} " if run_dir else ""
        return (
            f"uv run publish {source}--task {self.name} --repo {repo} "
            f"--encoding phase --period-s {self.period_text}"
        )


def csv_duration(path: Path) -> float:
    """The duration of a motion CSV: the last timestamp minus the first.

    The first column is `t` in seconds; comments start with `#`.
    """
    first: float | None = None
    last = 0.0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            stamp = float(line.split(",", 1)[0])
            if first is None:
                first = stamp
            last = stamp
    if first is None:
        raise ValueError(f"{path}: no rows")
    return last - first


def recipe_for_duration(name: str, duration_s: float, settle_from: float | None = None,
                        settle_ramp: float | None = None, source: str = "") -> Recipe:
    """The recipe for a motion of `duration_s` seconds."""
    period = duration_s / END_PHASE
    return Recipe(
        name=name,
        motion_duration_s=duration_s,
        period_s=period,
        ground_pick_period_s=period,
        duration_s=period * END_PHASE,
        settle_from=settle_from,
        settle_ramp=settle_ramp,
        source=source,
    )


def motion_for_task(task_id: str):
    """The motion a task tracks, or None. Reads the registry, so it needs the full install."""
    # The task id is <Name>[-Feet]-MicroDuck[-HD1910]: "-Feet" is the stepping
    # twin and "-HD1910" the twin on the other servo. BOTH name the SAME motion
    # -- the HD-1910 is a different actuator, not a different motion -- so the
    # servo suffix is dropped here and the motion is looked up by name.
    # It used to be dropped nowhere, and an HD-1910 task id matched nothing:
    # the recipe is what sizes the phase the publisher writes into the
    # manifest, so those tasks could not be published at all.
    match = re.fullmatch(r"Mjlab-Expressive-(.+?)(-Feet)?-MicroDuck(-HD1910)?", task_id)
    if not match:
        return None
    name = match.group(1)
    # The from-scratch twin of a motion ("Sassy-Scratch") tracks the SAME motion.
    for candidate in (name, name.removesuffix("-Scratch")):
        motion = _lookup_motion(candidate)
        if motion is not None:
            return motion
    return None


def _lookup_motion(name: str):
    """The motion a name refers to, or None."""
    from mjlab_microduck.tasks import expressive_motions as em

    # The stepping motions have their dashes removed in the task id.
    for key, motion in em.STEP_MOTIONS.items():
        if key.replace("-", "") == name:
            return motion
    for key, motion in em.DATA_MOTIONS_ALL.items():
        if key == name or key.replace("-", "") == name:
            return motion
    for key, motion in em.ALL_MOTIONS.items():
        if key == name or key.replace("-", "") == name:
            return motion
    return None


def recipe_for_task(task_id: str) -> Recipe | None:
    """The recipe for a task, from the motion it tracks.

    Both kinds of motion scale the same way, which is why one recipe covers them: the data
    motions sample their CSV at `phi * motion.period / dt` (so the CSV is stretched over the
    phase) and the analytic ones evaluate their components at `t = phi * motion.period` (their
    envelopes are in seconds). Either way the content runs out at `phi = T / period`, where T
    is the length of the content — the CSV's duration, or the motion's own period.
    """
    motion = motion_for_task(task_id)
    if motion is None:
        return None
    settle_from = getattr(motion, "settle_from", None)
    settle_ramp = getattr(motion, "settle_ramp", None)
    file_name = getattr(motion, "file", None)
    if file_name:
        csv_path = Path(em_motion_data()) / file_name
        duration = csv_duration(csv_path)
        source = str(csv_path)
        registered = float(motion.period)
        if abs(duration - registered) > 1e-6:
            source += (f"  (the CSV spans {duration:.3f} s, the registry's period is {registered:.3f} s"
                       " — the registry's number is the one the env trains at, so it is the one used)")
        # The REGISTRY's period, not the CSV's span: the env trains with `motion.period`, and the
        # reader has to configure the robot with the period the policy was trained at. A table
        # whose first row starts at t = dt (so its span is one tick short) must not shift it.
        duration = registered
        return recipe_for_duration(task_id, duration, settle_from=settle_from,
                                   settle_ramp=settle_ramp, source=source)
    source = "analytic reference — its components are in seconds over the period"
    return recipe_for_duration(
        task_id, float(motion.period), settle_from=settle_from, settle_ramp=settle_ramp, source=source
    )


def em_motion_data() -> str:
    from mjlab_microduck.tasks.expressive_motions import MOTION_DATA

    return str(MOTION_DATA)


def tasks_json_path() -> Path | None:
    """Where our task list lives: beside the checkout, or inside it."""
    for candidate in (_REPO_ROOT / "TASKS.json", _REPO_ROOT.parent / "TASKS.json"):
        if candidate.is_file():
            return candidate
    return None


def cross_check(recipe: Recipe) -> tuple[bool, str]:
    """Compare the recipe against the task list, when it is there."""
    path = tasks_json_path()
    if path is None:
        return True, "no TASKS.json to check against"
    data = json.loads(path.read_text(encoding="utf-8"))
    for task in data.get("tasks", []):
        if task.get("task_id") != recipe.name:
            continue
        expected = task.get("ground_pick_period_s")
        if expected is None:
            return True, "TASKS.json has no ground_pick_period_s for this task"
        if abs(float(expected) - recipe.ground_pick_period_s) > 5e-4:
            return False, (
                f"TASKS.json says ground_pick_period_s {expected}, this recipe says "
                f"{recipe.ground_pick_period_s:.6f}"
            )
        return True, f"TASKS.json agrees (ground_pick_period_s {expected})"
    return True, "TASKS.json does not list this task"


def print_recipe(recipe: Recipe, repo: str | None) -> None:
    print(f"== {recipe.name}")
    if recipe.source:
        print(f"   motion:        {recipe.source}")
    print(f"   motion T:      {recipe.motion_duration_s:.3f} s")
    print(f"   period:        {recipe.period_s:.6f} s     (the training env's `motion.period`)")
    print(f"   duration_s:    {recipe.duration_s:.3f} s     (period * {END_PHASE})")
    if recipe.settle_from is not None:
        print(f"   settle_from:   {recipe.settle_from:.3f} of the content"
              f"  ->  phase {recipe.settle_phase:.3f}"
              f"  (fully open at {recipe.settle_open_by:.3f}, the hand-back is {END_PHASE})")
    ok, note = cross_check(recipe)
    print(f"   task list:     {'agrees' if ok else 'DISAGREES'} — {note}")
    print()
    print("   robotd.toml — the user has to add this once:")
    for line in recipe.toml_snippet().splitlines():
        print(f"     {line}")
    print()
    print("   manifest fields:")
    print(json.dumps(recipe.manifest_fields(), indent=4).replace("\n", "\n     "))
    print()
    if repo:
        print("   publish:")
        print(f"     {recipe.publish_command(repo)}")
        print()


def _print_scripted_motion(task: dict) -> None:
    """A class-C task whose motion is scripted in the env config rather than a CSV.

    The ground-grasp family draws its reference from the env cfg, not from `motion_data/`, so
    there is no CSV to time. What we can still say is whether its period matches the one the
    daemon would use by default — 4.0 s in walk mode, 3.0 s in roller mode — because a
    mismatch means the user has to configure `ground_pick_period`.
    """
    period = task.get("motion_period_s")
    print(f"== {task['task_id']}")
    print("   motion:        scripted in the env config, not a CSV in motion_data/")
    if period is not None:
        print(f"   period:        {period:g} s")
        if abs(period - 4.0) < 1e-9:
            print("   -> matches the daemon's default ground_pick_period (4.0 s in walk mode): "
                  "no configuration needed")
        elif abs(period - 3.0) < 1e-9:
            print("   -> matches the daemon's default in roller mode (3.0 s): no configuration needed")
        else:
            print(f"   -> the daemon's default is 4.0 s (walk) / 3.0 s (roller): the user has to "
                  f"set [policy] ground_pick_period = {period:g}")
    print("   -> whether the move is over by phi=0.7 has to be read out of the env cfg; the "
          "upstream ground pick itself is NOT (see microduck_ground_pick_env_cfg.py:105)")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", default=None, help="task id, e.g. Mjlab-Expressive-Cmu43T01Walk-MicroDuck")
    parser.add_argument("--csv", type=Path, default=None, help="a motion CSV in motion_data/")
    parser.add_argument("--all", action="store_true", help="every task in TASKS.json")
    parser.add_argument("--repo", default=None, help="the Hub repo to publish to, for the command")
    args = parser.parse_args(argv)

    if args.all:
        path = tasks_json_path()
        if path is None:
            print("error: no TASKS.json found", file=sys.stderr)
            return 2
        data = json.loads(path.read_text(encoding="utf-8"))
        for task in data.get("tasks", []):
            if task.get("class") != "C":
                continue
            recipe = recipe_for_task(task["task_id"])
            if recipe is None:
                _print_scripted_motion(task)
                continue
            print_recipe(recipe, args.repo)
        return 0

    if args.csv is not None:
        duration = csv_duration(args.csv)
        recipe = recipe_for_duration(args.csv.stem, duration, source=str(args.csv))
        print_recipe(recipe, args.repo)
        return 0

    if args.task is not None:
        recipe = recipe_for_task(args.task)
        if recipe is None:
            print(f"error: no motion found for task {args.task}", file=sys.stderr)
            return 2
        print_recipe(recipe, args.repo)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
