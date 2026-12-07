#!/usr/bin/env python3
"""Publish a training run, with the right manifest for the way a robot will install it.

    python scripts/publish_from_run.py logs/rsl_rl/<exp>/<run> --repo <user>/microduck-<name>

One command for the offline training box: it reads the run directory, works out which task
produced it and how the robot will install the result, and calls the publisher with the right
flags. The point is that the two things a human gets wrong are checked here instead:

* **the install route.** A constant-command policy is a skill (`policy add`); a phase-driven
  one can only go into the `ground_pick` slot; a posture-flag one into `sitstand`.
* **the phase period.** The daemon drives a phase at the ROBOT's `ground_pick_period`, not at
  the manifest's, and it hands the policy back at 70% of the cycle. So a phase policy has to
  have been trained with a period that makes its motion finish by then — which is
  `T / 0.7`, not `T`. The run directory records the period it was trained with
  (`params/env.yaml`), so this can be checked rather than assumed.

    python scripts/phase_recipe.py --task Mjlab-Expressive-Cmu43T01Walk-MicroDuck
    python scripts/publish_from_run.py <run dir> --repo <user>/microduck-cmu43-walk --dry-run

With `--render-preview` the canonical preview (`media/preview.mp4`, the first path
`robotctl policy search` looks at) is rendered by the simulator in the `microduck-sim` repo:
the duck under the daemon's own rules — for a phase policy, driven at the period the reader
will be configured with and handed back at 70% of the cycle. A training-time replay shows
something the robot will not do. The render's report is recorded in the manifest's `eval.render`.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    """A sibling script in scripts/, which is not a package."""
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


phase_recipe = _load_script("phase_recipe")


# -- what the run directory says ----------------------------------------------------------------


def trained_period(run_dir: Path) -> float | None:
    """The phase period the run was trained with, read out of `params/env.yaml`."""
    from mjlab_microduck.publish import manifest as m

    return m.read_trained_period(run_dir)


def trained_episode_length(run_dir: Path) -> float | None:
    env_yaml = run_dir / "params" / "env.yaml"
    if not env_yaml.is_file():
        return None
    for line in env_yaml.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^episode_length_s:\s*([0-9.eE+-]+)\s*$", line)
        if match:
            return float(match.group(1))
    return None


def period_mismatch(trained: float, install: float) -> str | None:
    """What is wrong with publishing a policy trained at `trained` s for a robot driven at
    `install` s — or None when the two agree.

    The tolerance is a tenth of a percent, RELATIVE: it is the same one the manifest's
    README and the site use, so the three never disagree about the same policy.

    The two directions are different failures. A robot period faster than the training one
    truncates the move (the daemon hands back at 70% of the cycle, with the move still in
    the middle). A robot period slower than the training one ends the move early — but the
    robot keeps feeding the policy phase samples it has never seen.
    """
    if abs(trained - install) <= 0.001 * install:
        return None
    if trained < install:
        return ("the daemon will drive it at a faster phase rate than it was trained at, and "
                "cut it at 70% of the cycle, so the move will be truncated")
    return ("the daemon will drive it at a slower phase rate than it was trained at, so the "
            "move ends early and the policy is fed phase samples it never saw")


# -- how the robot will install it ----------------------------------------------------------------

#: The prose the published XL330 flamingo writes into ``command.twist``. The twist
#: slots carry a posture FLAG and a stance SIDE, not a velocity, so the default
#: "unused (zeros)" would tell the reader nothing. The HD-1910 twin has to say
#: the same thing about the same slots, or the two manifests of one policy read
#: differently.
FLAMINGO_TWIST_HELP = (
    "flag: 0 = stand on two feet (HOME), 1 = stand on one foot; "
    "side: +1 = right foot down, -1 = left foot down, 0 while flag = 0; unused (0)"
)


def classify_task(task_id: str) -> tuple[str, dict]:
    """(install class, the facts the manifest needs) for a task, read from its env config."""
    import mjlab.tasks  # noqa: F401  (populates the registry)
    from mjlab.tasks.registry import load_env_cfg

    env_cfg = load_env_cfg(task_id)
    commands = getattr(env_cfg, "commands", {}) or {}
    twist = commands.get("twist")
    facts: dict = {"episode_length_s": getattr(env_cfg, "episode_length_s", None)}

    if twist is not None and getattr(twist, "period", None) is not None:
        facts["period"] = float(twist.period)
        return "c", facts
    if getattr(twist, "flamingo_prob", None) is not None:
        # The flamingo cycle: the command is a posture flag and a stance side, and
        # the policy holds the posture until the flag drops -- it is not a one-shot
        # skill with a length of its own. The published XL330 twin is a PERPETUAL
        # policy in the `walk` slot with a constant command (install class b), so
        # the HD-1910 twin has to have exactly that shape: a policy published as
        # episodic would be a different policy on the robot.
        facts["held_pose"] = True
        return "b", facts
    class_name = getattr(getattr(twist, "class_type", None), "__name__", "")
    if "SitStand" in class_name:
        return "s", facts
    ranges = getattr(twist, "ranges", None) if twist is not None else None
    if ranges is not None:
        def span(axis: str) -> float:
            r = getattr(ranges, axis, None)
            if r is None:
                return 0.0
            lo, hi = (r.x, r.y) if hasattr(r, "x") else (r[0], r[1])
            return abs(float(hi) - float(lo))

        if max(span("lin_vel_x"), span("lin_vel_y")) > 0.2:
            return "b", facts
    return "a", facts


# -- the run ------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="the training run directory")
    parser.add_argument("--repo", required=True, help="Hub repo id, e.g. youttiao/microduck-cmu43-walk")
    parser.add_argument("--task", default=None, help="task id (read from the run directory if omitted)")
    parser.add_argument("--name", default=None, help="the name a client asks for")
    parser.add_argument("--description", default=None, help="one line")
    parser.add_argument("--license", default=None, help="the licence the weights are under")
    parser.add_argument("--slot", default=None, help="for a gait: walk, stand, ...")
    parser.add_argument("--duration-s", type=float, default=None, help="how long a one-shot runs")
    parser.add_argument("--period-s", type=float, default=None, help="override the phase period")
    parser.add_argument("--twist-help", default=None,
                        help="prose for the manifest's command.twist when the slots mean "
                             "something (the flamingo's are [flag, side, 0])")
    parser.add_argument("--install-class", default=None, choices=["a", "b", "c", "s"],
                        help="assert which install route this policy takes (a = one-shot skill, "
                             "b = gait slot, c = phase slot, s = posture-flag slot); the "
                             "publisher computes it and refuses to publish when they disagree")
    parser.add_argument("--video", default=None, help="an MP4 of the policy running")
    parser.add_argument("--preview", default=None,
                        help="the canonical preview clip (uploaded as media/preview.mp4)")
    parser.add_argument("--eval-json", default=None,
                        help="a render report to record in the manifest's eval block")
    parser.add_argument("--render-preview", action="store_true",
                        help="render the canonical preview with the simulator in the "
                             "microduck-sim repo: the duck under the daemon's own rules, "
                             "driven at the period the reader will be configured with")
    parser.add_argument("--sim-repo", default=None,
                        help="where the microduck-sim checkout is (default: $MICRODUCK_SIM, "
                             "else the sibling directory)")
    parser.add_argument("--dry-run", action="store_true", help="write the repo locally and stop")
    parser.add_argument("--no-private", action="store_true", help="make the Hub repo public")
    parser.add_argument("--force", action="store_true",
                        help="overwrite the policy.onnx an existing repo already carries")
    args = parser.parse_args(argv)

    run_dir: Path = args.run_dir
    if not run_dir.is_dir():
        print(f"error: {run_dir} is not a directory", file=sys.stderr)
        return 2

    from mjlab_microduck.publish.cli import PublishConfig, _task_id_for_run_dir
    from mjlab_microduck.publish.cli import run as publish_run

    task_id = args.task or _task_id_for_run_dir(run_dir)
    if task_id is None:
        print(
            f"error: cannot tell which task produced {run_dir}; pass --task <id>",
            file=sys.stderr,
        )
        return 2
    print(f"[publish-from-run] task: {task_id}")

    install_class, facts = classify_task(task_id)
    print(f"[publish-from-run] install class: {install_class}")

    config = PublishConfig(
        repo=args.repo,
        name=args.name,
        description=args.description or task_id,
        task=task_id,
        from_run_dir=str(run_dir),
        license=args.license,
        video=args.video,
        preview=args.preview,
        eval_json=args.eval_json,
        render_preview=args.render_preview,
        sim_repo=args.sim_repo,
        dry_run=args.dry_run,
        private=not args.no_private,
        force=args.force,
        install_class=args.install_class,
        twist_help=args.twist_help or (FLAMINGO_TWIST_HELP if facts.get("held_pose") else None),
    )

    if install_class == "c":
        recipe = phase_recipe.recipe_for_task(task_id)
        if recipe is None:
            # A scripted class-C task (the ground-pick family): its cycle is defined in the env
            # config, not by a CSV under motion_data/, so there is no motion to time. The period
            # the robot has to be driven at is the one the env config trains with, which
            # `classify_task` already read; `--period-s` still overrides it.
            period = args.period_s if args.period_s is not None else facts.get("period")
            if period is None:
                print(f"error: {task_id} has neither a motion nor a phase period; pass --period-s",
                      file=sys.stderr)
                return 2
            period = float(period)
            config = dataclasses.replace(config, encoding="phase", period_s=period)
            print(f"[publish-from-run] a scripted phase motion: its cycle comes from the env "
                  f"config, so the period is {period:g} s and the daemon hands back at "
                  f"{phase_recipe.END_PHASE}")
        else:
            period = args.period_s if args.period_s is not None else recipe.period_s
            config = dataclasses.replace(config, encoding="phase", period_s=period)
            print(f"[publish-from-run] the move lasts {recipe.motion_duration_s:.3f} s; the daemon "
                  f"hands back at 0.7, so the period has to be {recipe.period_s:.6f} s")
        trained = trained_period(run_dir)
        if trained is None:
            print("[publish-from-run] could not read the period this run was trained with "
                  "(params/env.yaml); check it yourself")
        else:
            wrong = period_mismatch(trained, period)
            if wrong:
                retrain = (f"Retrain the task with the motion's period set to {recipe.period_s:.6f} "
                           "(see scripts/phase_recipe.py) before publishing it. "
                           if recipe is not None else "")
                print(
                    f"[publish-from-run] WARNING: this run was trained with a period of "
                    f"{trained:g} s, not {period:g} s — {wrong}. {retrain}"
                    "--render-preview would show the truncation in the clip.",
                    file=sys.stderr,
                )
        if (recipe is not None and recipe.settle_open_by is not None
                and recipe.settle_open_by > phase_recipe.END_PHASE + 1e-9):
            print(
                f"[publish-from-run] WARNING: the settle gate opens at phase {recipe.settle_phase:.3f} "
                f"and is only fully open at {recipe.settle_open_by:.3f}, but the daemon hands back "
                f"at {phase_recipe.END_PHASE}: the legs would not be home yet when the robot takes "
                "the control back.",
                file=sys.stderr,
            )
    elif install_class == "b":
        slot = args.slot or ("stand" if "VelStand" in task_id else "walk")
        config = dataclasses.replace(config, kind="perpetual", slot=slot)
        if facts.get("held_pose"):
            print(f"[publish-from-run] a held pose: it goes into the `{slot}` slot and holds the "
                  "posture the twist asks for until the flag drops")
        else:
            print(f"[publish-from-run] a gait: it goes into the `{slot}` slot and is driven by the "
                  "live twist")
    elif install_class == "s":
        config = dataclasses.replace(config, kind="scripted", encoding="posture_flag")
        print("[publish-from-run] a posture-flag policy: it goes into the `sitstand` slot")
    else:
        duration = args.duration_s or trained_episode_length(run_dir) or facts.get("episode_length_s")
        if duration is None:
            print("error: cannot work out how long this policy runs; pass --duration-s", file=sys.stderr)
            return 2
        config = dataclasses.replace(config, kind="episodic", duration_s=float(duration))
        print(f"[publish-from-run] a one-shot skill: it runs for {duration:g} s")

    return publish_run(config)


if __name__ == "__main__":
    sys.exit(main())
