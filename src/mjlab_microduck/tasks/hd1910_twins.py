"""HD-1910 twins of every registered Microduck task.

The HD-1910 (Feetech) is the same robot as the XL330 with a different servo: the
MJCF, the mass and inertia, the home pose, the 61-D observation, the 14-D action,
the 50 Hz rate and the joint order all stay the same — only the actuator changes
(parameter provenance in ``robot/hd1910/README.md``). A policy trained against one
plant does not transfer to the other, so every action family needs its own HD-1910
task id, its own run directory and its own checkpoint.

Upstream (``fork/develop`` @ a80789f) ships this for the two Velocity tasks only.
This module generalises it: it walks the registry and mirrors every Microduck task
that is already registered, so a whole action-family survey can be trained on the
new servo without one hand-written task file per family.

Four rules, because not every task can be mirrored faithfully:

* **The actuator is the only thing that changes.** The twin starts from a deep copy
  of the base task's own environment configuration and replaces the robot's
  actuator with the Feetech one. The base task is never mutated.
* **Only Microduck tasks are mirrored.** mjlab ships its own cartpole / lift-cube /
  tracking tasks, which have no Microduck robot to re-servo.
* **Backlash tasks are skipped.** Their encoder reads through the passive
  ``*_backlash`` hinge (``BacklashEncoderBamActuatorCfg``); a plain Feetech
  actuator would silently change what the encoder sees, and there is no
  Feetech+backlash actuator yet.
* **Warm-started tasks are trained from scratch.** The ``FromPick*`` tasks and the
  first round of expressive motions inherit their actor from an XL330 ONNX. The
  HD-1910 plant does not share that habit — and round 2 of the expressive family
  already moved to from-scratch training because the warm-started round 1 dived
  the neck — so those twins use the from-scratch runner.

Task ids are the base id plus ``-HD1910``, the same convention upstream uses, so
``Mjlab-Velocity-Flat-MicroDuck-HD1910`` here is the task id upstream publishes.

Each twin gets its OWN experiment name, derived from its task id rather than from
the base task's. The base registry does not have one experiment per task — the
three flamingo variants share ``flamingo_cycle`` and the five ground-grasp
variants share ``ground_grasp`` — and the night queue finds a job's checkpoint by
walking ``logs/rsl_rl/<experiment_name>``. Two twins sharing a directory would
hand one job the other's checkpoint.
"""

from __future__ import annotations

import re
from copy import deepcopy

from mjlab.tasks.registry import (
    list_tasks,
    load_env_cfg,
    load_rl_cfg,
    load_runner_cls,
    register_mjlab_task,
)

from mjlab_microduck.actuator import FeetechBamActuatorCfg

from .microduck_hd1910_env_cfg import make_microduck_hd1910_velocity_env_cfg

SUFFIX = "-HD1910"

# Tasks whose actuator/encoder coupling a plain Feetech actuator cannot reproduce.
SKIP_SUBSTRINGS = ("-Backlash-", "FromPick")

# Runners that warm-start the actor from an XL330 ONNX: their twins train from scratch.
WARM_START_RUNNERS = ("ExpressiveFromPickRunner", "GroundGraspFromPickRunner")


def _slug(task_id: str) -> str:
    """`Mjlab-GroundGrasp-Flat-MicroDuck` -> `groundgrasp_flat`."""
    s = task_id.lower()
    if s.startswith("mjlab-"):
        s = s[len("mjlab-"):]
    if s.endswith("-microduck"):
        s = s[: -len("-microduck")]
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def _feetech_actuator_cfg() -> FeetechBamActuatorCfg:
    """The upstream HD-1910 actuator, read off the upstream HD-1910 task.

    Taking it from ``make_microduck_hd1910_velocity_env_cfg`` instead of
    restating the parameters here means the twins cannot drift from the task
    upstream published: if that file changes, the twins change with it.
    """
    probe = make_microduck_hd1910_velocity_env_cfg()
    actuator = probe.scene.entities["robot"].articulation.actuators[0]
    assert isinstance(actuator, FeetechBamActuatorCfg), type(actuator)
    return deepcopy(actuator)


def _with_feetech(cfg):
    """Swap every articulated entity's actuator for the Feetech one, in place."""
    swapped = 0
    for entity in cfg.scene.entities.values():
        articulation = getattr(entity, "articulation", None)
        if articulation is None:
            continue
        articulation.actuators = (_feetech_actuator_cfg(),)
        swapped += 1
    assert swapped >= 1, "no articulated entity to re-servo"
    return cfg


def register_hd1910_twins(scratch_runner_cls) -> list[str]:
    """Mirror every registered Microduck task onto the Feetech HD-1910.

    ``scratch_runner_cls`` is the runner used for the twins of warm-started tasks
    (the from-scratch one). Returns the ids that were registered.
    """
    base_ids = list(list_tasks())  # snapshot BEFORE any twin is registered
    known = set(base_ids)
    new_ids: list[str] = []
    skipped: list[str] = []

    for task_id in base_ids:
        if task_id.endswith(SUFFIX):
            continue  # already an HD-1910 task
        if "MicroDuck" not in task_id:
            continue  # mjlab's own tasks: no Microduck robot to re-servo
        if any(marker in task_id for marker in SKIP_SUBSTRINGS):
            skipped.append(task_id)
            continue
        twin_id = task_id + SUFFIX
        if twin_id in known:
            continue  # upstream registers this one itself

        try:
            env_cfg = _with_feetech(load_env_cfg(task_id))
            play_env_cfg = _with_feetech(load_env_cfg(task_id, play=True))

            slug = _slug(task_id)
            rl_cfg = deepcopy(load_rl_cfg(task_id))
            rl_cfg.experiment_name = f"{slug}_hd1910"
            rl_cfg.run_name = f"{slug}_hd1910"

            runner_cls = load_runner_cls(task_id)
            if runner_cls is not None and runner_cls.__name__ in WARM_START_RUNNERS:
                runner_cls = scratch_runner_cls

            register_mjlab_task(
                task_id=twin_id,
                env_cfg=env_cfg,
                play_env_cfg=play_env_cfg,
                rl_cfg=rl_cfg,
                runner_cls=runner_cls,
            )
        except Exception as exc:  # noqa: BLE001 - one bad task must not break the registry
            print(f"[hd1910] SKIP {task_id}: {type(exc).__name__}: {exc}")
            continue
        new_ids.append(twin_id)

    print(f"[hd1910] registered {len(new_ids)} HD-1910 twins "
          f"({len(skipped)} skipped: backlash / warm-start ids)")
    return new_ids
