"""The training env has to use the ROBOT's phase, not the motion's own cycle.

The daemon drives a phase policy at `[policy] ground_pick_period` and hands the policy back
at φ = 0.7 — there is no config key for the hand-back (`robotd-params`'s
`DEFAULT_GROUND_PICK_END_PHASE`; upstream's own `scripts/infer_policy.py` stops at
`new_phase >= 0.7`; the official set's `alpha_ground_pick` is a 2.8 s move inside a 4 s phase).

So a motion of duration T has to be laid out over the first 70% of a phase of period
P = T / 0.7, and the training env has to use that same P. Otherwise the policy learns one
phase-to-time mapping and meets another on the robot: the move plays at 70% of its speed and
gets cut off at 70% of its content.

These tests pin that contract for EVERY registered expressive task — the analytic motions,
the CMU motion-capture ones and their stepping twins, the dodge-dance tables and the
from-scratch twin:

* the training command's period is P = T / 0.7;
* the episode is still T seconds, so the phase reaches exactly 0.7 when the move is over;
* the move's content is laid out over [0, 0.7] and is finished, and the duck is standing,
  by the hand-back;
* the settle gate is fully open before 0.7 — the legs have to be home when the daemon takes
  the control back;
* the recipe the publisher writes into the manifest agrees with the env the policy trained in.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401  (registry first)
from mjlab_microduck.tasks.expressive_motions import END_PHASE, reference


def _load_script(name: str):
    """A sibling script in scripts/, which is not a package."""
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


phase_recipe = _load_script("phase_recipe")


def _expressive_task_ids() -> list[str]:
    """Every registered expressive task — the list the 5080 is told to train."""
    from mjlab.tasks.registry import _REGISTRY

    return sorted(t for t in _REGISTRY if t.startswith("Mjlab-Expressive-"))


TASKS = _expressive_task_ids()


def _motion(task_id: str):
    """The motion a task tracks. Every expressive task has one — the publisher needs it."""
    motion = phase_recipe.motion_for_task(task_id)
    assert motion is not None, f"{task_id} has no motion: the publisher cannot size its phase"
    return motion


def _cfg(task_id: str):
    """The env cfg the task is actually registered with."""
    from mjlab.tasks.registry import load_env_cfg

    return load_env_cfg(task_id)


# -- every task is covered ------------------------------------------------------------------------


def test_every_expressive_task_is_covered():
    """A guard on the list itself: the registry grew, the test must notice."""
    assert len(TASKS) >= 50, TASKS


def test_the_hd1910_twin_finds_the_same_motion_as_its_xl330_twin():
    """The HD-1910 is a different ACTUATOR on the same duck, not a different motion.

    So an HD-1910 task id has to resolve to the SAME motion as its XL330 twin --
    same file, same period, same phase. The task id parser used to drop the
    `-HD1910` suffix nowhere, so those tasks matched nothing and the publisher
    could not size their phase at all.

    This is the targeted guard for that: the sweep above only fails if the
    registry happens to contain an HD-1910 task, and it does not say which
    task id form broke.
    """
    pairs = 0
    for task_id in TASKS:
        if not task_id.endswith("-HD1910"):
            continue
        pairs += 1
        xl330_id = task_id[: -len("-HD1910")]
        hd_motion = phase_recipe.motion_for_task(task_id)
        xl_motion = phase_recipe.motion_for_task(xl330_id)
        assert hd_motion is not None, f"{task_id} has no motion"
        assert xl_motion is not None, f"{xl330_id} has no motion"
        assert hd_motion is xl_motion, f"{task_id} tracks a different motion than {xl330_id}"
        assert hd_motion.phase_period == pytest.approx(xl_motion.phase_period)
    assert pairs > 0, "the registry has no HD-1910 twins, so this guard tests nothing"


@pytest.mark.parametrize("task_id", TASKS)
def test_every_task_has_a_motion_and_a_recipe(task_id):
    """The publisher's first step for a class-C policy is the recipe. It must exist."""
    motion = _motion(task_id)
    recipe = phase_recipe.recipe_for_task(task_id)
    assert recipe is not None, task_id
    assert recipe.motion_duration_s == pytest.approx(motion.period, abs=1e-6)


# -- the phase period ----------------------------------------------------------------------------


@pytest.mark.parametrize("task_id", TASKS)
def test_the_training_command_uses_the_robots_phase_period(task_id):
    """The command's period is T / 0.7 — the number the reader is told to configure.

    This is the whole bug: with the period at T, the policy learns φ = t/T while the robot
    plays φ = t/(T/0.7), and the two disagree about where in the move the phase is.
    """
    motion = _motion(task_id)
    cfg = _cfg(task_id)
    assert cfg.commands["twist"].period == pytest.approx(motion.phase_period)
    assert cfg.commands["twist"].period == pytest.approx(motion.period / END_PHASE)
    assert motion.phase_period == pytest.approx(motion.period / 0.7)


@pytest.mark.parametrize("task_id", TASKS)
def test_the_episode_is_still_the_motion_and_ends_at_the_hand_back(task_id):
    """One motion per episode, at its own speed — and the phase reaches 0.7 exactly when it ends."""
    motion = _motion(task_id)
    cfg = _cfg(task_id)
    assert cfg.episode_length_s == pytest.approx(motion.period)
    reached = cfg.episode_length_s / cfg.commands["twist"].period
    assert reached == pytest.approx(END_PHASE), "the phase must be at 0.7 when the move is over"


@pytest.mark.parametrize("task_id", TASKS)
def test_the_content_is_used_up_at_the_hand_back(task_id):
    """The content is laid out over [0, 0.7]: at the hand-back it is finished, and the
    duck is standing."""
    motion = _motion(task_id)
    at_hand_back = reference(motion, torch.tensor([END_PHASE], dtype=torch.float64)).numpy()
    past_it = reference(motion, torch.tensor([END_PHASE + 0.05], dtype=torch.float64)).numpy()
    assert np.abs(at_hand_back).max() < 1e-3, "the duck must be standing at 0.7"
    assert np.allclose(at_hand_back, past_it), "the content must be used up by 0.7"


@pytest.mark.parametrize("task_id", TASKS)
def test_the_settle_gate_is_open_before_the_hand_back(task_id):
    """The legs have to be home when the daemon takes the control back."""
    motion = _motion(task_id)
    cfg = _cfg(task_id)
    settle = cfg.rewards["settle_legs"].params
    assert settle["settle_from"] == pytest.approx(motion.settle_phase)
    assert settle["ramp"] == pytest.approx(motion.settle_ramp_phase)
    assert settle["settle_from"] + settle["ramp"] <= END_PHASE + 1e-9, (
        "the gate has to be fully open by the hand-back"
    )
    # and the wall-clock moment of the pull-back is unchanged: the gate still opens at
    # settle_from * T seconds into the move.
    assert motion.settle_phase * motion.phase_period == pytest.approx(motion.settle_from * motion.period)


# -- the recipe and the env agree ----------------------------------------------------------------


@pytest.mark.parametrize("task_id", TASKS)
def test_the_recipe_the_publisher_writes_agrees_with_the_env(task_id):
    """The manifest's period is what the reader configures, and the training env must use
    that same number — otherwise the move is cut off on the robot."""
    motion = _motion(task_id)
    cfg = _cfg(task_id)
    recipe = phase_recipe.recipe_for_task(task_id)
    assert recipe is not None, task_id
    assert recipe.period_s == pytest.approx(cfg.commands["twist"].period), task_id
    assert recipe.period_s == pytest.approx(motion.phase_period), task_id
    assert recipe.duration_s == pytest.approx(motion.period), task_id


@pytest.mark.parametrize("task_id", TASKS)
def test_the_settle_gate_is_open_before_the_hand_back_in_the_recipe_too(task_id):
    """The settle gate is rescaled with the phase, so it is open by the hand-back for every
    motion — the recipe says when."""
    recipe = phase_recipe.recipe_for_task(task_id)
    assert recipe is not None
    assert recipe.settle_phase is not None and recipe.settle_open_by is not None
    assert recipe.settle_open_by <= phase_recipe.END_PHASE + 1e-9, recipe.settle_open_by


# -- what the publisher tells the reader ---------------------------------------------------------


@pytest.mark.parametrize("task_id", TASKS)
def test_the_install_block_carries_the_training_period(task_id):
    """The number the reader is told to type into robotd.toml is the one the policy trained at."""
    from mjlab_microduck.publish import manifest as m

    motion = _motion(task_id)
    built = m.build_phase_manifest(name="probe", description="d", period_s=motion.phase_period)
    block = m.install_commands(built, "u/microduck-probe")
    assert f"ground_pick_period = {motion.phase_period:.6f}" in block
