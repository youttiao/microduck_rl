"""The publisher's own verdict on a run's phase period.

The manifest, the site and the publisher all compare the same two numbers — the period the
policy was trained at and the period the robot will be driven at — and they have to agree,
or one of them says "fits" while another says "does not". So the comparison is relative (a
tenth of a percent) and the two directions are told apart: they are different failures.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_script(name: str):
    """A sibling script in scripts/, which is not a package."""
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


publish_from_run = _load_script("publish_from_run")

INSTALL = 13.457143


def test_the_same_period_is_not_a_mismatch():
    assert publish_from_run.period_mismatch(INSTALL, INSTALL) is None


def test_a_rounding_difference_is_not_a_mismatch():
    """The numbers are rounded to six decimals on the way in and out, so the comparison has to
    be relative — an absolute tolerance is seven times stricter on a 13 s period."""
    assert publish_from_run.period_mismatch(13.4571, INSTALL) is None
    assert publish_from_run.period_mismatch(INSTALL, 13.4571) is None


def test_a_faster_robot_period_truncates_the_move():
    """The daemon drives the phase faster than the policy expects: the move is still in the
    middle when it hands the control back at 70% of the cycle."""
    wrong = publish_from_run.period_mismatch(9.42, INSTALL)
    assert wrong is not None
    assert "truncated" in wrong


def test_a_slower_robot_period_feeds_phases_it_never_saw():
    """The other direction is not the same failure: the move ends early, but the robot keeps
    feeding the policy phase samples it has never seen."""
    wrong = publish_from_run.period_mismatch(15.0, INSTALL)
    assert wrong is not None
    assert "never saw" in wrong


@pytest.mark.parametrize("install", [4.0, 5.0, 13.457143, 38.457143])
def test_the_tolerance_is_relative(install):
    """A tenth of a percent of the period, whatever the period is."""
    assert publish_from_run.period_mismatch(install * 1.0005, install) is None
    assert publish_from_run.period_mismatch(install * 0.9995, install) is None
    assert publish_from_run.period_mismatch(install * 1.01, install) is not None
    assert publish_from_run.period_mismatch(install * 0.99, install) is not None
