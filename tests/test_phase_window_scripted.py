"""The scripted phase families have to fit the daemon's window too.

The motion family (the CSV tables) lays its content over the first 70% of the phase — see
`test_phase_period_window.py`. These families have no table: their segments are fractions of
the phase, written in the env config. The rule is the same one: the duck has to be STANDING
when the daemon takes the control back at φ = 0.7.

The ground pick used to fill the WHOLE phase — its rise ended at 0.80, so the daemon cut it
mid-rise and left the robot half-crouched. Its profile now sits inside the window, with the
period still the one the daemon uses by default in walk mode (4.0 s — the same as the
official `alpha_ground_pick`: period 4.0 × duration 2.8 = 70%).
"""

from __future__ import annotations

import pytest

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks import microduck_ground_grasp_env_cfg as grasp
from mjlab_microduck.tasks import microduck_ground_pick_env_cfg as pick
from mjlab_microduck.tasks import microduck_roller_crouch_env_cfg as crouch
from mjlab_microduck.tasks.expressive_motions import END_PHASE

FAMILIES = [
    ("ground pick", pick.RISE_END, pick.GP_PERIOD),
    ("ground grasp", grasp.RETURN_END, grasp.GG_PERIOD),
    ("roller crouch", crouch.RISE_END, crouch.CROUCH_PERIOD),
    ("spin", mdp.SPIN_BRAKE_END, mdp.SPIN_PERIOD),
]


@pytest.mark.parametrize("family,over_at,period", FAMILIES)
def test_the_scripted_timelines_finish_before_the_hand_back(family, over_at, period):
    """These motions have no table: their segments are fractions of the phase. The duck has to
    be standing when the daemon takes the control back, so the last segment has to be over."""
    assert over_at < END_PHASE, f"the {family} is still moving at the hand-back"


def test_the_ground_pick_fits_the_window():
    """The ground pick's profile used to fill the WHOLE phase (the rise ended at 0.80), so the
    daemon cut it mid-rise. It now sits inside the window, and the period stays the one the
    daemon uses by default in walk mode."""
    assert pick.DESCENT_END < pick.HOLD_END < pick.RISE_END < END_PHASE
    assert pick.GP_PERIOD == pytest.approx(4.0)     # the daemon's default in walk mode
    # the content (the whole 2.8 s cycle) fills the first 70% of the phase
    assert pick.GP_PERIOD * END_PHASE == pytest.approx(2.8)


def test_the_ground_pick_timeline_reaches_the_rewards():
    """The constants are what the reward gates use — otherwise the fix is cosmetic."""
    cfg = pick.make_microduck_ground_pick_env_cfg()
    proximity = cfg.rewards["mouth_ground_proximity"].params
    assert proximity["descent_end"] == pytest.approx(pick.DESCENT_END)
    assert proximity["hold_end"] == pytest.approx(pick.HOLD_END)
    assert proximity["rise_end"] == pytest.approx(pick.RISE_END)
    assert cfg.commands["twist"].period == pytest.approx(pick.GP_PERIOD)


def test_the_ground_grasp_keeps_its_own_timeline():
    """The grasp builds on the ground pick's env, so it has to overwrite the timeline it
    inherits — otherwise the ground pick's new profile would move the grasp's stand-up."""
    cfg = grasp.make_microduck_ground_grasp_env_cfg()
    assert cfg.commands["twist"].period == pytest.approx(grasp.GG_PERIOD)
    params = cfg.rewards["ground_pick_return_pose_legs"].params
    assert params["hold_end"] == pytest.approx(grasp.RETURN_START)
    assert params["rise_end"] == pytest.approx(grasp.RETURN_END)
