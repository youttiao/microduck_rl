"""The motions retargeted from human motion must obey the same contract as
the shipped ones: they start and end STILL at the stand, the head joints stay
inside their limits with margin, the rates stay under the overspeed
threshold, and -- for the stepping ones -- the feet are never both off the
ground.

The upstream test (test_expressive_dance.py) is parameterised on the SHIPPED
motions and their reference bounds, because a growing library must not change
what those bounds mean. These motions were added on top of the shipped ones,
so they are checked here, against the same rules.
"""

import importlib.util
import pathlib

import numpy as np
import pytest
import torch

import mjlab_microduck.tasks  # noqa: F401  (registry first)
from mjlab_microduck.robot.microduck_constants import HOME_FRAME
from mjlab_microduck.tasks.expressive_motions import (
    CH, HEAD_JOINTS, STEP_COLS, STEP_MOTIONS, DataMotion, StepMotion, get_motion, reference, reference_rate,
)
from mjlab_microduck.tasks.microduck_expressive_env_cfg import expressive_joint_limits


def _load_retarget_module():
    """The retargeting toolchain, loaded from scripts/retarget.

    It is deliberately not a package (it has to stay publishable on its own),
    so the test reaches for the file directly. The envelope constants live
    there because they are the RETARGETER's business: it is what has to stop
    asking the duck for turns its hips cannot make.
    """
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "retarget" / "retarget_human.py"
    spec = importlib.util.spec_from_file_location("retarget_human_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_RET = _load_retarget_module()

# The retargeted motions, and whether they carry the step channels.
RETARGETED = {
    "DemoSway": False,        # expressive: the body and head move, the feet stay planted
    "DemoWalk": True,         # stepping, from a human walk
    "SomaWalkForward": True,  # stepping, from NVIDIA's SOMA retargeter
}
# The CMU mocap clips, retargeted from ASF/AMC. All of them step.
RETARGETED.update({k: True for k in STEP_MOTIONS if k.startswith("Cmu")})

# The trunk envelope is a rule about what the RETARGETER produces, so it is
# checked on the motions the current toolchain makes. DemoWalk is older than
# the toolchain and its reference carries an 86-degree constant lean -- the
# old gravity frame took the motion's AVERAGE up as the vertical, and this
# clip leans the whole way through. It is not published and not trained; it
# needs its source re-retargeted, not a looser test.
ENVELOPE_EXEMPT = {"DemoWalk"}


def _home(jn):
    import re
    for pat, v in HOME_FRAME.joint_pos.items():
        if re.fullmatch(pat, jn):
            return v
    raise KeyError(jn)


def _phi(mo, n=None):
    n = n or int(mo.period * 200) + 1
    return torch.linspace(0.0, 1.0, n, dtype=torch.float64)


@pytest.mark.parametrize("name", list(RETARGETED))
def test_registered_and_looked_up(name):
    mo = get_motion(name)
    assert isinstance(mo, DataMotion)
    assert mo.period > 0.0
    if RETARGETED[name]:
        assert isinstance(mo, StepMotion)


@pytest.mark.parametrize("name", list(RETARGETED))
def test_starts_and_ends_still_at_stand(name):
    mo = get_motion(name)
    phi = _phi(mo)
    r, d = reference(mo, phi).numpy(), reference_rate(mo, phi).numpy()
    # Starts at the stand, with no slope: the duck is not yanked the moment
    # the episode begins.
    assert np.abs(r[0]).max() < 1e-6, (name, r[0])
    assert np.abs(d[0]).max() < 1e-6, (name, d[0])
    # And it is back at the stand, still, before the hand-back.
    late = phi.numpy() >= mo.settle_from - 0.005
    assert late.sum() > 10
    assert np.abs(r[late]).max() < 1e-6, (name, np.abs(r[late]).max())
    assert np.abs(d[late]).max() < 1e-6, (name, np.abs(d[late]).max())


@pytest.mark.parametrize("name", list(RETARGETED))
def test_head_joints_stay_inside_their_limits(name):
    mo = get_motion(name)
    r = reference(mo, _phi(mo)).numpy()
    lim = expressive_joint_limits(getattr(mo, "hip_roll_range", None))
    for jn in HEAD_JOINTS:
        # The channel is an OFFSET from the duck's HOME pose, so the joint
        # angle it asks for is HOME + offset. Comparing the offset with the
        # joint's limit would flag a perfectly reachable head.
        q = _home(jn) + r[:, CH[jn]]
        # The retargeter clamps the head to the joint limit minus the margin,
        # so the reference lands EXACTLY on the bound; the tolerance is float
        # noise on that comparison, not slack in the contract.
        eps = 1e-6
        assert q.min() >= lim[jn][0] + 0.05 - eps, (name, jn, q.min(), lim[jn][0])
        assert q.max() <= lim[jn][1] - 0.05 + eps, (name, jn, q.max(), lim[jn][1])


@pytest.mark.parametrize("name", [k for k in RETARGETED if k not in ENVELOPE_EXEMPT])
def test_trunk_stays_inside_the_duck_s_envelope(name):
    """The trunk's attitude on planted feet comes out of the hips, so it is
    not free: the yaw bound is the hip yaw joints' own range, and the roll
    and pitch bounds are the widest the project has ever shipped. A
    reference past them is a target the policy can never earn."""
    mo = get_motion(name)
    r = reference(mo, _phi(mo)).numpy()
    lim = expressive_joint_limits(getattr(mo, "hip_roll_range", None))
    yaw_max = min(-lim["left_hip_yaw"][0], lim["right_hip_yaw"][1]) - 0.05
    assert np.abs(r[:, CH["yaw"]]).max() <= yaw_max + 1e-9, (name, np.abs(r[:, CH["yaw"]]).max())
    assert np.abs(r[:, CH["roll"]]).max() <= _RET.MAX_TRUNK_ROLL + 1e-9, name
    assert np.abs(r[:, CH["pitch"]]).max() <= _RET.MAX_TRUNK_PITCH + 1e-9, name


@pytest.mark.parametrize("name", list(RETARGETED))
def test_rates_stay_under_the_overspeed_threshold(name):
    mo = get_motion(name)
    d = reference_rate(mo, _phi(mo)).numpy()
    for ch in ("roll", "pitch", "yaw") + HEAD_JOINTS:
        assert np.abs(d[:, CH[ch]]).max() <= mo.overspeed * 1.1, (name, ch)


@pytest.mark.parametrize("name", [k for k, v in RETARGETED.items() if v])
def test_stepping_feet_are_never_both_off_the_ground(name):
    """A duck with both feet in the air falls over, so the contact schedule
    must never leave both feet swinging."""
    from mjlab_microduck.tasks.expressive_motions import step_reference

    mo = get_motion(name)
    phi = _phi(mo)
    ref = step_reference(mo, phi).numpy()
    l = ref[:, STEP_COLS.index("l_contact")]
    r = ref[:, STEP_COLS.index("r_contact")]
    both_swing = (l < 0.5) & (r < 0.5)
    assert both_swing.sum() == 0, (name, both_swing.sum())
    # And each foot does step at least a couple of times. The reference
    # interpolates the schedule, so a lift-off shows up as a fractional ramp
    # over a sample or two: count the transitions of the PLANTED state, not
    # the size of the jump.
    for c, label in ((l, "left"), (r, "right")):
        planted = c > 0.5
        switches = int(np.sum(planted[1:] != planted[:-1]))
        assert switches >= 2, (name, label, switches)
