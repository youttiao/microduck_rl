"""Microduck geometry with the Feetech HD-1910 M6 actuator baseline.

The robot is the SAME Microduck as every other task here: same MJCF, same mass
and inertia, same home pose, same 61-D observation, same 14-D action, same 50 Hz
control rate, same joint order. Only the *actuator* is swapped — the XL330's BAM
motor model becomes the Feetech's, fitted with the parameters in
``robot/hd1910/1910_m6.json`` (see that directory's README for provenance).

That parameter set is LuwuDynamics' public 1910 M6 baseline, not a model identified
on our hardware. It does not replace the robot's measured mass/inertia, the
per-joint zero table, the encoder direction, or the runtime gains: the geometry,
mass and inertia here are still the original sim values and still need to be
calibrated against the real HD-1910 build before any of this means anything on a
robot.

Because the actuator is weaker (lower torque constant) and stiffer in voltage
terms than the XL330, a policy trained for the XL330 does not transfer: this is a
separate training task with its own checkpoint, not a re-tuned XL330 policy.
"""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg

from mjlab_microduck.actuator import FeetechBamActuatorCfg

from .microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg


HD1910_M6_JSON = Path(__file__).resolve().parents[1] / "robot" / "hd1910" / "1910_m6.json"

assert HD1910_M6_JSON.exists(), f"HD-1910 params not found: {HD1910_M6_JSON}"


def make_microduck_hd1910_velocity_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)
    # The base factory hands out a module-level EntityCfg shared with every other
    # task. Copy before replacing the actuator, including nested home-pose
    # dictionaries, or the XL330 tasks would be mutated too.
    robot = deepcopy(cfg.scene.entities["robot"])
    assert robot.articulation is not None
    robot.articulation.actuators = (
        FeetechBamActuatorCfg(
            json_path=str(HD1910_M6_JSON),
            target_names_expr=(r"^(?!passive_).*",),
            # Upstream (LuwuDynamics) trains the 1910 with a firmware P gain of 5.
            # Their Arduino runtime uses P=6 / D=20 — a different configuration,
            # not a validated match to this one.
            kp_fw=5.0,
            vin_range=(7.4, 8.0),
            vin_drop_gain_range=(0.0, 0.2),
            vin_min=7.0,
            delay_min_lag=3,
            delay_max_lag=6,
        ),
    )
    cfg.scene.entities["robot"] = robot
    return cfg


MicroduckHD1910RlCfg = replace(
    deepcopy(MicroduckRlCfg),
    experiment_name="microduck_hd1910_velocity",
    run_name="hd1910_m6",
)
