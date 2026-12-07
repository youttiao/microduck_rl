"""Feetech (HD-1910) actuator on top of the BAM friction-DR actuator.

BAM's ``STS3215Actuator`` — the controller behind the Feetech HD-1910 M6 — keeps
the firmware's *slewed* goal in ``q_target_smooth``: each step the internal target
may move by at most ``max_velocity * dt`` toward the commanded position. That field
is created only in ``load_log()``, the path BAM takes when reading an identification
log. mjlab never goes through that path, so in the GPU sim the field is simply
missing on the first compute::

    AttributeError: 'STS3215Actuator' object has no attribute 'q_target_smooth'

This subclass creates the field and re-seeds it from each world's CURRENT joint
positions on the first compute after that world is reset. Seeding from the measured
pose — not from the previous goal, and not from a uniform zero — means a world that
respawns into a new pose starts its goal history *there* instead of ramping toward
it across the first steps. Only the reset worlds are touched: the other worlds keep
their own history, so a partial reset does not disturb them.

This is a simulator state-initialization fix. It changes no fitted parameter — the
motor model still comes from the JSON in ``robot/hd1910/`` — and it does not
re-initialize the network or refit the servo.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.actuator.actuator import ActuatorCmd

from .friction_dr_bam import FrictionDRBamActuator, FrictionDRBamActuatorCfg


class FeetechBamActuator(FrictionDRBamActuator):
    """FrictionDRBamActuator that keeps the Feetech goal limiter's history alive.

    ``q_target_smooth`` holds the previous slewed goal, so it must exist before the
    first compute and must be re-seeded whenever a world's pose jumps (a reset).
    """

    def initialize(self, mj_model, model, data, device) -> None:
        super().initialize(mj_model, model, data, device)
        # Same shape as the commanded position (num_envs, num_joints).
        self._bam_model.actuator.q_target_smooth = torch.zeros_like(
            self._prev_motor_torque
        )
        self._goal_reset_pending = torch.ones(
            (data.nworld, 1), dtype=torch.bool, device=device
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            self._goal_reset_pending.fill_(True)
        else:
            self._goal_reset_pending[env_ids] = True

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        # cmd.pos is the measured joint position (cmd.position_target is the goal),
        # so seeding from it starts the limiter at the pose the world is actually in.
        actuator = self._bam_model.actuator
        # A tensor mask avoids a GPU sync and leaves the other worlds' goal
        # histories intact during a partial reset.
        actuator.q_target_smooth = torch.where(
            self._goal_reset_pending, cmd.pos, actuator.q_target_smooth
        )
        self._goal_reset_pending.zero_()
        return super().compute(cmd)


@dataclass(kw_only=True)
class FeetechBamActuatorCfg(FrictionDRBamActuatorCfg):
    """Drop-in for FrictionDRBamActuatorCfg that builds a Feetech-capable actuator."""

    def build(self, entity, target_ids, target_names) -> FeetechBamActuator:
        return FeetechBamActuator(self, entity, target_ids, target_names)
