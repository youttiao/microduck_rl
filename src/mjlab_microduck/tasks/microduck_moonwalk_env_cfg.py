"""Microduck MOONWALK — a phase-driven backward glide that a STOCK daemon can play.

The duck alternates glides: one foot stands on its toe with the heel up (the
ANCHOR) while the other slides back flat, and the trunk travels backwards. Then
both feet come together, the legs go back to the stand pose and the duck holds
still BEFORE the daemon hands control back.

The geometry is the real moonwalk's, not an approximation of it: the feet START
together, the anchor stays put while the other foot slides back PAST it, then
they swap. So per glide the trunk moves back `GLIDE_TRAVEL` and the sliding foot
moves back twice that, and the feet come back together every second glide. An
odd number of glides would leave them staggered at the hand-back.

Phase encoding (the daemon writes it into the twist slots, obs[48:50]):
    command = [cos(2*pi*phi), sin(2*pi*phi), 0]
    phi in [0, GLIDE_END)   -> N glides, alternating anchor foot
    phi >= SETTLE_FROM      -> feet together, legs to HOME, hold still
    phi = 0.7               -> the daemon hands back to the stand policy

⚠ THE RUNTIME WINDOW: the daemon hands a phase policy back at phi = 0.7
(`robotd-params`' DEFAULT_GROUND_PICK_END_PHASE) and there is NO config key for
it. Everything therefore has to be finished (the duck STANDING) before 0.7, and
the phase period is P = T / 0.7 with T the move's own duration — exactly the
convention the expressive tasks use (`expressive_motions.END_PHASE`).

Sole friction is the whole mechanism of this motion, so it is resampled EVERY
episode (the stock `foot_friction` event is `mode="startup"`, i.e. one single mu
for a whole run — a policy trained that way only ever sees one floor).

THREE THINGS THIS FILE HAD TO GET RIGHT (each one cost a training run):

  1. The balance condition is a POSITION: `delta = com_x - anchor_toe_x`.
     Written as a displacement difference it pays the duck for NOT moving
     backwards and for lunging forwards — it taught a face-plant.
  2. The pivot advances by `GLIDE_TRAVEL` EVERY glide, so the trunk (which
     travels the same distance per glide) stays over the pivot.
  3. `upright` keeps the walking env's weight (2.0). The duck's servos cannot
     hold the home pose under their own weight — they sag, the trunk pitches
     forward and the duck face-plants inside 1.5 s. At 0.15 nothing fought
     that, so "tiptoe" was largely the sag and not a skill.
"""

from __future__ import annotations

import math
import os
from copy import deepcopy
from dataclasses import replace

import mujoco
import torch

# ── Symmetry ──────────────────────────────────────────────────────────────────
# Off, like every other v1.5 env: SYMMETRY_CFG's obs permutation is written for
# the old 51D layout.
ENABLE_SYMMETRY = False

# ── Domain randomisation toggles ──────────────────────────────────────────────
ENABLE_COM_RANDOMIZATION             = True
ENABLE_HEAD_COM_RANDOMIZATION        = True
# ON (every other env has it off): a self-assembled duck's servos are the most
# likely thing to differ from the reference build. The event scales BAM's gains
# per env through `set_gains`, so it is non-accumulating and safe.
ENABLE_KP_RANDOMIZATION              = True
ENABLE_KD_RANDOMIZATION              = False
ENABLE_MASS_INERTIA_RANDOMIZATION    = True
ENABLE_JOINT_FRICTION_RANDOMIZATION  = True
ENABLE_ARMATURE_RANDOMIZATION        = True
# Off: a glide is a delicate quasi-static balance and the reference moonwalk was
# also trained without pushes. Turn on later for robustness, not for discovery.
ENABLE_VELOCITY_PUSHES               = False
ENABLE_IMU_ORIENTATION_RANDOMIZATION = True
ENABLE_ENCODER_BIAS                  = True

# ── Ranges ────────────────────────────────────────────────────────────────────
COM_RANDOMIZATION_RANGE             = 0.005
HEAD_COM_RANDOMIZATION_RANGE        = 0.003
MASS_INERTIA_RANDOMIZATION_RANGE    = (0.95, 1.05)
KP_RANDOMIZATION_RANGE              = (0.85, 1.15)
KD_RANDOMIZATION_RANGE              = (0.9, 1.1)
JOINT_FRICTION_RANDOMIZATION_RANGE  = (0.9, 1.1)
ARMATURE_RANDOMIZATION_RANGE        = (0.9, 1.1)
IMU_ORIENTATION_RANDOMIZATION_ANGLE = 6.0
ENCODER_BIAS_RANGE                  = (-0.015, 0.015)
JOINT_OFFSET_RANGE                  = (-0.08, 0.08)   # rad, reset-time joint offset (expressive's value)

# The sole's tangential friction, resampled per episode, both feet together
# (`shared_random=True` in the base event). 3D-printed hard sole on a hard floor.
SOLE_FRICTION_RANGE = (0.15, 0.45)

# ── Toe pad (the "moonwalk shoes"): a grippy strip across each toe tip ────────
# OFF by default: the duck this was built for has a uniformly slick 3D-printed
# sole, so the first runs train WITHOUT a pad. Turn it on when the anchor foot
# cannot hold its toe; the pad's friction is then randomised over a range that
# reaches all the way down to the sole's own slickness, so the policy keeps
# working on a duck with no rubber strip on its toes.
ENABLE_TOE_PAD = os.environ.get("MICRODUCK_MOONWALK_TOE_PAD", "0") == "1"
TOE_PAD_RADIUS = 0.003
TOE_PAD_HALF_LEN = 0.014791
TOE_PAD_FRICTION_RANGE = (0.6, 1.4)
# Placement in each ankle body's frame — capsule across the toe tip, its underside
# 1.5 mm above the floor with the sole flat, so it touches from ~6 deg of toe-down.
# Numbers from setup/probe_sole_geometry.py (standing pose, world x = forward):
# the sole's contact band runs from x = -0.0167 (heel) to x = +0.0307 (toe tip),
# and the foot site sits 3.07 cm BEHIND that tip.
# Placement in each ankle body's frame — a 3 mm ridge lying flat ACROSS the toe
# tip, with its underside FLUSH with the sole's contact plane and its centre
# exactly on the tip (setup/probe_pad_place.py). The old placement was 2 mm
# behind the tip and 4.3 mm above the floor: it never touched in the flat pose
# and it rotated UP with the heel, so it never gripped; the moment the duck
# sagged it DID touch, 2 mm behind the tip, and tipped the duck over backwards
# (that run died in 0.5 s per episode).
# The quats are the two mirrored 5 deg yaws — the ankle body is yawed ~5 deg
# relative to the foot, and the two feet need OPPOSITE ones.
_TOE_PADS = (
    ("left", (-0.030700, -0.020826, -0.014347), (0.043636, 0.999047, 0.0, 0.0)),
    ("right", (0.030700, -0.020826, -0.014347), (0.999047, -0.043636, 0.0, 0.0)),
)
_TOE_PAD_GEOMS = ("left_toe_pad_collision", "right_toe_pad_collision")
_TOE_PAD_EXPR = r"^(left|right)_toe_pad_collision$"


def _toe_pad_spec():
    def spec_fn() -> mujoco.MjSpec:
        """The ground-pick robot with a 3 mm capsule across each toe tip."""
        spec = get_ground_pick_spec()
        for side, pos, quat in _TOE_PADS:
            spec.body(f"ankle_{side}").add_geom(
                name=f"{side}_toe_pad_collision",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=[TOE_PAD_RADIUS, TOE_PAD_HALF_LEN, 0.0],
                pos=list(pos),
                quat=list(quat),
            )
        return spec
    return spec_fn


def _toe_pad_collision_cfg():
    """FULL_COLLISION plus the pad: condim 3 and its own priority, like the soles."""
    return replace(
        FULL_COLLISION,
        condim={**FULL_COLLISION.condim, _TOE_PAD_EXPR: 3},
        priority={**FULL_COLLISION.priority, _TOE_PAD_EXPR: 1},
        friction={**FULL_COLLISION.friction, _TOE_PAD_EXPR: (0.8,)},
    )

# ── Timeline (seconds of CONTENT; the phase is phi = t / MW_PERIOD) ───────────
END_PHASE     = 0.7                              # the daemon's hand-back
MW_CONTENT_S  = 3.5                              # T: the move's own duration
MW_PERIOD     = MW_CONTENT_S / END_PHASE         # 5.0 s — what the robot is configured with
N_GLIDES      = 4                                # EVEN: the feet come back together after the last glide
GLIDE_S       = 2.5                              # the glide window
GLIDE_END     = GLIDE_S / MW_PERIOD              # 0.5 in phase
SETTLE_FROM   = GLIDE_END                        # the settle gate opens here
SETTLE_RAMP   = 0.05                             # gate width in phase (0.25 s)
# The classic moonwalk geometry (checked by hand against the real move):
# the feet START together; the anchor stays put while the other foot slides back
# PAST it, then they swap. So per glide the TRUNK moves back `GLIDE_TRAVEL` and
# the SLIDING foot moves back twice that (2 x 0.02 = 0.04 m). The old 5-glide
# 0.03 m setup had the slider covering the same distance as the trunk, which no
# moonwalk does — the feet and the trunk drifted apart.
GLIDE_TRAVEL  = float(os.environ.get("MICRODUCK_MOONWALK_GLIDE_TRAVEL", 0.02))  # metres the trunk moves back per glide
FOOT_STRIDE   = 2 * GLIDE_TRAVEL                 # metres the sliding foot covers per glide
TRAVEL        = N_GLIDES * GLIDE_TRAVEL          # 0.08 m backwards in total
TRAVEL_SPEED  = TRAVEL / GLIDE_S                 # 0.032 m/s — a constant-rate ramp
ANCHOR_PITCH  = float(os.environ.get("MICRODUCK_MOONWALK_ANCHOR_PITCH", 0.60))  # rad of heel-up on the anchor foot (~34 deg)
# The toe tip sits this far in front of the foot SITE (measured from the mesh
# vertices: the sole's contact band runs from -1.67 cm to +3.07 cm around the
# ankle, and the site is at the ankle) — setup/probe_sole_geometry.py.
TOE_TIP_OFFSET = 0.0307
assert N_GLIDES % 2 == 0, "an odd number of glides leaves the feet staggered at the hand-back"
assert SETTLE_FROM + SETTLE_RAMP < END_PHASE, "the duck must be standing before the daemon takes over"

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlModelCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.robot.microduck_constants import (
    FULL_COLLISION,
    MICRODUCK_GROUND_PICK_ROBOT_CFG,
    get_ground_pick_spec,
)
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import HEAD_BODY_NAMES
from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg, SYMMETRY_CFG


# ══════════════════════════════════════════════════════════════════════════════
# Moonwalk reward terms
#
# Sign convention (see notes/踩坑清单.md): everything below returns >= 0, so a
# REWARD takes a POSITIVE weight and a COST takes a NEGATIVE one.
# ══════════════════════════════════════════════════════════════════════════════
def _mw_sites(env):
    """(left_foot, right_foot) site ids, cached on the env."""
    c = getattr(env, "_mw_cache", None)
    if c is None:
        c = {}
        env._mw_cache = c
    if "feet" not in c:
        c["feet"] = env.scene["robot"].find_sites(("left_foot", "right_foot"), preserve_order=True)[0]
    return c["feet"]


def _mw_schedule(
    env,
    period: float,
    glide_s: float,
    n_glides: int,
    d: float,
    command_name: str,
):
    """The moonwalk's foot schedule.

    Returns
        target   (N, 2)  each foot's x offset from where it started, along the start heading
        mask     (N, 2)  1.0 on the ANCHOR foot, 0.0 on the sliding one
        in_glide (N,)    1.0 while the glide window is open

    The schedule is the real moonwalk's: the feet start together, the anchor stays
    put while the other foot slides back past it, then they swap. The pivot (the
    anchor) marches back by `d` EVERY glide -- the left anchors at 0, -2d, -4d and
    the right at -d, -3d -- so the trunk (which travels d per glide) stays over the
    pivot. The slider starts where the previous pivot was and lands where the next
    one will be, so it covers 2*d every glide: twice the trunk's travel.
    """
    phi = microduck_mdp._gp_phase(env, command_name)
    t = phi * period
    dur = glide_s / n_glides
    k = torch.clamp(torch.floor(t / dur).long(), min=0, max=n_glides - 1)
    p = torch.clamp((t - k.to(t.dtype) * dur) / dur, 0.0, 1.0)

    kf = k.to(t.dtype)
    j = torch.div(k, 2, rounding_mode="floor")
    jf = j.to(t.dtype)
    even = (k % 2 == 0)

    # The pivot marches back by d EVERY glide: the left anchors at 0, -2d, -4d
    # and the right at -d, -3d. The slider starts where the previous pivot was
    # and lands where the next one will be, so it covers 2d -- twice the trunk's
    # travel, exactly like the real moonwalk (the foot slides back past the
    # pivot while the body only goes half as far).
    #
    # The OLD schedule advanced the pivot by 2d every SECOND glide, so the CoM
    # was 2 cm ahead of the pivot at the end of every other glide -- i.e. the
    # duck was told to tip forwards half the time.
    left_anchor = -2.0 * d * jf
    right_anchor = -(2.0 * jf + 1.0) * d
    left_slide_from = -2.0 * d * jf
    left_slide_to = -(2.0 * jf + 2.0) * d
    # the first glide starts with both feet together (the home pose), so the
    # slider only covers d there
    right_slide_from = torch.where(jf == 0, torch.zeros_like(jf), -(2.0 * jf - 1.0) * d)
    right_slide_to = -(2.0 * jf + 1.0) * d

    left_slider = left_slide_from + (left_slide_to - left_slide_from) * p
    right_slider = right_slide_from + (right_slide_to - right_slide_from) * p

    target = torch.stack(
        (
            torch.where(even, left_anchor, left_slider),
            torch.where(even, right_slider, right_anchor),
        ),
        dim=-1,
    )
    mask = torch.stack(
        (even.to(t.dtype), (~even).to(t.dtype)), dim=-1
    )
    in_glide = (phi < glide_s / period).to(t.dtype)
    return target, mask, in_glide


def _mw_foot_pitch(env, robot, ids):
    """Heel-up angle of each foot site (rad): 0 = flat, +pi/2 = x-axis straight down (full tiptoe)."""
    q = robot.data.site_quat_w[:, ids, :]
    w, x, y, z = q[:, :, 0], q[:, :, 1], q[:, :, 2], q[:, :, 3]
    x_axis_z = 2.0 * (x * z - w * y)  # z-component of the foot's local x-axis in world
    return torch.asin(torch.clamp(-x_axis_z, -1.0, 1.0))


def _mw_displacement(env, robot, c):
    """(along the start heading, lateral) trunk displacement since the episode started."""
    p = robot.data.root_link_pos_w[:, :2] - c["root0"]
    cy, sy = torch.cos(c["yaw0"]), torch.sin(c["yaw0"])
    return p[:, 0] * cy + p[:, 1] * sy, -p[:, 0] * sy + p[:, 1] * cy


def _mw_toe_pos_vel(env, robot):
    """The TOE TIP of each foot: world position (N, 2, 3) and velocity (N, 2, 3).

    The foot SITE is not the contact point: it sits 3.07 cm behind the toe AND
    ~5 cm above the floor. When the foot pivots about its toe, the site is
    dragged sideways at 5*omega — so a "the anchor must not slide" term measured
    on the site charges the duck for LIFTING THE HEEL (measured: 10 cm/s of
    spurious site motion for a 0.6 rad heel-up, against a 3.2 cm/s glide). The
    toe tip is the point that actually grips the floor, so that is what the
    anchor's planted-ness and the glide schedule must be measured on.

    The toe offset is (TOE_TIP_OFFSET, 0, 0) in the SITE frame for both feet —
    the sites' x axes point at the toes (setup/probe_foot_pitch.py).
    """
    ids = _mw_sites(env)
    site_pos = robot.data.site_pos_w[:, ids, :]
    q = robot.data.site_quat_w[:, ids, :]
    w, x, y, z = q[:, :, 0], q[:, :, 1], q[:, :, 2], q[:, :, 3]
    # the site's local x axis in world coordinates
    axis = torch.stack(
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)), dim=-1
    )
    r = axis * TOE_TIP_OFFSET
    toe_pos = site_pos + r
    # site_vel_w is (N, sites, 6): the linear part first, then the angular part
    site_vel = robot.data.site_vel_w[:, ids, :3]
    ang = robot.data.site_ang_vel_w[:, ids, :]
    toe_vel = site_vel + torch.cross(ang, r, dim=-1)
    return toe_pos, toe_vel


def _mw_foot_disp(env, robot, c):
    """Each foot's TOE horizontal displacement since the episode started, along the start heading (N, 2)."""
    toe_pos, _ = _mw_toe_pos_vel(env, robot)
    cy, sy = torch.cos(c["yaw0"]), torch.sin(c["yaw0"])
    # the feet are flat and facing forward at the episode start, so the toe tip
    # starts TOE_TIP_OFFSET ahead of the site, along the start heading
    toe0 = c["feet0"][:, :, :2] + TOE_TIP_OFFSET * torch.stack((cy, sy), dim=-1)[:, None, :]
    p = toe_pos[:, :, :2] - toe0
    return p[:, :, 0] * cy[:, None] + p[:, :, 1] * sy[:, None]


def _mw_posture_gate(
    env,
    robot,
    z_lo: float = 0.080,
    z_hi: float = 0.100,
    pitch_lo: float = 0.45,
    pitch_hi: float = 0.95,
) -> torch.Tensor:
    """1 while the trunk is up and not face-planting, ramping to 0 as it sags or pitches.

    Every moonwalk reward is multiplied by this. Run 2 collapsed into a kneeling
    heap (trunk 4.5 cm, pitched 45 deg, BOTH feet vertical at 70-85 deg) because
    nothing paid for staying upright — the heel-up reward was happy with it. A
    GATE, not a small penalty: "what counts as this motion" has to be a hard state
    check (notes/踩坑清单.md).

    The lean band is deliberately wide (26 deg free, gone by 54 deg): a moonwalk
    has to lean forward to put its weight on the anchor's toe — the duck's CoM
    sits 3.1 cm behind that toe — so a tight pitch limit would fight the motion
    itself.
    """
    z = robot.data.root_link_pos_w[:, 2]
    pitch = microduck_mdp._ex_trunk_rpy(env)[:, 1].abs()
    gz = torch.clamp((z - z_lo) / (z_hi - z_lo), 0.0, 1.0)
    gp = torch.clamp((pitch_hi - pitch) / (pitch_hi - pitch_lo), 0.0, 1.0)
    return gz * gp


def _mw_tiptoe_gate(
    env,
    robot,
    glide_s: float = GLIDE_S,
    n_glides: int = N_GLIDES,
    period: float = MW_PERIOD,
    full: float = 0.50,
    command_name: str = "twist",
) -> torch.Tensor:
    """0 while the anchor foot is flat, 1 once its heel is up by `full` rad.

    The moonwalk's defining state check, used as a multiplier on every GLIDE
    reward. Without it PPO settles on "slide both feet backwards" (three runs in
    a row: travel 1.9/3.0, heel-up 0.03/2.5) because that is the cheapest way to
    move backwards — it never has to lift a heel. With it, sliding without a
    heel-up earns nothing, and the glide itself is what pays for the heel-up.

    It is a RAMP, not a cliff: a duck that lifts halfway still earns half of the
    glide, so the gradient to the heel-up survives.
    """
    _, mask, in_glide = _mw_schedule(env, period, glide_s, n_glides, GLIDE_TRAVEL, command_name)
    pitch = _mw_foot_pitch(env, robot, _mw_sites(env))
    anchor_pitch = (pitch * mask).sum(dim=-1)
    return torch.clamp(anchor_pitch / full, 0.0, 1.0) * in_glide


def mw_travel_reward(
    env,
    std: float = 0.025,
    speed: float = TRAVEL_SPEED,
    glide_s: float = GLIDE_S,
    period: float = MW_PERIOD,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """REWARD (>= 0): the trunk tracks a CONSTANT-RATE backward ramp (no lottery for arriving early)."""
    c = microduck_mdp._ex_update(env)
    robot = env.scene[asset_cfg.name]
    phi = microduck_mdp._gp_phase(env, command_name)
    target = -speed * torch.clamp(phi * period, max=glide_s)
    fwd, _ = _mw_displacement(env, robot, c)
    r = torch.exp(-((fwd - target) / std) ** 2)
    return torch.nan_to_num(r * _mw_posture_gate(env, robot), nan=0.0)


def mw_feet_track_reward(
    env,
    std: float = 0.020,
    glide_s: float = GLIDE_S,
    n_glides: int = N_GLIDES,
    d: float = GLIDE_TRAVEL,
    period: float = MW_PERIOD,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """REWARD (>= 0): both feet track the moonwalk schedule (anchor planted, slider sliding back).

    This is the term that actually says "moonwalk". Everything else (heel-up,
    flat slider, trunk rate) is compatible with a lot of things; the schedule is
    not: the anchor's x must not move and the slider's x must run back at a
    constant rate, 4 cm per glide.

    The measurement is the foot SITE's displacement. The site sits ~2.7 cm behind
    the toe, so it shifts when the foot pitches — but the anchor's pitch is held
    constant through a glide, so the offset is constant and the tracking is
    unaffected.
    """
    c = microduck_mdp._ex_update(env)
    robot = env.scene[asset_cfg.name]
    target, _, in_glide = _mw_schedule(env, period, glide_s, n_glides, d, command_name)
    disp = _mw_foot_disp(env, robot, c)
    r = torch.exp(-((disp - target) / std) ** 2)
    return torch.nan_to_num(r.sum(dim=-1) * _mw_posture_gate(env, robot), nan=0.0)


def mw_lateral_cost(
    env,
    free: float = 0.02,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """COST (>= 0): sideways drift beyond `free` metres — the glide goes straight back."""
    c = microduck_mdp._ex_update(env)
    _, lat = _mw_displacement(env, env.scene[asset_cfg.name], c)
    return torch.nan_to_num(torch.clamp(lat.abs() - free, min=0.0), nan=0.0)


def mw_anchor_tiptoe(
    env,
    target_pitch: float = ANCHOR_PITCH,
    width: float = ANCHOR_PITCH,
    glide_s: float = GLIDE_S,
    n_glides: int = N_GLIDES,
    period: float = MW_PERIOD,
    command_name: str = "twist",
) -> torch.Tensor:
    """REWARD (>= 0): the current ANCHOR foot is up on its toe (heel up by `target_pitch`).

    A TRIANGLE, not a Gaussian or a ramp. The Gaussian (std 0.25 rad) was invisible
    from a flat foot — run 1 never lifted a heel (reward 0.004). The plain ramp fixed
    that but scored 85 deg the same as 34 deg, and run 2 used the freedom to stand on
    its toes with both feet. The triangle has the same gradient on BOTH sides of the
    target and falls to 0 at `width` away from it.

    The measured angle is the foot site's toe axis: 0 with the sole flat, +0.6 rad
    with the heel 34 deg up (setup/probe_foot_pitch.py checks the sign on both feet).
    """
    robot = env.scene["robot"]
    _, mask, in_glide = _mw_schedule(env, period, glide_s, n_glides, GLIDE_TRAVEL, command_name)
    pitch = _mw_foot_pitch(env, robot, _mw_sites(env))
    r = torch.clamp(1.0 - (pitch - target_pitch).abs() / width, 0.0, 1.0) * mask
    return torch.nan_to_num(r.sum(dim=-1) * in_glide * _mw_posture_gate(env, robot), nan=0.0)


def mw_slide_flat_cost(
    env,
    free: float = 0.08,
    glide_s: float = GLIDE_S,
    n_glides: int = N_GLIDES,
    period: float = MW_PERIOD,
    command_name: str = "twist",
) -> torch.Tensor:
    """COST (>= 0): how far the SLIDING foot is from flat (rad beyond `free`), LINEAR.

    It was a Gaussian reward, which is exactly as blind at 70 deg as the old tiptoe
    kernel was at 0 — run 2's sliding foot went vertical and paid nothing for it.
    """
    robot = env.scene["robot"]
    _, mask, in_glide = _mw_schedule(env, period, glide_s, n_glides, GLIDE_TRAVEL, command_name)
    pitch = _mw_foot_pitch(env, robot, _mw_sites(env))
    c = torch.clamp(pitch.abs() - free, min=0.0) * (1.0 - mask)
    return torch.nan_to_num(c.sum(dim=-1) * in_glide, nan=0.0)


def mw_trunk_height_cost(
    env,
    floor: float = 0.105,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """COST (>= 0): metres the trunk sits below `floor` (standing is ~0.115-0.125 m)."""
    z = env.scene[asset_cfg.name].data.root_link_pos_w[:, 2]
    return torch.nan_to_num(torch.clamp(floor - z, min=0.0), nan=0.0)


def mw_trunk_pitch_cost(
    env,
    free: float = 0.35,
) -> torch.Tensor:
    """COST (>= 0): rad of trunk pitch beyond `free` (20 deg) — no bowing, no face-plant.

    A moonwalk leans forward to keep its centre of mass over the anchor toe, so
    20 deg is free; past that the duck is falling over, not gliding.
    """
    pitch = microduck_mdp._ex_trunk_rpy(env)[:, 1].abs()
    return torch.nan_to_num(torch.clamp(pitch - free, min=0.0), nan=0.0)


def _mw_com(env) -> torch.Tensor:
    """The WHOLE duck's centre of mass, (N, 3).

    NOT `robot.data.root_com_pos_w`: that is the CoM of the trunk_base BODY
    alone — 12.6 cm up and 2.5 cm BEHIND the trunk's origin (the camera module
    sits at the back) — not of the duck. The duck's real CoM is 14.2 cm up and
    right over the ankle axis (measured: setup/probe_geom2.py), and the head is
    38% of the mass, so the two are very different numbers.

    With the trunk's CoM the balance term was reading a delta ~3.5 cm more
    negative than the truth, i.e. a band of [-4, +1.5] cm that the duck could
    never reach — the term could not pay and the duck never learned to put its
    weight on the toe.

    The mass array is per-world (the DR randomises the mass per env), so this
    is exact for every environment.
    """
    masses = env.sim.model.body_mass  # (N, nbody) — zero for the massless bodies
    xipos = env.sim.data.xipos  # (N, nbody, 3)
    total = masses.sum(dim=1, keepdim=True)
    return (masses[..., None] * xipos).sum(dim=1) / torch.clamp(total, min=1e-6)


def mw_com_over_toe_reward(
    env,
    lo: float = -0.040,
    peak: float = -0.010,
    hi: float = 0.015,
    glide_s: float = GLIDE_S,
    n_glides: int = N_GLIDES,
    period: float = MW_PERIOD,
    command_name: str = "twist",
) -> torch.Tensor:
    """REWARD (>= 0): the duck's CENTRE OF MASS sits over the anchor's TOE.

    THE balance condition of a moonwalk, as one number: delta = com_x - toe_x,
    both in the world, projected on the heading captured at the episode's start.

    The first version of this term was written on DISPLACEMENTS (the trunk's
    forward travel against the anchor toe's forward travel) and that is NOT the
    balance condition: with the anchor planted its toe travel is ~0, so the term
    paid the duck for NOT moving backwards, and paid MORE the further forward it
    lunged. It taught a forward face-plant, which is why it was switched off
    (notes/踩坑清单.md). Balance is a POSITION, not a displacement.

    The duck's CoM sits over the ankle axis (measured: x = +0.0006, z = 0.1417,
    0.74 kg) while the toe tip is 3.07 cm in FRONT of it.

    Measured geometry (setup/probe_geom2.py -- static forward kinematics; the
    ankle's default is 0.453 rad, the sole is flat there, and the toe tip is
    3.07 cm in front of the foot site):
      * HOME          toes at x = +0.0307 (the feet are together), CoM +0.0006
                     -> delta = -0.030 : the CoM is 3 cm BEHIND the toe tips
      * heel up 34    the toe slides back to +0.0119 -> delta = -0.012
      * heel up 51    the toe is under the ankle    -> delta =  0.000
    So the duck has to put its weight forward onto the toe tips. The only thing
    that moves the CoM forward relative to a PLANTED foot is the trunk pitching
    forward a few degrees (or the heel rising), and that is what this pays for.

    The band is a trapezoid: full credit at `peak` (1 cm behind the toe -- the
    CoM swings back by ~2 cm over a glide, so the target sits in the middle of
    that swing), nothing at `lo` (falling backwards) or at `hi` (lunging forwards
    into a face-plant). Both sides have a linear gradient, so there is something
    to climb in either direction.
    """
    c = microduck_mdp._ex_update(env)
    robot = env.scene["robot"]
    _, mask, in_glide = _mw_schedule(env, period, glide_s, n_glides, GLIDE_TRAVEL, command_name)
    toe_pos, _ = _mw_toe_pos_vel(env, robot)
    cy, sy = torch.cos(c["yaw0"]), torch.sin(c["yaw0"])

    # the anchor's toe tip, in world xy
    anchor_toe = (toe_pos[:, :, :2] * mask[:, :, None]).sum(dim=1)  # (N, 2)
    com = _mw_com(env)[:, :2]
    delta = (com[:, 0] - anchor_toe[:, 0]) * cy + (com[:, 1] - anchor_toe[:, 1]) * sy

    up = torch.clamp((delta - lo) / (peak - lo), 0.0, 1.0)
    down = torch.clamp((hi - delta) / (hi - peak), 0.0, 1.0)
    r = up * down
    gate = _mw_posture_gate(env, robot) * _mw_tiptoe_gate(
        env, robot, glide_s=glide_s, period=period
    )
    return torch.nan_to_num(r * gate, nan=0.0)


def _mw_ankle_ids(env, robot):
    """(left_ankle, right_ankle) joint ids, cached."""
    c = getattr(env, "_mw_cache", None)
    if c is None:
        c = {}
        env._mw_cache = c
    if "ankles" not in c:
        c["ankles"] = (
            int(robot.find_joints("left_ankle")[0][0]),
            int(robot.find_joints("right_ankle")[0][0]),
        )
    return c["ankles"]


def mw_anchor_ankle_reward(
    env,
    target: float = ANCHOR_PITCH,
    glide_s: float = GLIDE_S,
    n_glides: int = N_GLIDES,
    period: float = MW_PERIOD,
    command_name: str = "twist",
) -> torch.Tensor:
    """REWARD (>= 0): the ANCHOR ankle is plantar-flexed — the heel comes up.

    The joint-space nudge that actually got the heel up (run A: the foot-pitch
    term alone sat at 0.03/2.5 for 370 iterations; with this term the heel was
    at +31 deg by iteration 100).

    It CAN be faked — the policy can rotate the body instead of the foot, which
    is why `mw_com_over_toe` and `mw_anchor_tiptoe` are both in the set: they
    only pay for the REAL thing.

    Heel up is + on the left ankle and - on the right one: the XML mirrors the
    legs, so the same joint angle tilts the two soles in opposite directions
    (measured in setup/probe_foot_pitch.py).
    """
    robot = env.scene["robot"]
    _, mask, in_glide = _mw_schedule(env, period, glide_s, n_glides, GLIDE_TRAVEL, command_name)
    lid, rid = _mw_ankle_ids(env, robot)
    q = robot.data.joint_pos[:, (lid, rid)]
    q0 = robot.data.default_joint_pos[:, (lid, rid)]
    dev = torch.stack((q[:, 0] - q0[:, 0], -(q[:, 1] - q0[:, 1])), dim=-1)
    r = torch.clamp(dev / target, 0.0, 1.0) * mask
    return torch.nan_to_num(r.sum(dim=-1) * in_glide * _mw_posture_gate(env, robot), nan=0.0)


def mw_neck_pose_cost(
    env,
    free: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=("neck_pitch", "head_pitch")),
) -> torch.Tensor:
    """COST (>= 0): rad the neck/head are away from HOME, beyond `free`.

    Every run so far ends the same way: the duck's head dives forward, the trunk
    follows and it face-plants (see the rendered preview). The neck is 6 cm of
    the duck's mass, so when it falls forward the whole centre of mass moves
    forward with it — which is what breaks the moonwalk's balance instead of
    what saves it. The neck stays near HOME in the working toe-stand pose
    (setup/probe_tiptoe_hold.py).
    """
    robot = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    dq = robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]
    return torch.nan_to_num(torch.clamp(dq.abs() - free, min=0.0).sum(dim=-1), nan=0.0)


def mw_anchor_load_reward(
    env,
    sensor_name: str = "feet_ground_contact",
    free: float = 0.50,
    full: float = 0.65,
    glide_s: float = GLIDE_S,
    n_glides: int = N_GLIDES,
    period: float = MW_PERIOD,
    command_name: str = "twist",
) -> torch.Tensor:
    """REWARD (>= 0): the ANCHOR foot carries the duck's weight (share > `free`).

    THE missing term of the first two runs. A toe-stand is only stable if the
    duck's centre of mass is over the anchor's toe, and the duck's CoM sits
    3.1 cm BEHIND that toe (the sole's contact band runs from -1.7 cm to +3.1 cm
    around the ankle, and the CoM is right over the ankle axis at 14 cm high).
    Without a forward shift of the weight the duck tips over backwards the moment
    it lifts a heel — which is exactly what happened: PPO found "slide both feet
    backwards" (travel 1.9/3.0) and never lifted a heel at all (tiptoe 0.03/2.5).

    The share is read off the contact sensor: the anchor foot is on its toe, so
    its whole normal force IS the toe's share of the weight.
    """
    robot = env.scene["robot"]
    _, mask, in_glide = _mw_schedule(env, period, glide_s, n_glides, GLIDE_TRAVEL, command_name)
    sensor = env.scene.sensors[sensor_name]
    # The sensor reports the force the geom exerts, so the normal force on the foot
    # is -z (the two feet sum to the duck's weight: 7.2 N for 0.74 kg).
    fz = -sensor.data.force[:, :, 2]  # (N, 2) — upward normal force per foot
    total = fz.sum(dim=-1)
    share = (fz * mask).sum(dim=-1) / torch.clamp(total, min=1e-4)
    r = torch.clamp((share - free) / max(full - free, 1e-3), 0.0, 1.0)
    gate = _mw_posture_gate(env, robot) * _mw_tiptoe_gate(
        env, robot, glide_s=glide_s, period=period
    )
    return torch.nan_to_num(r * gate, nan=0.0)


def mw_anchor_planted_cost(
    env,
    glide_s: float = GLIDE_S,
    n_glides: int = N_GLIDES,
    period: float = MW_PERIOD,
    speed: float = TRAVEL_SPEED,
    command_name: str = "twist",
) -> torch.Tensor:
    """COST (>= 0): horizontal speed of the ANCHOR's TOE, in units of the glide speed.

    The anchor has to grip: if it slides along with the trunk, the duck is just
    shuffling backwards, not moonwalking. Normalised by the glide speed so the
    weight means something (sliding at full speed costs 1.0).

    Measured on the TOE TIP, not the foot site: the site is dragged sideways by
    the foot's rotation about the toe, so a site-based version charges the duck
    for lifting the heel at all.
    """
    robot = env.scene["robot"]
    _, mask, in_glide = _mw_schedule(env, period, glide_s, n_glides, GLIDE_TRAVEL, command_name)
    _, toe_vel = _mw_toe_pos_vel(env, robot)
    v = toe_vel[:, :, :2]
    return torch.nan_to_num(
        (torch.linalg.norm(v, dim=-1) / speed * mask).sum(dim=-1) * in_glide, nan=0.0
    )


# ══════════════════════════════════════════════════════════════════════════════
# Environment
# ══════════════════════════════════════════════════════════════════════════════
def make_microduck_moonwalk_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the Microduck moonwalk environment configuration."""

    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(left_foot_collision|right_foot_collision)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    sole_geoms = ("left_foot_collision", "right_foot_collision")

    # ── Base config ───────────────────────────────────────────────────────────
    cfg = make_velocity_env_cfg()

    robot_cfg = MICRODUCK_GROUND_PICK_ROBOT_CFG
    if ENABLE_TOE_PAD:
        robot_cfg = replace(robot_cfg, spec_fn=_toe_pad_spec(), collisions=(_toe_pad_collision_cfg(),))
    cfg.scene.entities = {"robot": robot_cfg}
    cfg.scene.sensors = (feet_ground_cfg, self_collision_cfg)
    cfg.viewer.body_name = "trunk_base"

    # One move per episode, from phi = 0 (standing) — the daemon starts the cycle
    # at 0 when the button is pressed, so training has to start there too. The
    # episode is T = 3.5 s (the CONTENT), so the phase reaches exactly 0.7 when it
    # ends: the robot never plays phi > 0.7, and the last 30% of the cycle would
    # only train "stand still". Same convention as the expressive tasks.
    cfg.episode_length_s = MW_CONTENT_S

    # ── Actions ───────────────────────────────────────────────────────────────
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0

    # ── Rewards: drop the walking terms ───────────────────────────────────────
    for name in [
        "track_linear_velocity",
        "track_angular_velocity",
        "air_time",
        "foot_clearance",
        "foot_swing_height",
        "foot_slip",   # a moonwalk IS slip — the anchor/slide terms below decide which foot may move
        "pose",
    ]:
        if name in cfg.rewards:
            del cfg.rewards[name]

    # ── Rewards: the moonwalk itself ──────────────────────────────────────────
    cfg.rewards["mw_travel"] = RewardTermCfg(
        func=mw_travel_reward,
        weight=3.0,
        params={"std": 0.025, "speed": TRAVEL_SPEED, "glide_s": GLIDE_S, "period": MW_PERIOD,
                "command_name": "twist"},
    )
    # The schedule: the anchor's foot stays put, the other one runs back 4 cm.
    cfg.rewards["mw_feet_track"] = RewardTermCfg(
        func=mw_feet_track_reward,
        weight=4.0,
        params={"std": 0.020, "glide_s": GLIDE_S, "n_glides": N_GLIDES, "d": GLIDE_TRAVEL,
                "period": MW_PERIOD, "command_name": "twist"},
    )
    cfg.rewards["mw_anchor_tiptoe"] = RewardTermCfg(
        func=mw_anchor_tiptoe,
        weight=2.5,
        params={"target_pitch": ANCHOR_PITCH, "width": ANCHOR_PITCH, "glide_s": GLIDE_S,
                "n_glides": N_GLIDES, "period": MW_PERIOD, "command_name": "twist"},
    )
    # The weight has to go onto the anchor's toe, or the duck tips backwards.
    cfg.rewards["mw_anchor_load"] = RewardTermCfg(
        func=mw_anchor_load_reward,
        weight=2.5,
        params={"sensor_name": feet_ground_cfg.name, "free": 0.50, "full": 0.65,
                "glide_s": GLIDE_S, "n_glides": N_GLIDES, "period": MW_PERIOD,
                "command_name": "twist"},
    )
    # The balance condition itself: the CoM over the anchor's toe.
    # Re-enabled after the rewrite (setup/probe_geom2.py): the old version was
    # written on DISPLACEMENTS and so paid the duck for NOT moving backwards --
    # it taught a forward face-plant. This one is a POSITION (CoM minus the
    # anchor's toe tip), so it cannot be farmed by lunging forwards.
    cfg.rewards["mw_com_over_toe"] = RewardTermCfg(
        func=mw_com_over_toe_reward,
        weight=3.0,
        params={"lo": -0.040, "peak": -0.010, "hi": 0.015, "glide_s": GLIDE_S,
                "n_glides": N_GLIDES, "period": MW_PERIOD, "command_name": "twist"},
    )
    # The discovery nudge: drive the anchor's ankle to the toe-stand angle.
    cfg.rewards["mw_anchor_ankle"] = RewardTermCfg(
        func=mw_anchor_ankle_reward,
        weight=2.0,
        params={"target": ANCHOR_PITCH, "glide_s": GLIDE_S, "n_glides": N_GLIDES,
                "period": MW_PERIOD, "command_name": "twist"},
    )
    # The neck must not dive forward — it is how every run so far ended.
    cfg.rewards["mw_neck_pose"] = RewardTermCfg(
        func=mw_neck_pose_cost,
        weight=-0.5,
        params={"free": 0.25},
    )
    cfg.rewards["mw_slide_flat"] = RewardTermCfg(
        func=mw_slide_flat_cost,
        weight=-4.0,
        params={"free": 0.08, "glide_s": GLIDE_S, "n_glides": N_GLIDES, "period": MW_PERIOD,
                "command_name": "twist"},
    )
    cfg.rewards["mw_anchor_planted"] = RewardTermCfg(
        func=mw_anchor_planted_cost,
        weight=-2.0,
        params={"glide_s": GLIDE_S, "n_glides": N_GLIDES, "period": MW_PERIOD,
                "speed": TRAVEL_SPEED, "command_name": "twist"},
    )
    cfg.rewards["mw_lateral"] = RewardTermCfg(
        func=mw_lateral_cost,
        weight=-4.0,  # -1.0 -> -4.0: the duck veered 13 cm sideways before falling
        params={"free": 0.02},
    )
    # The duck must not collapse (run 2 kneeled down at 4.5 cm, pitched 45 deg).
    cfg.rewards["mw_trunk_height"] = RewardTermCfg(
        func=mw_trunk_height_cost,
        weight=-20.0,
        params={"floor": 0.095},
    )
    cfg.rewards["mw_trunk_pitch"] = RewardTermCfg(
        func=mw_trunk_pitch_cost,
        weight=-3.0,  # -2.0 -> -3.0: the duck over-rotated forward (35 deg) and face-planted
        params={"free": 0.45},
    )

    # Both feet stay on the floor for the whole move (the anchor on its toe still counts as contact).
    cfg.rewards["feet_grounded"] = RewardTermCfg(
        func=microduck_mdp.feet_grounded_reward,
        weight=2.0,
        params={"sensor_name": feet_ground_cfg.name},
    )

    # Go straight back: yaw stays on the heading captured at the start of the episode.
    cfg.rewards["heading_hold"] = RewardTermCfg(
        func=microduck_mdp.heading_hold_reward,
        weight=2.0,  # 1.0 -> 2.0, std 0.4 -> 0.25: the duck was drifting sideways as it fell
        params={"std": 0.25},
    )

    # ── Rewards: hand the stand network a standing, still duck ────────────────
    cfg.rewards["settle_legs"] = RewardTermCfg(
        func=microduck_mdp.ex_settle_legs,
        weight=3.0,
        params={"settle_from": SETTLE_FROM, "ramp": SETTLE_RAMP, "std": 0.15, "command_name": "twist"},
    )
    cfg.rewards["settle_legs_dev"] = RewardTermCfg(
        func=microduck_mdp.ex_settle_legs_dev,
        weight=-2.0,
        params={"settle_from": SETTLE_FROM, "ramp": SETTLE_RAMP, "free": 0.03, "command_name": "twist"},
    )
    cfg.rewards["settle_still"] = RewardTermCfg(
        func=microduck_mdp.ex_settle_still,
        weight=-0.5,
        params={"settle_from": SETTLE_FROM, "ramp": SETTLE_RAMP, "command_name": "twist"},
    )

    # ── Rewards: stability (kept from the velocity env, tuned down) ───────────
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)
    # 0.15 -> 2.0 (the walking env's value). THIS WAS THE MISSING TERM.
    # Measured with zero actions (setup/probe_servo_hold.py): the duck's servos
    # CANNOT hold the home pose under their own weight -- the knees sag 0.16 rad,
    # the ankles plantar-flex 0.11 rad, the trunk pitches forward 30 deg and it
    # face-plants inside 1.5 s. With upright at 0.15 nothing fought that sag, so
    # "tiptoe" was largely the SAG, not a skill: the duck was tipping forward
    # onto its toes and falling. A moonwalk needs the trunk close to level (the
    # CoM reaches the toe at a 34 deg heel-up with NO lean at all --
    # setup/probe_geom2.py), so a strong upright costs the motion nothing.
    cfg.rewards["upright"].weight = 2.0
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["angular_momentum"].weight = -0.02
    cfg.rewards["soft_landing"].weight = -1e-5

    # ── Rewards: regularisation ───────────────────────────────────────────────
    # Smoothness taxes are kept LIGHT and ramped in by the curriculum below: a
    # glide is a dynamic skill, and taxing it before it exists makes "do nothing" win.
    cfg.rewards["action_rate_l2"] = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.3)
    cfg.rewards["joint_torques_l2"] = RewardTermCfg(func=microduck_mdp.joint_torques_l2, weight=-5e-3)
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )

    # ── Observations (the same 61D layout as every other microduck policy) ─────
    del cfg.observations["actor"].terms["base_lin_vel"]
    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel, scale=1.0,
    )
    del cfg.observations["critic"].terms["foot_height"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]

    gravity_term_name = "projected_gravity"
    cfg.observations["actor"].terms[gravity_term_name] = deepcopy(
        cfg.observations["actor"].terms[gravity_term_name]
    )
    cfg.observations["actor"].terms["base_ang_vel"] = deepcopy(
        cfg.observations["actor"].terms["base_ang_vel"]
    )

    # Sensor delay — matches the velocity env
    cfg.observations["actor"].terms["base_ang_vel"].delay_min_lag = 0
    cfg.observations["actor"].terms["base_ang_vel"].delay_max_lag = 3
    cfg.observations["actor"].terms["base_ang_vel"].delay_update_period = 64
    cfg.observations["actor"].terms[gravity_term_name].delay_min_lag = 0
    cfg.observations["actor"].terms[gravity_term_name].delay_max_lag = 3
    cfg.observations["actor"].terms[gravity_term_name].delay_update_period = 64

    # Observation noise — matches the velocity env
    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.03, n_max=0.03)
    cfg.observations["actor"].terms[gravity_term_name].noise = Unoise(n_min=-0.01, n_max=0.01)
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.001, n_max=0.001)
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.25, n_max=0.25)

    # IMU mounting-misalignment DR at the observation level (per-env constant
    # rotation of the IMU-derived actor obs; the critic keeps the true values).
    if ENABLE_IMU_ORIENTATION_RANDOMIZATION:
        av = cfg.observations["actor"].terms["base_ang_vel"]
        av.func = microduck_mdp.base_ang_vel_imu_misaligned
        av.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}
        g = cfg.observations["actor"].terms[gravity_term_name]
        g.func = microduck_mdp.projected_gravity_imu_misaligned
        g.params = {"max_angle_deg": IMU_ORIENTATION_RANDOMIZATION_ANGLE}

    # 1-control-step lag on joint_vel (the firmware's present_velocity is a
    # moving average over the previous position window).
    cfg.observations["actor"].terms["joint_vel"] = deepcopy(
        cfg.observations["actor"].terms["joint_vel"]
    )
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0

    # Deepcopy joint_pos/joint_vel per group so the encoder-bias `biased` flag
    # below applies to the actor only.
    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    for grp in ("actor", "critic"):
        for term in ("joint_pos", "joint_vel"):
            cfg.observations[grp].terms[term] = deepcopy(cfg.observations[grp].terms[term])
            cfg.observations[grp].terms[term].params["asset_cfg"] = deepcopy(passive_excluded)

    if ENABLE_ENCODER_BIAS:
        cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False
    else:
        cfg.events.pop("encoder_bias", None)

    # Pad the command vector to the unified 13D layout: head (4) + body (6) are
    # constant zero, so this policy is hot-swappable with the walking one.
    for group in ("actor", "critic"):
        cfg.observations[group].terms["head_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 4},
        )
        cfg.observations[group].terms["body_command"] = ObservationTermCfg(
            func=microduck_mdp.zero_command_padding, params={"dim": 6},
        )

    # ── Command: cyclic phase encoding, every episode from phi = 0 ─────────────
    command: UniformVelocityCommandCfg = cfg.commands["twist"]
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 0.0
    cfg.commands["twist"] = microduck_mdp.GroundPickPhaseCommandCfg(
        **{
            **vars(command),
            "class_type": microduck_mdp.GroundPickPhaseCommand,
            "period": MW_PERIOD,
            "randomize_phase": False,
        }
    )

    # ── Terminations ──────────────────────────────────────────────────────────
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=microduck_mdp.robot_state_is_nan,
        time_out=False,
    )
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=mdp.bad_orientation, params={"limit_angle": math.radians(60)}, time_out=False,
    )

    # ── Events ────────────────────────────────────────────────────────────────
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=microduck_mdp.expand_bam_friction_fields,
        mode="startup",
    )
    cfg.events["reset_action_history"] = EventTermCfg(
        func=microduck_mdp.reset_action_history,
        mode="reset",
    )

    # THE floor: sole friction resampled every episode (the stock event is
    # `startup`, which would freeze one mu for the whole run).
    cfg.events["foot_friction"].mode = "reset"
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = sole_geoms
    cfg.events["foot_friction"].params["ranges"] = SOLE_FRICTION_RANGE

    if ENABLE_TOE_PAD:
        # The pad's grip, also per episode: from "no better than the sole" to rubber.
        cfg.events["toe_pad_friction"] = EventTermCfg(
            func=dr.geom_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=_TOE_PAD_GEOMS),
                "operation": "abs",
                "ranges": TOE_PAD_FRICTION_RANGE,
                "shared_random": True,
            },
        )

    cfg.events["reset_base"].params["pose_range"]["z"] = (0.12, 0.13)

    if ENABLE_VELOCITY_PUSHES:
        cfg.events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(3.0, 6.0),
            params={
                "velocity_range": {"x": (-0.15, 0.15), "y": (-0.15, 0.15)},
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )
    else:
        # The base template ships a HARD push (every 1-3 s, +-0.5 m/s in x/y and
        # +-0.4 m/s in z). Leaving it on would knock the duck over mid-glide.
        cfg.events.pop("push_robot", None)

    # Self-assembled duck: the joints do not start exactly on the default pose.
    cfg.events["reset_robot_joints"].params["position_range"] = JOINT_OFFSET_RANGE

    if ENABLE_COM_RANDOMIZATION:
        cfg.events["randomize_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "operation": "add",
                "ranges": (-COM_RANDOMIZATION_RANGE, COM_RANDOMIZATION_RANGE),
            },
        )

    if ENABLE_HEAD_COM_RANDOMIZATION:
        cfg.events["randomize_head_com"] = EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=HEAD_BODY_NAMES),
                "operation": "add",
                "ranges": (-HEAD_COM_RANDOMIZATION_RANGE, HEAD_COM_RANDOMIZATION_RANGE),
            },
        )

    if ENABLE_KP_RANDOMIZATION or ENABLE_KD_RANDOMIZATION:
        kp_range = KP_RANDOMIZATION_RANGE if ENABLE_KP_RANDOMIZATION else (1.0, 1.0)
        kd_range = KD_RANDOMIZATION_RANGE if ENABLE_KD_RANDOMIZATION else (1.0, 1.0)
        cfg.events["randomize_motor_gains"] = EventTermCfg(
            func=microduck_mdp.randomize_delayed_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "operation": "scale",
                "kp_range": kp_range,
                "kd_range": kd_range,
            },
        )

    if ENABLE_MASS_INERTIA_RANDOMIZATION:
        _mi_lo, _mi_hi = MASS_INERTIA_RANDOMIZATION_RANGE
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                "alpha_range": (math.log(_mi_lo) / 2.0, math.log(_mi_hi) / 2.0),
            },
        )

    if ENABLE_JOINT_FRICTION_RANDOMIZATION:
        cfg.events["randomize_joint_friction"] = EventTermCfg(
            func=microduck_mdp.randomize_bam_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "scale_range": JOINT_FRICTION_RANDOMIZATION_RANGE,
            },
        )

    if ENABLE_ARMATURE_RANDOMIZATION:
        cfg.events["randomize_armature"] = EventTermCfg(
            func=dr.joint_armature,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                "operation": "scale",
                "ranges": ARMATURE_RANDOMIZATION_RANGE,
            },
        )

    # ── Terrain: flat ─────────────────────────────────────────────────────────
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    # ── Curriculum ────────────────────────────────────────────────────────────
    del cfg.curriculum["terrain_levels"]
    del cfg.curriculum["command_vel"]

    # Smoothness comes in only once the glide exists (see the notes: taxing a
    # skill before it is discovered makes standing still the optimum).
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0,         "weight": -0.3},
                {"step": 400 * 24,  "weight": -0.8},
                {"step": 800 * 24,  "weight": -1.2},
            ],
        },
    )

    return cfg


# ── RL runner config ──────────────────────────────────────────────────────────

MicroduckMoonwalkRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,  # the normalizer is baked into the ONNX by scripts/export.py
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=PpoWithSymmetryCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=SYMMETRY_CFG if ENABLE_SYMMETRY else None,
    ),
    wandb_project="mjlab_microduck",
    experiment_name="moonwalk",
    run_name="moonwalk",
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=20_000,
)
