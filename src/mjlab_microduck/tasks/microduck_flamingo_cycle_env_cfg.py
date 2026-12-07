"""Microduck *flamingo cycle* task — stand → one foot → stand, both sides, one policy.

Stage 2 of docs/superpowers/specs/2026-08-28-flamingo-design.md, built as a
CONTROLLER-DRIVEN posture command rather than a fixed phase clock (the user
wants to choose when to lift and when to come back, like a button):

    twist command slots = [flamingo_flag, side, 0]
        flag ∈ {0, 1}    0 = stand on two feet (HOME), 1 = stand on one foot
        side ∈ {-1, +1}  +1 = RIGHT foot is the stance foot (left lifted), -1 = LEFT

The command term (``FlamingoCommand``) flips the flag at random dwell times and
keeps an internal slewed blend α (0 = STAND target, 1 = FLAMINGO target,
``RAMP_S`` per full transition) that the shaping rewards track — the SitStand
idiom. The OBS is the raw [flag, side, 0], so a runtime just writes the flag.

Sequencing comes from α-gating, not from a script:
  * CoM target slides from the midpoint of the feet to the stance foot (leader)
  * the swing-foot contact flips from rewarded (α < 0.4) to taxed (α > 0.9)
  * the swing-foot clearance is only asked for once α > 0.6
  * pose / trunk-lean targets are linear blends HOME ↔ FLAMINGO(side)
Coming back down is the same thing in reverse. "Pushed too hard on one foot":
the swing-foot touchdown is a cheap tax and never terminal, staying upright is
worth far more, so stepping down and re-lifting is the trained answer; the
controller can also just drop the flag.

Spawn buckets (``set_flamingo_cycle_state``): in the pose of the commanded side
(``IN_POSE_PROB``, ramped 0.6 → 0.3) or standing at HOME; the flag is drawn
independently → all four spawn × command combinations, incl. "lower from a
static hold" and "hold what you are doing".

Everything else (DR, obs noise/delays, pushes, regularisers, PPO) is the
stage-1 env's, imported from microduck_flamingo_env_cfg.
"""

import math
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    RewardTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_flamingo_env_cfg import (
    FLAMINGO_BASE_PITCH,
    FLAMINGO_BASE_ROLL,
    FLAMINGO_GRAVITY_B,
    FLAMINGO_POSE,
    FLAMINGO_Z,
    NUM_STEPS_PER_ENV,
    STANCE_SIDE_TILT_THRESHOLD,
    MicroduckFlamingoRlCfg,
    make_microduck_flamingo_env_cfg,
)

EPISODE_LENGTH_S = 10.0
# Dwell time in each posture before the flag may flip (must exceed RAMP_S).
POSTURE_DWELL_S = (2.5, 5.0)
# α traverses STAND ↔ FLAMINGO in this many seconds. 1.5 s left the duck on
# BOTH feet for the first 0.72 s of the published clip (measured on the site
# replay: 20/151 frames with both soles down) — the swing foot cannot be
# asked up before the weight has shifted, but 1.5 s is long enough that the
# clip reads as "two feet" long after the command changed. 1.0 s is the
# shortest ramp that still lets the CoM slide onto the stance foot first;
# the reward gates below (lo/hi) were moved with it.
RAMP_S = 1.0
FLAMINGO_PROB = 0.6      # probability a resample commands ONE foot
IN_POSE_PROB = 0.6       # spawn bucket: in the one-foot pose (ramped down by curriculum)
ZERO_SIDE_PROB = 0.5     # P(observed side = 0 | stand): trains the runtime's all-zero idle command

# Swing-foot clearance target — measured, not guessed (2026-12-08).
#
# The published XL330 policy (run 2026-12-05_23-34-21, ckpt 2999) held the
# swing sole only 1.9 cm above the floor, and kept BOTH soles down for the
# first 0.72 s of the site replay (20/151 frames). Two reasons, both visible
# in the reward gates below:
#
# 1. The contact tax only reached full strength at α ≥ 0.9, i.e. 1.35 s into
#    the 1.5 s ramp — so for most of the transition the policy was paid to
#    keep the swing foot down. Engagement is moved to α ≥ 0.45.
# 2. The clearance target was 0.10 m on the foot SITE, while the pose holds
#    that same site at 0.197 m. A Gaussian centred at 0.10 ± 0.06 therefore
#    paid MORE for the 3 cm the policy actually reached (0.26) than for the
#    pose it was asked to hold (0.07) — the reward was fighting the pose, and
#    the policy parked the foot low, where the reward was cheapest. The target
#    is now the pose's own height, so clearance and pose_track agree.
#
# With the pose's own height as the target the foot is unmistakably off the
# ground (the sole ends ~2.4 cm below the site), which is what "stand on one
# foot" has to look like.
SWING_CLEAR_TARGET_Z = 0.17
SWING_CLEAR_STD = 0.05
# The SHAPE of the clearance reward.
#
# "gaussian" is what the published HD-1910 flamingo was trained with. It peaks
# at the target, so its gradient collapses near the floor: 0.0025 /m at z = 5 mm
# against 16.7 /m at z = 140 mm (factor 6700). A foot that hovers a centimetre
# above the floor therefore feels nothing for climbing — and `commanded_support`
# paid the full 0.5 for it, because "off the floor" and "10 mm up" are the same
# thing to a contact sensor. Measured on the HD-1910 run of 2026-12-08: the
# swing foot sat at 5.5 mm at it 800 and 10.5 mm at it 1300 on one side, while
# the mirrored side reached 163 mm — a local optimum the Gaussian cannot leave.
#
# "ramp" is linear from the floor up to the target (gradient 1/target = 5.9 /m
# everywhere below it, i.e. 2400x more pull at 5 mm than the Gaussian gives)
# and flat above it, so the hover-at-1-cm optimum stops being one.
SWING_CLEAR_SHAPE = "ramp"
# The success bonus now asks for the swing foot to be CLEARLY up (site height),
# not merely "not in contact". 0.06 m on the site is ~3.6 cm of sole clearance
# — well below the 0.163 m the good side reaches and well above the 0.0105 m
# the stuck one reaches.
SWING_CLEAR_MIN_SUPPORT_Z = 0.06
# The contact tax and the clearance reward both engage earlier in the ramp,
# so the lift starts with the weight shift instead of after it.
SWING_CONTACT_LO = 0.0
SWING_CONTACT_HI = 0.45
SWING_CLEAR_LO = 0.25
SWING_CLEAR_HI = 0.7
MAX_PUSH = 0.15          # m/s, final push stage (0.25 broke stage 1, see curricula)
MAX_ACTION_RATE_W = -0.5
HARD_PUSH = 0.25         # hard variant: extra push stage
HARD_PUSH_IT = 1400

# The length of the run this env's curricula are written for. The difficulty
# curve is the same one the 3000-iter run used, stretched over a longer run:
# the stages below are FRACTIONS of it, so a longer run spends more iterations
# at each difficulty instead of plateauing at the last stage.
TOTAL_ITERS = 4500
REFERENCE_ITERS = 3000


def mirror_pose(pose: list) -> list:
    """Left-stance pose from the right-stance one. The MJCF's right-leg joint
    axes are the negatives of the left-leg ones (HOME: left_hip_pitch −0.458,
    right_hip_pitch +0.458), so mirroring = swap legs and negate every leg
    joint; the head chain negates yaw and roll. Verified 2026-08-29 with
    notes/tools/duck_pose.py: identical 1.20 cm CoM margin on both sides."""
    left_leg = [-v for v in pose[9:14]]
    right_leg = [-v for v in pose[0:5]]
    head = [pose[5], pose[6], -pose[7], -pose[8]]
    return [float(v) + 0.0 for v in left_leg + head + right_leg]


FLAMINGO_POSE_RIGHT = list(FLAMINGO_POSE)
FLAMINGO_POSE_LEFT = mirror_pose(FLAMINGO_POSE)
FLAMINGO_GRAVITY_RIGHT = tuple(FLAMINGO_GRAVITY_B)
FLAMINGO_GRAVITY_LEFT = (FLAMINGO_GRAVITY_B[0], -FLAMINGO_GRAVITY_B[1], FLAMINGO_GRAVITY_B[2])


def make_microduck_flamingo_cycle_env_cfg(play: bool = False, hard: bool = False, gentle: bool = False) -> ManagerBasedRlEnvCfg:
    """``hard``: run-2 variant — pushes ramp on to HARD_PUSH m/s at HARD_PUSH_IT
    (run 1 topped out at 0.15 and fell, rather than stepping down, for pushes
    ≥ 0.18 m/s backward / toward the stance side in the CPU stress test).
    ``gentle``: run-3 pacing for a 3000-it run — both cycle runs stepped DOWN in
    reward / episode length at the in-pose 0.4 → 0.3 spawn step (it 1200) and
    at the 0.25 m/s stage (it 1400); spread the spawn ramp over 2100 it, pushes
    0.08 / 0.15 at it 600 / 1200 and (with ``hard``) 0.25 at it 2400."""
    cfg = make_microduck_flamingo_env_cfg(play=play)
    cfg.episode_length_s = EPISODE_LENGTH_S

    feet_sensor = "feet_ground_contact"
    left_site = SceneEntityCfg("robot", site_names=["left_foot"])
    right_site = SceneEntityCfg("robot", site_names=["right_foot"])

    # ── Rewards: drop the stage-1 (right-only, ungated) task terms ───────────
    for name in (
        "com_over_stance_foot", "stance_foot_grounded", "swing_foot_clear",
        "swing_foot_touch", "pose_flamingo", "gravity_flamingo", "stillness",
        "stance_side_tilt",
    ):
        cfg.rewards.pop(name, None)

    cfg.rewards["com_target"] = RewardTermCfg(
        func=microduck_mdp.fl_com_target, weight=3.0,
        params={"command_name": "twist", "left_cfg": left_site, "right_cfg": right_site, "std": 0.03},
    )
    cfg.rewards["stance_foot_grounded"] = RewardTermCfg(
        func=microduck_mdp.fl_stance_foot_grounded, weight=1.0,
        params={"command_name": "twist", "sensor_name": feet_sensor},
    )
    # +1 in stand, −1 on one foot (mixed sign by design; see mdp docstring).
    cfg.rewards["swing_foot_contact"] = RewardTermCfg(
        func=microduck_mdp.fl_swing_foot_contact, weight=0.5,
        params={"command_name": "twist", "sensor_name": feet_sensor,
                "lo": SWING_CONTACT_LO, "hi": SWING_CONTACT_HI},
    )
    cfg.rewards["swing_foot_clear"] = RewardTermCfg(
        func=microduck_mdp.fl_swing_foot_clear, weight=1.5,
        params={"command_name": "twist", "left_cfg": left_site, "right_cfg": right_site,
                "sensor_name": feet_sensor, "target": SWING_CLEAR_TARGET_Z, "std": SWING_CLEAR_STD,
                "lo": SWING_CLEAR_LO, "hi": SWING_CLEAR_HI, "shape": SWING_CLEAR_SHAPE},
    )
    cfg.rewards["pose_track"] = RewardTermCfg(
        func=microduck_mdp.fl_pose_track, weight=1.5,
        params={"command_name": "twist", "pose_right": FLAMINGO_POSE_RIGHT,
                "pose_left": FLAMINGO_POSE_LEFT, "std": 0.5, "mid_attenuation": 0.75},
    )
    cfg.rewards["gravity_track"] = RewardTermCfg(
        func=microduck_mdp.fl_gravity_track, weight=2.0,
        params={"command_name": "twist", "gravity_right": FLAMINGO_GRAVITY_RIGHT,
                "gravity_left": FLAMINGO_GRAVITY_LEFT, "std": 0.15},
    )
    cfg.rewards["stillness"] = RewardTermCfg(
        func=microduck_mdp.fl_stillness, weight=1.0,
        params={"command_name": "twist", "sensor_name": feet_sensor, "std": 2.0},
    )
    # ≤ 0 → POSITIVE weight.
    cfg.rewards["stance_side_tilt"] = RewardTermCfg(
        func=microduck_mdp.fl_stance_side_tilt, weight=4.0,
        params={"command_name": "twist", "threshold": STANCE_SIDE_TILT_THRESHOLD},
    )
    # Success indicator, and now an actual term: "the commanded support state is
    # realised" — one foot down and the other up in flamingo, both feet down in
    # stand. It was a log-only diagnostic (weight 1e-3) while the swing foot
    # only had to clear the ground by a hair, so nothing paid for the posture
    # the policy is named after. Weight 0.5 makes the conjunction pay: the
    # stance foot down AND the swing foot up.
    #
    # ``min_clearance`` is what stops "a hair" from counting: the contact
    # sensor cannot tell a foot that hovers 10 mm above the floor from one held
    # at 16 cm, and the HD-1910 flamingo used exactly that to collect the
    # success bonus without ever lifting the foot (measured 2026-12-08).
    cfg.rewards["commanded_support"] = RewardTermCfg(
        func=microduck_mdp.fl_single_support_success, weight=0.5,
        params={"command_name": "twist", "sensor_name": feet_sensor,
                "left_cfg": left_site, "right_cfg": right_site,
                "min_clearance": SWING_CLEAR_MIN_SUPPORT_Z},
    )

    # ── Command: posture flag + side in the twist slots ───────────────────────
    command = cfg.commands["twist"]
    command.resampling_time_range = POSTURE_DWELL_S
    # Local VelocityCommandCommandOnlyCfg gained turn_in_place_min_frac after this
    # branch was written; FlamingoCommand overrides _resample_command/_update_command,
    # so turn-in-place is unused here. Drop both keys and fail loudly on any other
    # field FlamingoCommandCfg does not carry.
    base_kwargs = {k: v for k, v in vars(command).items() if k not in ("rel_turn_in_place_envs", "turn_in_place_min_frac")}
    _foreign = sorted(set(base_kwargs) - set(microduck_mdp.FlamingoCommandCfg.__dataclass_fields__))
    if _foreign:
        raise ValueError("flamingo cycle: command fields unknown to FlamingoCommandCfg: %s" % _foreign)
    cfg.commands["twist"] = microduck_mdp.FlamingoCommandCfg(
        **{**base_kwargs, "flamingo_prob": FLAMINGO_PROB, "ramp_s": RAMP_S,
           "zero_side_prob": ZERO_SIDE_PROB}
    )

    # ── Spawn: in-pose (either side) or standing; flag drawn by the command ───
    cfg.events.pop("set_flamingo_state", None)
    cfg.events["set_flamingo_cycle_state"] = EventTermCfg(
        func=microduck_mdp.set_flamingo_cycle_state,
        mode="reset",
        params={
            "pose_right": FLAMINGO_POSE_RIGHT,
            "pose_left": FLAMINGO_POSE_LEFT,
            "base_roll": FLAMINGO_BASE_ROLL,
            "base_pitch": FLAMINGO_BASE_PITCH,
            "z_min": FLAMINGO_Z,
            "z_max": FLAMINGO_Z + 0.01,
            "command_name": "twist",
            "tilt_noise": math.radians(3.0),
            "joint_noise_std": 0.05,
            "in_pose_prob": IN_POSE_PROB,
            "standing_z_min": 0.11,
            "standing_z_max": 0.12,
        },
    )

    # ── Curricula: transitions are harder than the hold → later ramps ─────────
    # Lesson from stage-1 run flamingo-s1-long (2026-08-29): the 0.25 m/s push
    # stage (it 1000) on top of the −1.0 action-rate tax halved the reward and
    # the policy never recovered (jittery, saturated actions). Pushes stop at
    # MAX_PUSH and the smoothness tax at MAX_ACTION_RATE_W here.
    #
    # The stage boundaries below are the 3000-iter schedule scaled to
    # TOTAL_ITERS: a longer run spends proportionally longer at each
    # difficulty instead of sitting at the last stage from it 1400 on. The
    # scaling keeps the SHAPE of the curve, which is what the earlier runs
    # were tuned against.
    def _stage(iters: int) -> int:
        """A stage boundary, stretched from the 3000-iter reference run."""
        return int(round(iters * TOTAL_ITERS / REFERENCE_ITERS)) * NUM_STEPS_PER_ENV

    cfg.curriculum["push_magnitude"].params["push_stages"] = [
        {"step": 0,                         "velocity_range": {"x": (0.0, 0.0),    "y": (0.0, 0.0)}},
        {"step": _stage(500),               "velocity_range": {"x": (-0.08, 0.08), "y": (-0.08, 0.08)}},
        {"step": _stage(1000),              "velocity_range": {"x": (-MAX_PUSH, MAX_PUSH), "y": (-MAX_PUSH, MAX_PUSH)}},
    ] + ([{"step": _stage(HARD_PUSH_IT), "velocity_range": {"x": (-HARD_PUSH, HARD_PUSH), "y": (-HARD_PUSH, HARD_PUSH)}}] if hard else [])
    cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
        {"step": 0,                         "weight": -0.1},
        {"step": _stage(600),               "weight": MAX_ACTION_RATE_W},
    ]
    cfg.curriculum["torque_rate_weight"].params["weight_stages"] = [
        {"step": 0,                         "weight": 0.0},
        {"step": _stage(800),               "weight": -1e-3},
    ]
    cfg.curriculum["com_std"].params["reward_name"] = "com_target"
    cfg.curriculum["com_std"].params["param_stages"] = [
        {"step": 0,                         "params": {"std": 0.03}},
        {"step": _stage(700),               "params": {"std": 0.02}},
    ]
    cfg.curriculum["in_pose_prob"] = CurriculumTermCfg(
        func=microduck_mdp.event_param_curriculum,
        params={
            "event_name": "set_flamingo_cycle_state",
            "param_stages": [
                {"step": 0,                        "params": {"in_pose_prob": 0.6}},
                {"step": _stage(600),               "params": {"in_pose_prob": 0.4}},
                {"step": _stage(1200),              "params": {"in_pose_prob": 0.3}},
            ],
        },
    )
    if gentle:
        cfg.curriculum["in_pose_prob"].params["param_stages"] = [
            {"step": 0,                        "params": {"in_pose_prob": 0.6}},
            {"step": _stage(700),              "params": {"in_pose_prob": 0.5}},
            {"step": _stage(1400),             "params": {"in_pose_prob": 0.4}},
            {"step": _stage(2100),             "params": {"in_pose_prob": 0.3}},
        ]
        cfg.curriculum["push_magnitude"].params["push_stages"] = [
            {"step": 0,                        "velocity_range": {"x": (0.0, 0.0),    "y": (0.0, 0.0)}},
            {"step": _stage(600),              "velocity_range": {"x": (-0.08, 0.08), "y": (-0.08, 0.08)}},
            {"step": _stage(1200),             "velocity_range": {"x": (-MAX_PUSH, MAX_PUSH), "y": (-MAX_PUSH, MAX_PUSH)}},
        ] + ([{"step": _stage(2400), "velocity_range": {"x": (-HARD_PUSH, HARD_PUSH), "y": (-HARD_PUSH, HARD_PUSH)}}] if hard else [])
    return cfg


MicroduckFlamingoCycleRlCfg: RslRlOnPolicyRunnerCfg = deepcopy(MicroduckFlamingoRlCfg)
MicroduckFlamingoCycleRlCfg.experiment_name = "flamingo_cycle"
MicroduckFlamingoCycleRlCfg.run_name = "flamingo_cycle"
# The curricula above are written for TOTAL_ITERS, so the runner's own cap has
# to match it: a run stopped earlier would never reach the last stage, and one
# allowed to run longer would sit at the final stage with nothing left to
# learn.
MicroduckFlamingoCycleRlCfg.max_iterations = TOTAL_ITERS
