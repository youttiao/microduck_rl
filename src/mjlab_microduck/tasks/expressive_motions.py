"""Expressive body motions (2026-10-28): smooth phase-indexed references for the Expressive task family.

Each motion is a one-shot of duration T seconds, driven like the ground pick by a phase (command =
[cos 2πφ, sin 2πφ, 0]); it starts from and ends in the normal standing pose (every reference channel is 0
at φ = 0 and back to 0 before the settle, which is at the end).

**The phase the policy sees is the ROBOT's phase.** The daemon drives it at `[policy] ground_pick_period`
and hands the policy back at φ = 0.7 — there is no config key for the hand-back
(`robotd-params`' `DEFAULT_GROUND_PICK_END_PHASE`; upstream's own `scripts/infer_policy.py` stops at
`new_phase >= 0.7`). So:

* the phase period is P = T / 0.7, not T — with P, the phase reaches 0.7 exactly when the move is over;
* the motion's CONTENT is laid out over the first 70% of the phase (`t = φ · P`), so the whole move
  fits in the window the robot plays and the last 30% of the phase is empty;
* everything that used to be a fraction of the cycle — the settle gate's threshold and width — is
  rescaled by the same 0.7, which keeps every motion's wall-clock timing exactly as it was.

Training and the robot then agree on the phase at every wall-clock instant, which is the whole point:
the policy has to see the same φ at the same moment on the robot as it did in training.

Reference channels (REF_CHANNELS, offsets from the standing pose):
    roll, pitch      trunk orientation (ZYX Euler of trunk_base, rad). pitch > 0 = nose DOWN (bow), < 0 = chest out.
                     roll > 0 = right side down.
    yaw              trunk yaw relative to the heading at the start of the motion (rad), > 0 = turn LEFT.
    dz               trunk height offset (m): root z - mean foot-site z, minus its HOME value (STAND_HEIGHT).
                     HOME is near full leg extension: only ~+3 mm is reachable upward, a squat goes to ~-15 mm.
    neck_pitch       > 0 = neck back / head high      (HOME 0.349, range [-1.571, 1.047])
    head_pitch       > 0 = nod down (chin down)        (HOME 0.349, range [-1.571, 1.571])
    head_yaw         > 0 = look LEFT                   (HOME 0, range ±2.967)
    head_roll        tilt                              (HOME 0, range ±0.436)

A channel is a sum of components  amp · E(t) · W(t):
    E = cosine-eased trapezoid envelope (0 before t0, rises to 1 at t1, holds to t2, falls to 0 at t3),
    W = 1 (static offset) or sin(2π f (t - t0) + ph) (oscillation), so every reference is C1 (no jumps).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

REF_CHANNELS = ("roll", "pitch", "yaw", "dz", "neck_pitch", "head_pitch", "head_yaw", "head_roll")
CH = {n: i for i, n in enumerate(REF_CHANNELS)}
HEAD_JOINTS = ("neck_pitch", "head_pitch", "head_yaw", "head_roll")
# root z - mean(left_foot, right_foot site z) when standing on HOME targets: FK gives 0.1171, the BAM servos sag
# ~2 mm under the weight (measured in the env, 2026-10-28), so the zero of the dz channel is the settled stand.
STAND_HEIGHT = 0.1152

#: Where the daemon hands a phase policy back. `robotd-params`' DEFAULT_GROUND_PICK_END_PHASE;
#: upstream's own rehearsal script stops at `new_phase >= 0.7`; the official policy set's
#: `alpha_ground_pick` is a 2.8 s move inside a 4 s phase — exactly 70%. There is no config key
#: for it, so it is 0.7, always.
END_PHASE = 0.7


@dataclass(frozen=True)
class Comp:
    ch: str
    amp: float
    env: tuple            # (t0, t1, t2, t3) seconds
    freq: float = 0.0     # Hz; 0 = static offset
    ph: float = 0.0       # oscillation phase at t0 (rad)


@dataclass(frozen=True)
class Motion:
    name: str
    period: float                       # T (s) — the CONTENT's own duration
    comps: tuple
    note: str = ""
    settle_from: float = 0.88           # fraction of the content at which the legs are pulled back to HOME
    settle_ramp: float = 0.04           # width of that gate, as a fraction of the content
    extra: dict = field(default_factory=dict)

    @property
    def phase_period(self) -> float:
        """P = T / 0.7 — the phase period, which is what the ROBOT is configured with.

        The daemon advances the phase by `dt / ground_pick_period` and hands the policy back at
        φ = 0.7, so the move has to fit in the first 70% of the cycle and still take T seconds.
        That is P = T / 0.7, and the training env has to use the same number: the policy has to
        see the same φ at the same wall-clock instant in training as it will on the robot.
        """
        return self.period / END_PHASE

    @property
    def settle_phase(self) -> float:
        """Where the settle gate opens, in the phase convention the robot plays (φ of the cycle)."""
        return END_PHASE * self.settle_from

    @property
    def settle_ramp_phase(self) -> float:
        """The gate's width in the same convention — its wall-clock duration is unchanged."""
        return END_PHASE * self.settle_ramp


def _E(t: torch.Tensor, t0, t1, t2, t3) -> torch.Tensor:
    up = 0.5 - 0.5 * torch.cos(math.pi * torch.clamp((t - t0) / max(t1 - t0, 1e-6), 0.0, 1.0))
    dn = 0.5 + 0.5 * torch.cos(math.pi * torch.clamp((t - t2) / max(t3 - t2, 1e-6), 0.0, 1.0))
    return up * dn


def reference(motion: Motion, phi: torch.Tensor) -> torch.Tensor:
    """(N,) phase -> (N, 8) reference offsets in REF_CHANNELS order."""
    if isinstance(motion, DataMotion):
        return _data_interp(motion, phi, 0)
    t = phi * motion.phase_period
    out = torch.zeros(phi.shape[0], len(REF_CHANNELS), device=phi.device, dtype=phi.dtype)
    for c in motion.comps:
        e = _E(t, *c.env)
        w = 1.0 if c.freq == 0.0 else torch.sin(2 * math.pi * c.freq * (t - c.env[0]) + c.ph)
        out[:, CH[c.ch]] += c.amp * e * w
    return out


def bound(motion: Motion, ch: str) -> float:
    """Upper bound of |reference| on a channel (sum of |amp|; the table's max |value| for a data motion)."""
    if isinstance(motion, DataMotion):
        return float(_data_table(motion, torch.device("cpu"), torch.float64)[1][:, CH[ch]].abs().max())
    return sum(abs(c.amp) for c in motion.comps if c.ch == ch)


# ── The motions ──────────────────────────────────────────────────────────────
PI2 = math.pi / 2

# 1. SASSY (priority): bow a little to show the tail, then wiggle it: trunk yaw ±0.22 coupled IN PHASE with a hip-level
# roll ±0.07 at 2.5 Hz (tail swings right while the right side dips -> reads as a booty wiggle from behind and 3/4),
# over a small crouch so one leg can shorten. The head looks back over the LEFT shoulder (yaw +0.6) tilted (roll +0.3)
# for the whole shake; then a sassy hold: chin up, chest up, head still tilted; back to stand.
SASSY = Motion("Sassy", 3.5, (
    # body: bow + crouch for the shake, then chest-up for the final pose
    Comp("pitch", 0.08, (0.10, 0.45, 2.30, 2.60)),
    Comp("pitch", -0.05, (2.40, 2.65, 2.95, 3.20)),
    Comp("dz", -0.006, (0.10, 0.45, 2.30, 2.60)),
    Comp("yaw", 0.22, (0.30, 0.65, 2.15, 2.50), freq=2.5),
    Comp("roll", 0.07, (0.30, 0.65, 2.15, 2.50), freq=2.5),
    # head: looking back over the shoulder, tilted, the whole time; chin up in the final hold
    Comp("head_yaw", 0.6, (0.10, 0.50, 2.90, 3.20)),
    Comp("head_roll", 0.3, (0.10, 0.50, 2.90, 3.20)),
    Comp("head_pitch", -0.25, (2.30, 2.60, 2.95, 3.20)),
    Comp("neck_pitch", 0.12, (2.30, 2.60, 2.95, 3.20)),
), note="booty wiggle 2.5 Hz (yaw+roll in phase) over a bow, head over the left shoulder; chin-up hold",
   settle_from=0.92)

# 2. PROUD / puff-up: chest out (pitch back), the little height there is, head high and chin up; hold; a small settle nod.
PROUD = Motion("Proud", 3.0, (
    Comp("pitch", -0.14, (0.15, 0.85, 2.00, 2.55)),
    Comp("pitch", 0.04, (1.95, 2.10, 2.10, 2.35)),            # settle: a small forward dip as the chest comes down
    Comp("dz", 0.002, (0.15, 0.85, 2.00, 2.55)),
    Comp("neck_pitch", 0.25, (0.15, 0.85, 2.00, 2.55)),
    Comp("head_pitch", -0.30, (0.25, 0.95, 2.00, 2.55)),
    Comp("head_pitch", 0.08, (1.95, 2.10, 2.10, 2.40)),       # settle nod
), note="chest out, head high, chin up; hold; small settle")

# 3. SHY / bashful: small crouch, hunch forward, slow body twist side to side (kid twisting, 0.8 Hz), head down and
# turned away. Head-forward shallow (head mass forward makes the real duck step).
SHY = Motion("Shy", 3.5, (
    Comp("dz", -0.008, (0.15, 0.80, 2.75, 3.20)),
    Comp("pitch", 0.07, (0.15, 0.80, 2.75, 3.20)),
    Comp("yaw", 0.15, (0.50, 0.90, 2.45, 2.95), freq=0.8),
    Comp("head_pitch", 0.30, (0.15, 0.80, 2.75, 3.20)),
    Comp("neck_pitch", -0.10, (0.15, 0.80, 2.75, 3.20)),
    Comp("head_yaw", -0.50, (0.20, 0.90, 2.75, 3.20)),
    Comp("head_roll", 0.15, (0.20, 0.90, 2.75, 3.20)),
), note="crouch, hunch, slow 0.8 Hz twist, head down and turned away", settle_from=0.92)

# 4. EXCITED bounce: small squats at 3 Hz (dz from 0 to -12 mm), feet planted, head bobbing in sync, looking up.
EXCITED = Motion("Excited", 3.0, (
    Comp("dz", -0.006, (0.15, 0.45, 2.25, 2.60)),
    Comp("dz", 0.006, (0.15, 0.45, 2.25, 2.60), freq=3.0, ph=PI2),   # -0.006 + 0.006 cos: 0 .. -12 mm
    Comp("head_pitch", -0.10, (0.15, 0.45, 2.25, 2.60)),
    Comp("head_pitch", 0.10, (0.15, 0.45, 2.25, 2.60), freq=3.0, ph=-PI2),  # nod down at the squat bottom
    Comp("neck_pitch", 0.10, (0.15, 0.45, 2.25, 2.60)),
), note="3 Hz squats 0..-12 mm, head bobbing in sync, looking up")

# 5. GIGGLE: belly laugh, a fast small trunk shake (pitch ±0.04, roll ±0.03 at 5 Hz, 90° apart: a little circle)
# while leaning back with the head tossed back and bobbing.
GIGGLE = Motion("Giggle", 2.5, (
    Comp("pitch", -0.05, (0.10, 0.40, 1.70, 2.00)),
    Comp("pitch", 0.04, (0.25, 0.45, 1.60, 1.90), freq=5.0),
    Comp("roll", 0.03, (0.25, 0.45, 1.60, 1.90), freq=5.0, ph=PI2),
    Comp("head_pitch", -0.25, (0.10, 0.40, 1.75, 2.05)),
    Comp("head_pitch", 0.06, (0.25, 0.45, 1.60, 1.90), freq=5.0),
    Comp("neck_pitch", 0.15, (0.10, 0.40, 1.75, 2.05)),
), note="5 Hz pitch/roll shake, leaning back, head tossed back")

# 6. HMPH turn-away (my pick): snap the trunk away on planted feet (yaw -0.35: the hip yaws allow ~0.43, a true
# quarter turn needs a step), nose in the air, head turned further away, a small chin flick; hold; turn back.
HMPH = Motion("Hmph", 3.5, (
    Comp("yaw", -0.35, (0.15, 0.55, 2.40, 3.00)),
    Comp("roll", -0.04, (0.15, 0.55, 2.40, 3.00)),
    Comp("pitch", -0.05, (0.15, 0.55, 2.40, 3.00)),
    Comp("head_yaw", -0.50, (0.20, 0.55, 2.40, 3.00)),
    Comp("head_pitch", -0.25, (0.20, 0.55, 2.40, 3.00)),
    Comp("head_pitch", -0.10, (0.95, 1.10, 1.10, 1.40)),       # "hmph" chin flick
    Comp("neck_pitch", 0.15, (0.20, 0.55, 2.40, 3.00)),
    Comp("head_roll", -0.15, (0.20, 0.55, 2.40, 3.00)),
), note="trunk turned away on planted feet, nose up, chin flick, back")

MOTIONS = {m.name: m for m in (SASSY, PROUD, SHY, EXCITED, GIGGLE, HMPH)}


# ── Round 2 (2026-10-28 night, notes/expressive/LEDGER.md "Round 2") ────────────────────────────────────────────────
# Round 1 eval: the oscillations barely appeared (Sassy wiggle x0.37 and out of phase, Giggle shake x0.19, Excited
# sagged instead of bouncing), Hmph parked the left hip yaw on its stop, and the stand net stepped at the hand-back.
# Round 2 references: slower / feasible oscillations, Hmph turns -18°, and EVERY envelope closes (value AND
# velocity 0, the cosine envelope has zero slope at t3) by φ ≤ R2_END_PHI, then a still stand until the hand-back.
# Registered as Mjlab-Expressive-<Name>-R2-MicroDuck (motion key "<Name>-R2"), trained from scratch.
R2_END_PHI = 0.87

SASSY_R2 = Motion("Sassy", 3.5, (
    Comp("pitch", 0.08, (0.10, 0.45, 2.15, 2.45)),
    Comp("pitch", -0.05, (2.30, 2.50, 2.75, 3.00)),
    Comp("dz", -0.006, (0.10, 0.45, 2.15, 2.45)),
    Comp("yaw", 0.22, (0.30, 0.65, 1.95, 2.30), freq=2.0),      # 2 Hz: 4 swings of the tail
    Comp("roll", 0.07, (0.30, 0.65, 1.95, 2.30), freq=2.0),     # in phase with the yaw
    Comp("head_yaw", 0.6, (0.10, 0.50, 2.70, 3.00)),
    Comp("head_roll", 0.3, (0.10, 0.50, 2.70, 3.00)),
    Comp("head_pitch", -0.25, (2.25, 2.50, 2.75, 3.00)),
    Comp("neck_pitch", 0.12, (2.25, 2.50, 2.75, 3.00)),
), note="r2: booty wiggle 2.0 Hz (yaw ±0.22 + roll ±0.07 in phase) over a bow, head over the left shoulder; chin-up hold",
   settle_from=0.88)

PROUD_R2 = Motion("Proud", 3.0, PROUD.comps, note="r2: " + PROUD.note, settle_from=0.88)   # ends at φ 0.85 already

SHY_R2 = Motion("Shy", 3.5, (
    Comp("dz", -0.008, (0.15, 0.80, 2.55, 3.00)),
    Comp("pitch", 0.07, (0.15, 0.80, 2.55, 3.00)),
    Comp("yaw", 0.15, (0.50, 0.90, 2.25, 2.75), freq=0.8),
    Comp("head_pitch", 0.30, (0.15, 0.80, 2.55, 3.00)),
    Comp("neck_pitch", -0.10, (0.15, 0.80, 2.55, 3.00)),
    Comp("head_yaw", -0.50, (0.20, 0.90, 2.55, 3.00)),
    Comp("head_roll", 0.15, (0.20, 0.90, 2.55, 3.00)),
), note="r2: crouch, hunch, slow 0.8 Hz twist, head down and turned away; ends at φ 0.86", settle_from=0.88)

EXCITED_R2 = Motion("Excited", 3.0, (
    Comp("dz", -0.007, (0.15, 0.45, 2.15, 2.55)),
    Comp("dz", 0.007, (0.15, 0.45, 2.15, 2.55), freq=2.5, ph=PI2),    # -0.007 + 0.007 cos: 0 .. -14 mm, 6 bounces
    Comp("head_pitch", -0.10, (0.15, 0.45, 2.15, 2.55)),
    Comp("head_pitch", 0.10, (0.15, 0.45, 2.15, 2.55), freq=2.5, ph=-PI2),
    Comp("neck_pitch", 0.10, (0.15, 0.45, 2.15, 2.55)),
), note="r2: 2.5 Hz squats 0..-14 mm (height-rate tracked), head bobbing in sync, looking up", settle_from=0.88)

GIGGLE_R2 = Motion("Giggle", 2.5, (
    Comp("pitch", -0.05, (0.10, 0.40, 1.70, 2.00)),
    Comp("roll", 0.08, (0.25, 0.45, 1.55, 1.85), freq=4.0),            # the shake: ±0.08 rad at 4 Hz
    Comp("head_pitch", -0.25, (0.10, 0.40, 1.75, 2.05)),
    Comp("head_pitch", 0.06, (0.25, 0.45, 1.55, 1.85), freq=4.0),
    Comp("neck_pitch", 0.15, (0.10, 0.40, 1.75, 2.05)),
), note="r2: 4 Hz roll shake ±0.08 (roll-rate tracked), leaning back, head tossed back", settle_from=0.88)

HMPH_R2 = Motion("Hmph", 3.5, (
    Comp("yaw", -math.radians(18.0), (0.15, 0.55, 2.40, 3.00)),       # -18°: off the hip-yaw stops
    Comp("roll", -0.04, (0.15, 0.55, 2.40, 3.00)),
    Comp("pitch", -0.05, (0.15, 0.55, 2.40, 3.00)),
    Comp("head_yaw", -0.50, (0.20, 0.55, 2.40, 3.00)),
    Comp("head_pitch", -0.25, (0.20, 0.55, 2.40, 3.00)),
    Comp("head_pitch", -0.10, (0.95, 1.10, 1.10, 1.40)),
    Comp("neck_pitch", 0.15, (0.20, 0.55, 2.40, 3.00)),
    Comp("head_roll", -0.15, (0.20, 0.55, 2.40, 3.00)),
), note="r2: trunk turned away -18° on planted feet, nose up, chin flick, back", settle_from=0.88)

MOTIONS_R2 = {m.name: m for m in (SASSY_R2, PROUD_R2, SHY_R2, EXCITED_R2, GIGGLE_R2, HMPH_R2)}
# Every motion by key: "Sassy" (round 1), "Sassy-R2" (round 2). The reward / obs functions look motions up here.
ALL_MOTIONS = {**MOTIONS, **{f"{k}-R2": v for k, v in MOTIONS_R2.items()}}
TRUNK_CHANNELS = ("roll", "pitch", "yaw", "dz")


def get_motion(key: str):
    if key in ALL_MOTIONS:
        return ALL_MOTIONS[key]
    return DATA_MOTIONS[key] if key in DATA_MOTIONS else STEP_MOTIONS[key]


def reference_rate(motion: Motion, phi: torch.Tensor, h: float = 0.002) -> torch.Tensor:
    """(N,) phase -> (N, 8) time derivative of the reference (units / s), central difference over ±h seconds
    (a data motion interpolates its stored analytic rates)."""
    if isinstance(motion, DataMotion):
        return _data_interp(motion, phi, 1)
    dphi = h / motion.phase_period
    return (reference(motion, phi + dphi) - reference(motion, phi - dphi)) / (2.0 * h)


def osc_channels(motion: Motion) -> tuple:
    """Trunk channels with an oscillating component (velocity-tracked in round 2; a data motion lists them)."""
    if isinstance(motion, DataMotion):
        return motion.rate_channels
    return tuple(ch for ch in TRUNK_CHANNELS if any(c.ch == ch and c.freq > 0.0 for c in motion.comps))


def peak_rate(motion: Motion, ch: str, n: int = 4001) -> float:
    phi = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    return float(reference_rate(motion, phi)[:, CH[ch]].abs().max())


# ── Data-driven motions (2026-10-29, notes/dodge): a 50 Hz table instead of envelopes ──────────────────────────────
# The dodge dance "Tremendous" (combo A, 110 BPM, 32 beats + tail, T = the music excerpt, 18.25 s) re-solved with
# BOTH FEET PLANTED on the stand footprint (notes/dodge/tools/planted_ref.py): every key pose keeps its trunk lean
# direction, face direction and head offset as far as a static CoM >= 10 mm inside the soles and the joint ranges
# allow; min-jerk snaps that arrive ON the beat; back to the stand (value and rate 0) before settle_from.
# File columns: t, the 8 REF_CHANNELS, then their analytic time derivatives d_<ch> (per s). Kept OUT of ALL_MOTIONS
# (its amplitudes exceed the small-motion test bounds); get_motion() finds it by key.
MOTION_DATA = Path(__file__).parent / "motion_data"


@dataclass(frozen=True)
class DataMotion:
    name: str
    period: float                       # T (s) = the table's duration (music excerpt)
    file: str                           # CSV in motion_data/
    trunk_scale: float = 1.0            # scales roll / pitch / yaw / dz (head channels untouched)
    note: str = ""
    settle_from: float = 0.982          # fraction of the content at which the legs are pulled back to HOME
    settle_ramp: float = 0.01           # width of that gate, as a fraction of the content (0.18 s at 18.25 s)
    rate_channels: tuple = ("roll", "pitch", "dz")   # trunk channels velocity-tracked
    comps: tuple = ()                   # no envelope components
    # v3 (2026-10-30, LEDGER "Tremendous v3"): bigger / more dynamic dance. None / defaults = the 1029 / r2 behaviour.
    hip_roll_range: float | None = None # training robot's hip roll range (+-rad); None = the export's +-0.384
    overspeed: float = 5.0              # joint_overspeed threshold (rad/s)
    v3: bool = False                    # trunk yaw in the wide kernel + yaw dev cost, wide dz kernel, linear settle cost

    @property
    def phase_period(self) -> float:
        """P = T / 0.7 — the phase period, which is what the ROBOT is configured with.

        The daemon advances the phase by `dt / ground_pick_period` and hands the policy back at
        φ = 0.7, so the move has to fit in the first 70% of the cycle and still take T seconds.
        That is P = T / 0.7, and the training env has to use the same number: the policy has to
        see the same φ at the same wall-clock instant in training as it will on the robot.
        """
        return self.period / END_PHASE

    @property
    def settle_phase(self) -> float:
        """Where the settle gate opens, in the phase convention the robot plays (φ of the cycle)."""
        return END_PHASE * self.settle_from

    @property
    def settle_ramp_phase(self) -> float:
        """The gate's width in the same convention — its wall-clock duration is unchanged."""
        return END_PHASE * self.settle_ramp


_DATA_CACHE: dict = {}


def _data_table(motion: DataMotion, device, dtype):
    """(dt, values (n, 8), rates (n, 8)) on device, trunk channels scaled."""
    key = (motion.file, motion.trunk_scale, str(device), dtype)
    if key not in _DATA_CACHE:
        a = np.loadtxt(MOTION_DATA / motion.file, delimiter=",", comments="#")
        s = np.ones(len(REF_CHANNELS))
        s[[CH[c] for c in TRUNK_CHANNELS]] = motion.trunk_scale
        _DATA_CACHE[key] = (float(a[1, 0] - a[0, 0]),
                            torch.as_tensor(a[:, 1:9] * s, device=device, dtype=dtype),
                            torch.as_tensor(a[:, 9:17] * s, device=device, dtype=dtype))
    return _DATA_CACHE[key]


def _data_interp(motion: DataMotion, phi: torch.Tensor, which: int) -> torch.Tensor:
    dt, *tabs = _data_table(motion, phi.device, phi.dtype)
    tab = tabs[which]
    x = torch.clamp(phi * motion.phase_period / dt, 0.0, tab.shape[0] - 1.0)
    i0 = torch.clamp(x.floor().long(), max=tab.shape[0] - 2)
    w = (x - i0.to(x.dtype)).unsqueeze(-1)
    return tab[i0] * (1.0 - w) + tab[i0 + 1] * w


_TREMENDOUS_NOTE = ("dodge dance A (Tremendous), feet planted on the stand footprint: slips / sways / limbos / dips "
                    "on every beat at 110 BPM, beak to the sky in bar 4 and at the end")
_V3_NOTE = ("dodge dance A (Tremendous) v3, feet planted: the same bars, bigger and more dynamic (notes/dodge/tools/"
            "planted_v3.py): side tilts +-22 deg on the real hip-roll range (r2: 14; the high-side shin meeting the trunk "
            "and the leg length stop it there), trunk twists +-12 deg, limbo lean -36 deg, a squash bounce bottoming ON "
            "every beat (dz to -22 mm, r2: -2.4), head hits (overshoot + settle) and chin nods on the beat, head yaw to "
            "+-0.74 rad, beak 61 deg up in the sky holds; back at the stand on beat 32 (17.45 s), still after")
# v3: the stand is reached at 17.4545 s (beat 32); settle_from 0.962 = 17.56 s, the gate is full from 17.74 s.
_V3 = dict(settle_from=0.962, rate_channels=("roll", "pitch", "yaw", "dz"), hip_roll_range=0.52, v3=True)
DATA_MOTIONS = {
    "DemoSway": DataMotion("DemoSway", 14.96, "demo_sway.csv", note="retargeted from human motion"),
    "Tremendous": DataMotion("Tremendous", 18.25, "tremendous_planted.csv", note=_TREMENDOUS_NOTE),
    "Tremendous-70": DataMotion("Tremendous", 18.25, "tremendous_planted.csv", trunk_scale=0.7,
                                note=_TREMENDOUS_NOTE + "; trunk channels x0.7, head unchanged (safer variant)"),
    "Tremendous-V3": DataMotion("Tremendous-V3", 18.25, "tremendous_v3.csv", note=_V3_NOTE, overspeed=7.0, **_V3),
    "Tremendous-V3-Bold": DataMotion("Tremendous-V3-Bold", 18.25, "tremendous_v3_bold.csv", overspeed=8.0,
                                     note=_V3_NOTE + "; BOLD: the same key poses, harder dynamics (design 6.5 / 8 rad/s, "
                                                     "ZMP allowed 35 mm out of the soles instead of 25, head hits 22 % "
                                                     "instead of 15 %, chin nods 0.16 rad instead of 0.12)", **_V3),
    # v4 = v3 polished after Rémi played v3 on the real duck; resumed from the v3 run (LEDGER "Tremendous v4").
    "Tremendous-V4": DataMotion("Tremendous-V4", 18.25, "tremendous_v4.csv", overspeed=7.0,
                                note=_V3_NOTE + "; V4 (notes/dodge/tools/planted_v4.py): bars 1-3, 7, 8 unchanged; a double "
                                                "hit on the two dings (8.50 / 8.64 s, frozen through the break), a head-bob "
                                                "groove opening the second half (chin down on the beat, the body rocking) "
                                                "and a bob-and-weave bar (dip / rise)", **_V3),
}


# ── STEPPING Tremendous (2026-10-30, branch dance-steps, notes/dodge/steps) ─────────────────────────────────────────
# Same dance (combo A, 110 BPM, T = 18.25 s) but the legs take REAL STEPS: one foot at a time lifts (18 mm clearance),
# moves, lands and stays put while loaded. Reference = notes/dodge/steps/tools/steps_ref.py: every recorded pose re-solved
# on its stance on the training model (full lean-back, trunk twist, legs >= 4 mm off the battery), whole-body IK every
# frame. 4 steps: the left foot steps back into limbo_L (beat 9) and home into sky_R (beat 12), the right foot back
# into limbo_R (beat 21) and home into slip_L (beat 24); the dips lunge over the front foot.
# File columns: t, the 8 REF_CHANNELS, their rates, then STEP_COLS (foot sites in the start frame, contact schedule,
# root xy). The step tables are used as DISPLACEMENTS from φ = 0 (robust to the spawn stance).
STEP_COLS = ("lf_x", "lf_y", "lf_yaw", "lf_z", "rf_x", "rf_y", "rf_yaw", "rf_z", "l_contact", "r_contact",
             "root_x", "root_y")
SC = {n: i for i, n in enumerate(STEP_COLS)}


@dataclass(frozen=True)
class StepMotion(DataMotion):
    """A data motion with a contact schedule and foot targets (the stepping dance)."""


_STEP_CACHE: dict = {}


def _step_table(motion: StepMotion, device, dtype):
    """(dt, (n, 12) table): foot / root xy as displacements from the first row, yaw and clearance as stored."""
    key = (motion.file, str(device), dtype)
    if key not in _STEP_CACHE:
        a = np.loadtxt(MOTION_DATA / motion.file, delimiter=",", comments="#")[:, 17:17 + len(STEP_COLS)].copy()
        for c in ("lf_x", "lf_y", "rf_x", "rf_y", "root_x", "root_y"):
            a[:, SC[c]] -= a[0, SC[c]]
        t = np.loadtxt(MOTION_DATA / motion.file, delimiter=",", comments="#", usecols=0)
        _STEP_CACHE[key] = (float(t[1] - t[0]), torch.as_tensor(a, device=device, dtype=dtype))
    return _STEP_CACHE[key]


def step_reference(motion: StepMotion, phi: torch.Tensor) -> torch.Tensor:
    """(N,) phase -> (N, 12) step channels (STEP_COLS order; xy as displacements from φ = 0, contact in [0, 1])."""
    dt, tab = _step_table(motion, phi.device, phi.dtype)
    x = torch.clamp(phi * motion.phase_period / dt, 0.0, tab.shape[0] - 1.0)
    i0 = torch.clamp(x.floor().long(), max=tab.shape[0] - 2)
    w = (x - i0.to(x.dtype)).unsqueeze(-1)
    return tab[i0] * (1.0 - w) + tab[i0 + 1] * w


_STEPS_NOTE = ("dodge dance A (Tremendous) WITH STEPS: slips / sways with a trunk twist, the left then the right foot "
               "steps back into the limbo and home into the sky / slip, dips lunge over the front foot; beak to the "
               "sky in bar 4 and at the end; starts and ends on the stand footprint")
STEP_MOTIONS = {
    # --- text-generated motions (HY-Motion) ---
    "HyBackstep": StepMotion("HyBackstep", 10.50, "HyBackstep.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyBendSide": StepMotion("HyBendSide", 7.98, "HyBendSide.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyCrossStep": StepMotion("HyCrossStep", 13.52, "HyCrossStep.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyHeadTilt": StepMotion("HyHeadTilt", 7.98, "HyHeadTilt.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyHeadTurn": StepMotion("HyHeadTurn", 7.98, "HyHeadTurn.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyHeelToe": StepMotion("HyHeelToe", 13.74, "HyHeelToe.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyHighMarch": StepMotion("HyHighMarch", 12.94, "HyHighMarch.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyHighStep": StepMotion("HyHighStep", 14.22, "HyHighStep.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyJog": StepMotion("HyJog", 8.24, "HyJog.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyJump": StepMotion("HyJump", 6.64, "HyJump.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyKick": StepMotion("HyKick", 10.78, "HyKick.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyKneeRaise": StepMotion("HyKneeRaise", 7.88, "HyKneeRaise.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyLeanBack": StepMotion("HyLeanBack", 7.98, "HyLeanBack.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyLeanFwd": StepMotion("HyLeanFwd", 7.98, "HyLeanFwd.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyLookAround": StepMotion("HyLookAround", 7.98, "HyLookAround.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyLookUp": StepMotion("HyLookUp", 7.98, "HyLookUp.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyMarchIn": StepMotion("HyMarchIn", 10.68, "HyMarchIn.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyNod": StepMotion("HyNod", 7.98, "HyNod.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyPeck": StepMotion("HyPeck", 7.98, "HyPeck.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyPivot": StepMotion("HyPivot", 10.46, "HyPivot.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyShakeHead": StepMotion("HyShakeHead", 7.98, "HyShakeHead.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HySideTap": StepMotion("HySideTap", 7.98, "HySideTap.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HySidestep": StepMotion("HySidestep", 11.14, "HySidestep.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HySidestepR": StepMotion("HySidestepR", 9.82, "HySidestepR.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HySquat": StepMotion("HySquat", 7.98, "HySquat.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HySquatLook": StepMotion("HySquatLook", 7.98, "HySquatLook.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyStomp": StepMotion("HyStomp", 7.98, "HyStomp.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HySway": StepMotion("HySway", 7.98, "HySway.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyTiptoe": StepMotion("HyTiptoe", 12.92, "HyTiptoe.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyTurn": StepMotion("HyTurn", 10.00, "HyTurn.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyTurnLook": StepMotion("HyTurnLook", 7.98, "HyTurnLook.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyTwist": StepMotion("HyTwist", 7.98, "HyTwist.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyWalkFast": StepMotion("HyWalkFast", 13.46, "HyWalkFast.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyWalkNod": StepMotion("HyWalkNod", 15.92, "HyWalkNod.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    "HyWalkSlow": StepMotion("HyWalkSlow", 11.56, "HyWalkSlow.csv", note="text-generated by HY-Motion, retargeted to the duck"),
    # --- end text-generated motions (HY-Motion) ---
    # --- retargeted human motions (generated by tools/install_motions.py) ---
    "Cmu01T01PlaygroundJump": StepMotion("Cmu01T01PlaygroundJump", 28.30, "Cmu01T01PlaygroundJump.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu01T02Climb": StepMotion("Cmu01T02Climb", 27.72, "Cmu01T02Climb.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu01T03ClimbHangSwing": StepMotion("Cmu01T03ClimbHangSwing", 38.18, "Cmu01T03ClimbHangSwing.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu01T04Climb": StepMotion("Cmu01T04Climb", 28.40, "Cmu01T04Climb.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu01T05ClimbUnder": StepMotion("Cmu01T05ClimbUnder", 31.36, "Cmu01T05ClimbUnder.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu01T08ClimbSitRockDown": StepMotion("Cmu01T08ClimbSitRockDown", 30.48, "Cmu01T08ClimbSitRockDown.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu01T10ClimbSwingLeanBack": StepMotion("Cmu01T10ClimbSwingLeanBack", 44.52, "Cmu01T10ClimbSwingLeanBack.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu01T13ClimbUnderJumpDown": StepMotion("Cmu01T13ClimbUnderJumpDown", 36.00, "Cmu01T13ClimbUnderJumpDown.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu01T14ClimbJumpDownPushOff": StepMotion("Cmu01T14ClimbJumpDownPushOff", 40.08, "Cmu01T14ClimbJumpDownPushOff.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T01Walk": StepMotion("Cmu05T01Walk", 13.56, "Cmu05T01Walk.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T02DanceArms": StepMotion("Cmu05T02DanceArms", 31.90, "Cmu05T02DanceArms.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T03SideArabesque": StepMotion("Cmu05T03SideArabesque", 13.44, "Cmu05T03SideArabesque.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T04SideArabesqueBendBack": StepMotion("Cmu05T04SideArabesqueBendBack", 41.76, "Cmu05T04SideArabesqueBendBack.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T05DanceHighKick": StepMotion("Cmu05T05DanceHighKick", 29.90, "Cmu05T05DanceHighKick.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T06CartwheelPirouette": StepMotion("Cmu05T06CartwheelPirouette", 29.42, "Cmu05T06CartwheelPirouette.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T07SmallJetes": StepMotion("Cmu05T07SmallJetes", 40.08, "Cmu05T07SmallJetes.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T08DanceRondDeJambe": StepMotion("Cmu05T08DanceRondDeJambe", 25.76, "Cmu05T08DanceRondDeJambe.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T09Glissade": StepMotion("Cmu05T09Glissade", 36.24, "Cmu05T09Glissade.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T10Glissade": StepMotion("Cmu05T10Glissade", 24.36, "Cmu05T10Glissade.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T11SideStepsPirouette": StepMotion("Cmu05T11SideStepsPirouette", 17.54, "Cmu05T11SideStepsPirouette.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T12ArmsHighRotation": StepMotion("Cmu05T12ArmsHighRotation", 29.18, "Cmu05T12ArmsHighRotation.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T13SmallJetesPirouette": StepMotion("Cmu05T13SmallJetesPirouette", 30.10, "Cmu05T13SmallJetesPirouette.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T14RetireDerriere": StepMotion("Cmu05T14RetireDerriere", 19.96, "Cmu05T14RetireDerriere.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T15RetireDerriere": StepMotion("Cmu05T15RetireDerriere", 15.98, "Cmu05T15RetireDerriere.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T16CoupeDessous": StepMotion("Cmu05T16CoupeDessous", 16.84, "Cmu05T16CoupeDessous.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T17GrandJete": StepMotion("Cmu05T17GrandJete", 39.54, "Cmu05T17GrandJete.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T18AttitudeBendBack": StepMotion("Cmu05T18AttitudeBendBack", 35.54, "Cmu05T18AttitudeBendBack.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T19AttitudeBendBack": StepMotion("Cmu05T19AttitudeBendBack", 27.94, "Cmu05T19AttitudeBendBack.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu05T20AttitudeBendBack": StepMotion("Cmu05T20AttitudeBendBack", 33.54, "Cmu05T20AttitudeBendBack.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu09T01Run": StepMotion("Cmu09T01Run", 4.56, "Cmu09T01Run.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu09T02Run": StepMotion("Cmu09T02Run", 3.72, "Cmu09T02Run.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu09T03Run": StepMotion("Cmu09T03Run", 3.44, "Cmu09T03Run.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu09T04Run": StepMotion("Cmu09T04Run", 4.10, "Cmu09T04Run.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu09T05Run": StepMotion("Cmu09T05Run", 4.34, "Cmu09T05Run.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu09T06Run": StepMotion("Cmu09T06Run", 3.76, "Cmu09T06Run.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu09T07Run": StepMotion("Cmu09T07Run", 3.78, "Cmu09T07Run.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu09T08Run": StepMotion("Cmu09T08Run", 3.94, "Cmu09T08Run.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu09T09Run": StepMotion("Cmu09T09Run", 4.88, "Cmu09T09Run.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu09T10Run": StepMotion("Cmu09T10Run", 6.56, "Cmu09T10Run.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu09T11Run": StepMotion("Cmu09T11Run", 5.08, "Cmu09T11Run.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu09T12Navigate": StepMotion("Cmu09T12Navigate", 31.80, "Cmu09T12Navigate.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu17T01AngryWalk": StepMotion("Cmu17T01AngryWalk", 33.88, "Cmu17T01AngryWalk.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu17T02AngryWalk": StepMotion("Cmu17T02AngryWalk", 34.06, "Cmu17T02AngryWalk.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu17T05Hobble": StepMotion("Cmu17T05Hobble", 27.92, "Cmu17T05Hobble.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu17T07WhistleWalk": StepMotion("Cmu17T07WhistleWalk", 27.98, "Cmu17T07WhistleWalk.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu17T08HeavyWalk": StepMotion("Cmu17T08HeavyWalk", 30.36, "Cmu17T08HeavyWalk.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu17T10Boxing": StepMotion("Cmu17T10Boxing", 34.22, "Cmu17T10Boxing.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu43T01Walk": StepMotion("Cmu43T01Walk", 12.24, "Cmu43T01Walk.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu43T02GripBarSwing": StepMotion("Cmu43T02GripBarSwing", 36.40, "Cmu43T02GripBarSwing.csv", note="retargeted from CMU mocap (free for all uses)"),
    "Cmu43T03GripBarSwing": StepMotion("Cmu43T03GripBarSwing", 36.46, "Cmu43T03GripBarSwing.csv", note="retargeted from CMU mocap (free for all uses)"),
    # --- end retargeted human motions ---

    "SomaWalkForward": StepMotion("SomaWalkForward", 9.04, "soma_walk_forward.csv",
                               note="from the NVIDIA SOMA retargeter"),
    "DemoWalk": StepMotion("DemoWalk", 21.88, "demo_walk.csv", note="retargeted from human motion"),
    "Tremendous-Steps": StepMotion("Tremendous-Steps", 18.25, "tremendous_steps.csv", note=_STEPS_NOTE,
                                   rate_channels=("roll", "pitch", "yaw", "dz")),
}
DATA_MOTIONS_ALL = {**DATA_MOTIONS, **STEP_MOTIONS}
