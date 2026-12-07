"""The policy manifest (schema 2) and the checks a published policy has to pass.

One vocabulary for two shapes — a single-policy repo (fields at the top level) and the official
set (the same fields per entry under ``policies``). This module writes the first; the daemon
(`pollen-robotics/microduck`, ``updater/src/policy.rs`` and ``robotd-params``) reads both. The
contract is `docs/policy-manifest.md` over there; the numbers below are what the daemon publishes
in ``duck_ipc_proto`` and refuses a policy for disagreeing with.

Deliberately free of mjlab / torch imports so the tests run on a laptop in milliseconds and the
CLI can validate an ONNX file without a GPU.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION = 2
# `duck_ipc_proto`: the daemon refuses a policy whose manifest disagrees with these, and refuses
# at load a network whose graph does. 61 = 48 proprioception + 13 command; 14 = the servos.
MODEL_API = 1
OBS_LEN = 61
ACTION_LEN = 14

# The robot a policy is for. `servos` is WHICH SERVO the policy was trained
# against — it is not decoration: the same duck body carries two different
# servos, and a policy learned on one of them does not transfer to the other
# (the HD-1910 has 1.4x the closed-loop stiffness, 3.3x the gearbox dead zone
# and a firmware goal rate limiter the XL330 has not). The daemon does not read
# this field yet, so a wrong value cannot break a robot — but the site shows
# it, and a reader has to be able to tell which servo a policy needs.
SERVOS = ("xl330", "hd1910")
DEFAULT_SERVOS = "xl330"

ROBOT: dict[str, Any] = {
    "model": "microduck",
    "hw_rev": 1,
    "servos": DEFAULT_SERVOS,
    "control_hz": 50,
}

# The one `.onnx` a repo carries. The daemon takes the sole `.onnx` in a repo and refuses several.
POLICY_FILE = "policy.onnx"

# A rollout video, if the repo carries one. The Hub's replay widget picks up a file of exactly
# this name, so it is shown there and neither the manifest nor the README points at it.
REPLAY_FILE = "replay.mp4"

# The same clip at the path the ROBOT looks for first. `robotctl policy search` resolves a
# preview by path convention — `media/preview.mp4`, then `preview.mp4`, then any `preview*`
# video, then any video, then any gif — so a repo whose only clip is `replay.mp4` still gets
# one, but it is found by the weakest rule. Write both: `media/preview.mp4` for the robot's
# search, `replay.mp4` for the Hub's replay widget.
PREVIEW_FILE = "media/preview.mp4"

Kind = Literal["episodic", "perpetual"]
KINDS: tuple[str, ...] = ("episodic", "perpetual")

# How the daemon is meant to feed the twist. `constant` (absent) is a skill the owner triggers;
# `phase` is a ground pick the daemon drives through a phase; `posture_flag` is a sit↔stand.
ENCODINGS: tuple[str, ...] = ("constant", "phase", "posture_flag")

# Where in the cycle a phase-driven move hands back. The daemon has one number for this and no
# config key for it: `robotd-params`' `DEFAULT_GROUND_PICK_END_PHASE`, which upstream's own
# rehearsal script (`scripts/infer_policy.py`) mirrors with `if new_phase >= 0.7`.
PHASE_END_PHASE = 0.7

# The twist slots a phase rides on. The daemon hard-codes them (it writes `[cos, sin, 0]` into
# twist indices 0 and 1); `command.slots` is documentation, parsed by neither decoder.
PHASE_SLOTS = "twist.vx,twist.vy"

# The one slot the daemon drives a phase in. `policy load` checks no encoding, so loading a
# phase policy anywhere else runs it on a command it was never trained on.
PHASE_SLOT = "ground_pick"

ZERO_TWIST: tuple[float, float, float] = (0.0, 0.0, 0.0)

# The daemon's policy slots, for a gait's `slot` hint (display-only: `robotctl policy load <slot>`).
SLOTS: tuple[str, ...] = ("walk", "stand", "sitstand", "ground_pick", "kick_left", "kick_right", "roulade")

# The install classes our site routes on. Which one a policy lands in follows from its command
# channel, and it decides the install instructions the reader gets.
INSTALL_CLASSES: tuple[str, ...] = ("a", "b", "c", "s")

# Where the training code lives, when the checkout has no readable remote. A policy published
# from a fork says the fork's name instead — see `remote_repo`.
DEFAULT_REPO = "pollen-robotics/microduck_rl"

# The daemon's `EntryPose::from_manifest` vocabulary. `sitting` is honoured as an alias for
# `seated`, because it is what people write; anything else reads as ABSENT, which means
# standing — the single most dangerous silent failure in the manifest.
ENTRY_POSES: tuple[str, ...] = ("standing", "seated")
ENTRY_POSE_ALIASES: dict[str, str] = {"standing": "standing", "seated": "seated", "sitting": "seated"}


class ManifestError(ValueError):
    """A manifest that the daemon would refuse, or that would load and run wrongly."""


def normalise_entry_pose(value: str) -> str:
    """The daemon's entry-pose vocabulary, and nothing else.

    `EntryPose::from_manifest` trims and lowercases, then knows `standing` and `seated`
    (`sitting` is an alias). **Anything else reads as ABSENT, which means standing** — so a
    seated policy that writes a sentence about the seat is installed standing and refused
    from the seat, the one pose it works in. The publisher refuses that here instead.
    """
    text = (value or "").strip().lower()
    pose = ENTRY_POSE_ALIASES.get(text)
    if pose is None:
        raise ManifestError(
            f"entry_pose {value!r} is not a pose the daemon knows; it reads as absent, which "
            f"means standing. Use one of {ENTRY_POSES}."
        )
    return pose


def normalise_servos(value: str) -> str:
    """Which servo a policy was trained against.

    The daemon ignores this field, so a wrong value cannot break a robot — but it
    tells a reader the wrong thing, and the two servos really do need different
    policies (the HD-1910 has 1.4x the closed-loop stiffness, 3.3x the gearbox
    dead zone and a firmware goal rate limiter the XL330 has not). An unknown
    servo is refused here rather than written out: a typo like `hd-1910` would
    otherwise ship a manifest whose `servos` nobody can act on.
    """
    text = (value or "").strip().lower()
    if text not in SERVOS:
        raise ManifestError(
            f"servos {value!r} is not one of {SERVOS}. The duck body is the same, but a "
            f"policy trained against one servo does not transfer to the other."
        )
    return text


@dataclass(frozen=True)
class Provenance:
    """Where the weights came from. Display-only for the daemon; the part people skip by hand."""

    task_id: str | None = None
    repo: str = field(default_factory=lambda: remote_repo() or DEFAULT_REPO)
    commit: str | None = None
    branch: str | None = None
    dirty: bool | None = None
    run: str | None = None
    checkpoint: int | None = None
    source_file: str | None = None
    exported: str = field(default_factory=lambda: _now_utc())

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


def _now_utc() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def remote_repo(repo_root: Path | None = None) -> str | None:
    """`<owner>/<name>` of the checkout's `origin` remote — where the code actually is.

    Provenance that names the wrong repo is worse than no provenance: a policy trained in a
    fork must not say it came from upstream. `None` outside git, or when the remote is not a
    GitHub-shaped URL.
    """
    root = str(repo_root or Path(__file__).resolve().parents[3])
    try:
        out = subprocess.run(
            ["git", "-C", root, "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    url = out.stdout.strip().removesuffix(".git")
    if not url:
        return None
    if "://" not in url and ":" in url:
        url = url.split(":", 1)[1]  # git@github.com:<owner>/<name>
    parts = [p for p in url.split("/") if p]
    if len(parts) < 2:
        return None
    return f"{parts[-2]}/{parts[-1]}"


def git_provenance(repo_root: Path | None = None) -> dict[str, Any]:
    """`commit`, `branch`, `dirty` of the checkout the export ran from, or `{}` outside git."""
    root = str(repo_root or Path(__file__).resolve().parents[3])

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", "-C", root, *args], capture_output=True, text=True, check=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip()

    commit = git("rev-parse", "--short=9", "HEAD")
    if commit is None:
        return {}
    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "branch": branch, "dirty": bool(status)}


def read_trained_period(run_dir: Path | str) -> float | None:
    """The phase period a training run was trained with, read out of its `params/env.yaml`.

    A run directory records the env it trained in, and the twist command's period is in it.
    That number is the rate the policy learned the phase against. The robot is driven at its
    OWN `ground_pick_period`, so the two have to be the same: if the policy was trained at T
    and the robot plays it at T / 0.7, the move runs at 70% of its speed and is cut off at 70%
    of its content.

    The manifest records it as `training.trained_period_s`, so the installer can see the
    mismatch — the daemon does not validate the number, and a policy that only plays 70% of
    itself looks exactly like one that works.
    """
    env_yaml = Path(run_dir) / "params" / "env.yaml"
    if not env_yaml.is_file():
        return None
    for line in _yaml_block(env_yaml.read_text(encoding="utf-8"), "twist:"):
        match = re.match(r"\s*period:\s*([0-9.eE+-]+)\s*$", line)
        if match:
            return float(match.group(1))
    return None


def _yaml_block(text: str, header: str) -> list[str]:
    """The lines under `header:` in a YAML dump, up to the next key at the same indent."""
    lines = text.splitlines()
    out: list[str] = []
    inside = False
    indent = 0
    for line in lines:
        stripped = line.strip()
        if not inside:
            if stripped == header:
                inside = True
                indent = len(line) - len(line.lstrip())
            continue
        if stripped and (len(line) - len(line.lstrip())) <= indent:
            break
        out.append(line)
    return out


def build_manifest(
    *,
    name: str,
    kind: str,
    description: str,
    duration_s: float | None = None,
    chain: bool = False,
    unwind_s: float | None = None,
    idle: tuple[float, float, float] = ZERO_TWIST,
    action_scale: float | None = None,
    entry_pose: str = "standing",
    slot: str | None = None,
    command_help: dict[str, Any] | None = None,
    training: dict[str, Any] | None = None,
    eval: dict[str, Any] | None = None,
    encoding: str = "constant",
    period_s: float | None = None,
    end_phase: float | None = None,
    servos: str = DEFAULT_SERVOS,
) -> dict[str, Any]:
    """A single-policy manifest the daemon loads without surprises.

    The constant-command family is a skill the owner triggers: the network is fed a fixed
    twist. A phase-driven policy is a ground pick the daemon drives itself, so it cannot be a
    one-shot skill — it goes into the ``ground_pick`` slot, and the period it is driven at
    comes from the robot's own configuration rather than from this manifest (the community
    decoder parses ``period_s`` and then drops it). A posture-flag policy is a sit↔stand and
    goes into the ``sitstand`` slot.

    The bytes written for ``encoding="constant"`` are unchanged from before this argument
    existed; that path is the one the upstream tests pin.
    """
    if encoding not in ENCODINGS:
        raise ManifestError(f"command.encoding must be one of {ENCODINGS}, not {encoding!r}")
    if not name or "/" in name or name != name.strip():
        raise ManifestError(f"name must be a bare word a client can ask for, not {name!r}")

    if encoding == "constant":
        if kind not in KINDS:
            raise ManifestError(f"kind must be one of {KINDS}, not {kind!r}")
        if kind == "episodic":
            if duration_s is None or duration_s <= 0:
                raise ManifestError(
                    "an episodic policy ends itself: say how long it runs with duration_s > 0"
                )
            if unwind_s:
                raise ManifestError(
                    "an episodic policy is already back when duration_s is up; unwind_s is for perpetual"
                )
        else:
            # Two things are perpetual: a gait, which lives in a slot (`policy load walk <repo>`) and
            # needs nothing here, and a held pose like the flamingo, which the owner runs as a
            # one-shot with `policy add --hold` and which then needs `unwind_s` so the robot is not
            # let go of on one foot. `unwind_s` is what says which.
            if duration_s is not None:
                raise ManifestError(
                    "a perpetual policy has no length of its own; leave duration_s unset "
                    "(a gait runs until told otherwise; a held pose gets --hold when added as a skill)"
                )
            if unwind_s is not None and unwind_s <= 0:
                raise ManifestError("unwind_s must be > 0 when given")
            if chain:
                raise ManifestError("chain is for episodic one-shots a held button repeats")
        if slot is not None and slot not in SLOTS:
            raise ManifestError(f"slot must be one of {SLOTS}, not {slot!r}")
        command: dict[str, Any] = {
            "encoding": "constant",
            "idle": [float(v) for v in idle],
            "twist": "unused (zeros)",
            "head": "unused (zeros)",
            "body": "unused (zeros)",
        }
        if command_help:
            command.update(command_help)

    elif encoding == "phase":
        # The daemon drives this one: it advances a phase by `dt / ground_pick_period` and
        # writes `[cos 2*pi*phi, sin 2*pi*phi, 0]` into the twist's first two slots, handing
        # back at `ground_pick_end_phase` (0.7). It never runs from the manifest's own numbers.
        if kind != "episodic":
            raise ManifestError(
                f"a phase-driven policy is episodic (the daemon hands it back), not {kind!r}"
            )
        if period_s is None or period_s <= 0:
            raise ManifestError(
                "a phase-driven policy needs period_s > 0: the daemon advances the phase by dt/period"
            )
        if end_phase is None:
            end_phase = PHASE_END_PHASE
        if not 0 < end_phase < 1:
            raise ManifestError(f"end_phase {end_phase} is outside (0, 1)")
        if abs(end_phase - PHASE_END_PHASE) > 1e-9:
            # The daemon has NO config key for the hand-back point: it is 0.7, always
            # (`DEFAULT_GROUND_PICK_END_PHASE`; upstream's own `infer_policy.py` stops at
            # `new_phase >= 0.7`; the official set's `period_s 4.0 x end_phase 0.7` is
            # `duration_s 2.8`). A manifest claiming another end_phase describes a move the
            # robot will not play — the move gets cut at 0.7 and the rest is a lie in the
            # manifest and in the duration_s derived from it.
            raise ManifestError(
                f"end_phase {end_phase} is not the one the daemon uses. It has no config key "
                f"for the hand-back point: it is always {PHASE_END_PHASE}. Write "
                f"{PHASE_END_PHASE}, and make the move finish by then."
            )
        # Rounded so a period the reader typed to six decimals does not give the manifest a
        # duration of 9.4200001.
        period_s = round(float(period_s), 6)
        computed = period_s * end_phase
        if duration_s is not None and abs(duration_s - computed) > 1e-6:
            raise ManifestError(
                f"duration_s {duration_s} contradicts period_s * end_phase = {computed}"
            )
        duration_s = round(computed, 6)
        if unwind_s:
            raise ManifestError(
                "a phase-driven policy is already back when the phase ends; unwind_s is for perpetual"
            )
        if chain:
            raise ManifestError("chain is for episodic one-shots a held button repeats")
        if slot is None:
            slot = PHASE_SLOT
        elif slot != PHASE_SLOT:
            raise ManifestError(
                f"{PHASE_SLOT} is the only slot the daemon drives a phase in, not {slot!r}"
            )
        command = {
            "encoding": "phase",
            "idle": [float(v) for v in idle],
            "twist": (
                f"phase encoding: [cos 2*pi*phi, sin 2*pi*phi, 0] in {PHASE_SLOTS} "
                "(the daemon hard-codes these two slots)"
            ),
            "head": "unused (zeros)",
            "body": "unused (zeros)",
            "slots": PHASE_SLOTS,
            "period_s": float(period_s),
            "end_phase": float(end_phase),
        }
        if command_help:
            command.update(command_help)

    else:  # posture_flag
        if kind not in ("scripted", "perpetual"):
            raise ManifestError(
                f"a posture-flag policy is scripted or perpetual, not {kind!r}"
            )
        if duration_s is not None:
            raise ManifestError(
                "a posture-flag policy is interruptible: the daemon flips the flag, so it has no "
                "length of its own"
            )
        if chain:
            raise ManifestError("chain is for episodic one-shots a held button repeats")
        if slot is None:
            slot = "sitstand"
        elif slot != "sitstand":
            raise ManifestError(f"sitstand is the only slot the daemon flips a posture flag in, not {slot!r}")
        command = {
            "encoding": "posture_flag",
            "slot": "twist.vx",
            "sit": 1.0,
            "stand": 0.0,
            "idle": [float(v) for v in idle],
            "twist": "posture flag: 1 = sit, 0 = stand (the daemon hard-codes the twist.vx slot)",
            "head": "unused (zeros)",
            "body": "unused (zeros)",
        }
        if command_help:
            command.update(command_help)

    if action_scale is not None and not 0 < action_scale <= 2.0:
        raise ManifestError(f"action_scale {action_scale} is outside (0, 2]")
    if len(idle) != 3:
        raise ManifestError("idle is a 3-vector twist")
    entry_pose = normalise_entry_pose(entry_pose)
    servos = normalise_servos(servos)

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_api": MODEL_API,
        "obs_len": OBS_LEN,
        "action_len": ACTION_LEN,
        "robot": {**ROBOT, "servos": servos},
        "name": name,
        "kind": kind,
        "entry_pose": entry_pose,
        "description": description,
        "command": command,
    }
    if encoding == "posture_flag":
        # A posture-flag policy has no length of its own; the daemon owns the timing.
        if unwind_s is not None:
            manifest["unwind_s"] = float(unwind_s)
    elif kind == "episodic":
        manifest["duration_s"] = float(duration_s)  # type: ignore[arg-type]
        manifest["chain"] = bool(chain)
    else:
        manifest["duration_s"] = None
        if unwind_s is not None:
            manifest["unwind_s"] = float(unwind_s)
    if slot is not None:
        manifest["slot"] = slot
    if action_scale is not None:
        manifest["action_scale"] = float(action_scale)
    if training:
        manifest["training"] = training
    if eval:
        manifest["eval"] = eval
    return manifest


def build_phase_manifest(
    *,
    name: str,
    description: str,
    period_s: float,
    end_phase: float | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """A phase-driven (class C) manifest: the daemon drives the phase, the owner loads a slot.

    ``duration_s`` is not asked for — it is ``period_s * end_phase``, the window the daemon
    actually gives the policy before it hands back.
    """
    return build_manifest(
        name=name,
        kind="episodic",
        description=description,
        encoding="phase",
        period_s=period_s,
        end_phase=end_phase,
        **kwargs,
    )


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Refuse what the daemon would refuse, plus the mistakes it would load and run wrongly.

    Accepts both shapes and any schema version, because absence is not evidence — a repo is under
    no obligation to carry any field. Only a claim that is present and wrong fails.
    """
    if "policies" in manifest:
        for entry in manifest["policies"]:
            if "file" not in entry:
                raise ManifestError("every set entry needs a `file`")
            validate_manifest({k: v for k, v in entry.items() if k != "file"})
        return
    if (obs := manifest.get("obs_len")) is not None and obs != OBS_LEN:
        raise ManifestError(f"obs_len {obs}: this robot builds {OBS_LEN}")
    if (act := manifest.get("action_len")) is not None and act != ACTION_LEN:
        raise ManifestError(f"action_len {act}: this robot has {ACTION_LEN}")
    if (api := manifest.get("model_api")) is not None and api > MODEL_API:
        raise ManifestError(f"model_api {api}: this repo targets {MODEL_API}")
    model = (manifest.get("robot") or {}).get("model")
    if model is not None and model.lower() != ROBOT["model"]:
        raise ManifestError(f"robot.model {model!r}: this is a {ROBOT['model']} policy repo")
    servos = (manifest.get("robot") or {}).get("servos")
    if servos is not None:
        # An unknown servo is not a broken robot — the daemon ignores the field —
        # but it IS a manifest that cannot be acted on, so it is refused here.
        normalise_servos(str(servos))
    kind = manifest.get("kind")
    if kind is not None and kind not in (*KINDS, "scripted"):
        raise ManifestError(f"kind {kind!r} is not one of episodic, perpetual, scripted")
    encoding = (manifest.get("command") or {}).get("encoding")
    if encoding is not None and encoding not in ENCODINGS:
        raise ManifestError(f"command.encoding {encoding!r} is not one the daemon drives")
    if kind == "episodic" and encoding in (None, "constant"):
        duration = manifest.get("duration_s")
        if duration is None or duration <= 0:
            raise ManifestError("an episodic constant-command policy needs duration_s > 0")
    if encoding == "phase":
        command = manifest.get("command") or {}
        period = command.get("period_s")
        if period is None or period <= 0:
            raise ManifestError("a phase-driven policy needs command.period_s > 0")
        end = command.get("end_phase")
        if end is not None and not 0 < end < 1:
            raise ManifestError(f"command.end_phase {end} is outside (0, 1)")
        if end is not None and abs(end - PHASE_END_PHASE) > 1e-9:
            # The daemon has no config key for the hand-back point — it is always
            # PHASE_END_PHASE, so a manifest claiming another one describes a move the robot
            # will cut short.
            raise ManifestError(
                f"command.end_phase {end} is not the one the daemon uses; it has no config key "
                f"for it and it is always {PHASE_END_PHASE}"
            )
        duration = manifest.get("duration_s")
        if duration is None or duration <= 0:
            raise ManifestError("a phase-driven episodic policy needs duration_s > 0")
        expected = period * (PHASE_END_PHASE if end is None else end)
        if abs(duration - expected) > 1e-6 + abs(expected) * 1e-9:
            raise ManifestError(
                f"duration_s {duration} contradicts period_s * end_phase = {expected}"
            )
        slot = manifest.get("slot")
        if slot is not None and slot != PHASE_SLOT:
            raise ManifestError(
                f"{PHASE_SLOT} is the only slot the daemon drives a phase in, not {slot!r}"
            )
    idle = (manifest.get("command") or {}).get("idle")
    if idle is not None and len(idle) != 3:
        raise ManifestError("command.idle is a 3-vector twist")


# ---------------------------------------------------------------------------------------------
# The ONNX file: the shape gate the daemon applies at load, applied before the upload.


@dataclass(frozen=True)
class OnnxShape:
    input_name: str
    output_name: str
    obs_len: int
    action_len: int


def inspect_onnx(path: Path) -> OnnxShape:
    """The graph's single input and output widths, as the daemon checks them at load."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    graph = model.graph
    initializers = {i.name for i in graph.initializer}
    inputs = [i for i in graph.input if i.name not in initializers]
    if len(inputs) != 1 or len(graph.output) != 1:
        raise ManifestError(
            f"{path.name}: expected one input and one output, found "
            f"{[i.name for i in inputs]} -> {[o.name for o in graph.output]}"
        )

    def last_dim(value) -> int:
        dims = value.type.tensor_type.shape.dim
        if not dims:
            raise ManifestError(f"{path.name}: {value.name} has no shape")
        last = dims[-1]
        if not last.HasField("dim_value"):
            raise ManifestError(f"{path.name}: {value.name}'s last dimension is symbolic")
        return int(last.dim_value)

    return OnnxShape(
        input_name=inputs[0].name,
        output_name=graph.output[0].name,
        obs_len=last_dim(inputs[0]),
        action_len=last_dim(graph.output[0]),
    )


def check_onnx(path: Path) -> OnnxShape:
    """Refuse a file the daemon would refuse at load: wrong widths, or one that is not 61 -> 14."""
    if not path.exists():
        raise ManifestError(f"{path}: no such file")
    shape = inspect_onnx(path)
    if shape.obs_len != OBS_LEN:
        raise ManifestError(
            f"{path.name}: observation width is {shape.obs_len}, the robot builds {OBS_LEN} "
            "(a 51-D policy is the legacy 3-value-command family, which the daemon refuses)"
        )
    if shape.action_len != ACTION_LEN:
        raise ManifestError(f"{path.name}: {shape.action_len} actions, the robot has {ACTION_LEN}")
    return shape


def smoke_run_onnx(path: Path, steps: int = 50, seed: int = 0) -> None:
    """Run the network on plausible inputs and refuse a NaN/inf or a saturated output.

    Not a physics rehearsal — `scripts/infer_policy.py` is that — but it catches a broken export
    (an un-baked normalizer producing NaNs on raw observations, a graph that will not execute)
    before anything is uploaded.
    """
    import numpy as np
    import onnxruntime as ort

    shape = inspect_onnx(path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed)
    obs = np.zeros((1, shape.obs_len), dtype=np.float32)
    outputs = []
    for _ in range(steps):
        (out,) = session.run([shape.output_name], {shape.input_name: obs})
        if not np.all(np.isfinite(out)):
            raise ManifestError(f"{path.name}: the network produced a non-finite action")
        outputs.append(out)
        # Feed the action back into the last-action slots and jitter the rest, the way an
        # observation evolves on the robot; enough to leave the zero point.
        obs = rng.normal(0.0, 0.05, size=obs.shape).astype(np.float32)
        obs[0, -ACTION_LEN - 13 : -13] = np.clip(out[0], -1, 1)
    spread = float(np.std(np.stack(outputs)))
    if spread == 0.0:
        raise ManifestError(f"{path.name}: the network's output never changes; is it a real policy?")


# ---------------------------------------------------------------------------------------------
# What else goes in the repo.


def encoding_of(manifest: dict[str, Any]) -> str:
    """The command encoding the daemon reads. Absent means constant."""
    return ((manifest.get("command") or {}).get("encoding") or "constant").lower()


def install_class(manifest: dict[str, Any]) -> str:
    """Which of the four install routes this policy takes. Our site routes on this.

    ``a`` a one-shot skill the owner triggers (`policy add`) — a constant-command episodic
        policy, or a perpetual held pose added with ``--hold``.
    ``b`` a gait loaded into a slot (`policy load <slot>`) — a perpetual constant-command policy.
        It is driven by the caller's live twist, not by the manifest.
    ``c`` a phase-driven move: the daemon drives it, so it can only go into the ``ground_pick``
        slot, and the period comes from the robot's configuration, not from the manifest.
    ``s`` a posture-flag policy: the daemon flips the flag, so it only goes into ``sitstand``.
    """
    encoding = encoding_of(manifest)
    if encoding == "phase":
        return "c"
    if encoding == "posture_flag":
        return "s"
    kind = (manifest.get("kind") or "episodic").lower()
    if kind == "perpetual" and manifest.get("unwind_s") is None:
        return "b"
    return "a"


def install_commands(manifest: dict[str, Any], repo_id: str) -> str:
    """The `robotctl` lines that put this policy on a robot — one story per shape.

    Episodic: a skill, length from the manifest. Perpetual with `unwind_s`: a held pose the owner
    runs as a skill with `--hold`. Perpetual without: a gait, loaded into a slot.

    A phase-driven policy cannot be a skill at all — `policy add` refuses it — so it goes into
    the one slot the daemon drives a phase in, and the robot needs its period configured first.
    A posture-flag policy is the same story with `sitstand`.
    """
    name = manifest["name"]
    encoding = encoding_of(manifest)
    if encoding == "phase":
        period = (manifest.get("command") or {}).get("period_s")
        period_text = f"{period:.6f}" if isinstance(period, (int, float)) else period
        return (
            "# one-time on the robot: sudo robotctl configure, then under [policy]\n"
            "#   allow_community = true\n"
            f"#   ground_pick_period = {period_text}   # the one correct value — do not adjust it\n"
            f"sudo robotctl policy load {PHASE_SLOT} {repo_id}"
        )
    if encoding == "posture_flag":
        return f"sudo robotctl policy load sitstand {repo_id}"
    if manifest["kind"] == "episodic":
        return f"sudo robotctl policy add {name} {repo_id}\nrobotctl robot do {name}"
    if manifest.get("unwind_s") is not None:
        return f"sudo robotctl policy add {name} {repo_id} --hold <seconds>\nrobotctl robot do {name}"
    slot = manifest.get("slot", "<slot>")
    return f"sudo robotctl policy load {slot} {repo_id}"


def render_readme(manifest: dict[str, Any], repo_id: str, base_model: str | None = None) -> str:
    """A model card that says how to run the policy on a robot, generated so it cannot go stale.

    ``base_model`` is the Hub repo a remix was trained from; the card declares it so the Hub links
    the two (the parent lists this repo among its fine-tunes).
    """
    if base_model is not None:
        _check_repo_id(base_model, "base_model")
        if base_model == repo_id:
            raise ManifestError(f"base_model {base_model!r} is the repo being published")
    kind = manifest["kind"]
    name = manifest["name"]
    description = manifest.get("description", "")
    training = manifest.get("training", {})
    run = install_commands(manifest, repo_id)
    encoding = encoding_of(manifest)
    if encoding == "phase":
        period = (manifest.get("command") or {}).get("period_s")
        timing = (
            f"Runs {manifest['duration_s']} s and returns itself to a standing pose. "
            f"The robot drives this one through a phase of {period} s, so it goes into the "
            f"`{PHASE_SLOT}` slot and the robot's `ground_pick_period` has to match — "
            "the period in this manifest is read by nobody."
        )
    elif encoding == "posture_flag":
        timing = (
            "Sits and stands on the robot's own command; it lives in the `sitstand` slot, "
            "which is the only one the robot flips a posture flag in."
        )
    elif kind == "episodic":
        timing = f"Runs {manifest['duration_s']} s and returns itself to a standing pose."
        if manifest.get("chain"):
            timing += " Holding the button chains another run."
    elif manifest.get("unwind_s") is not None:
        timing = (
            f"Holds until told otherwise; the daemon drives `command.idle` for "
            f"{manifest['unwind_s']} s before handing back to the gait."
        )
    else:
        slot = manifest.get("slot")
        timing = "Runs until told otherwise" + (
            f" — a gait for the `{slot}` slot." if slot else " — a gait, loaded into a policy slot."
        )
    article = "An" if kind[:1].lower() in "aeiou" else "A"
    lines = [
        "---",
        "tags:",
        "- microduck",
        "- robotics",
        "- reinforcement-learning",
        "- onnx",
        # The Hub's `robotctl policy load <slot>` snippet reads the slot from this tag.
        *([f"- microduck-slot:{manifest['slot']}"] if manifest.get("slot") else []),
        "library_name: microduck",
        "pipeline_tag: robotics",
        *([f"base_model: {base_model}", "base_model_relation: finetune"] if base_model else []),
        "---",
        "",
        f"# {name}",
        "",
        description,
        "",
        f"{article} **{kind}** policy for the [microduck](https://github.com/pollen-robotics/microduck) "
        f"({OBS_LEN}-D observation, {ACTION_LEN} actions, {ROBOT['control_hz']} Hz). {timing}",
        "",
        "## Run it on a robot",
        "",
        "```bash",
        run,
        "```",
        "",
        "The observation normalizer is baked into `policy.onnx`; feed raw observations.",
        "`manifest.json` follows schema 2 of the microduck policy manifest "
        "(`docs/policy-manifest.md` in the daemon repo).",
    ]
    if encoding == "phase":
        # The number the human has to type, and what a wrong one does. The daemon does not
        # validate `ground_pick_period` at all — it trusts whatever it is given.
        lines += [
            "",
            (
                f"**`ground_pick_period` is the one number that has to be right.** It is not read "
                f"from `manifest.json` — the daemon takes it from the robot's own configuration, "
                f"and on a stock robot it is the OFFICIAL ground pick's rate, not this policy's. "
                f"Set it to `{(manifest.get('command') or {}).get('period_s')}`, and do not adjust "
                "it:"
            ),
            "",
            "- `0` — the phase jumps past the hand-back on the first tick, so the move never runs.",
            (
                "- a negative number — the phase never reaches the hand-back, so the ground pick "
                "never ends and the robot stays locked in the reach pose, refusing other moves."
            ),
            (
                "- much larger — the network is fed phase samples it never saw: a miss, a limp, "
                "or a fall."
            ),
        ]
    if base_model:
        lines += ["", f"A remix of [{base_model}](https://huggingface.co/{base_model})."]
    if training:
        lines += ["", "## Training", ""]
        for key in ("task_id", "repo", "branch", "commit", "run", "checkpoint", "exported", "bundle"):
            if key in training:
                lines.append(f"- **{key}**: `{training[key]}`")
        if training.get("trained_period_s") is not None:
            trained = float(training["trained_period_s"])
            install = (manifest.get("command") or {}).get("period_s")
            lines.append(
                f"- **trained_period_s**: `{trained:.6f}` — the phase period the policy was trained "
                f"at, read out of the run's `params/env.yaml`."
            )
            if install is not None:
                # The tolerance is relative (a tenth of a percent), so a rounding difference is
                # not read as a different rate. The site compares the same two numbers the same
                # way, so the two never contradict each other.
                ratio = trained / float(install)
                if abs(ratio - 1.0) <= 0.001:
                    lines.append(
                        f"  - the same as `command.period_s` ({float(install):.6f} s) — the robot "
                        f"drives the phase at the rate the policy was trained at."
                    )
                elif ratio < 1.0:
                    # The robot drives the phase faster than the policy expects, so the move is
                    # over before the hand-back: the daemon takes the control back at 70% of the
                    # cycle, with the motion still in the middle.
                    lines.append(
                        f"  - **it does not match this policy's `command.period_s` "
                        f"({float(install):.6f} s)** — the robot drives the phase at "
                        f"{float(install):.6f} s, but the policy learned the phase at "
                        f"{trained:.6f} s, so the move runs at {100.0 * ratio:.0f}% of its speed "
                        f"and **only {100.0 * ratio:.0f}% of it plays**: the daemon hands the "
                        f"control back at 70% of the cycle, before the move is over."
                    )
                else:
                    # The robot drives the phase slower than the policy expects. The move ends
                    # before the hand-back, but the robot keeps feeding the policy phase samples
                    # it has never seen.
                    over_at = 0.7 / ratio
                    lines.append(
                        f"  - **it does not match this policy's `command.period_s` "
                        f"({float(install):.6f} s)** — the robot drives the phase at "
                        f"{float(install):.6f} s, but the policy learned the phase at "
                        f"{trained:.6f} s, so the move runs at {100.0 * ratio:.0f}% of its speed "
                        f"and the robot keeps feeding the policy phase samples it never saw: the "
                        f"move is over at phi = {over_at:.2f}, the hand-back is at 0.70."
                    )
        if training.get("dirty"):
            lines.append("- exported from a checkout with uncommitted changes")
        if training.get("bundle"):
            lines.append(f"- train from it: `uv run train {training.get('task_id', '<task>')} --init-checkpoint {training['bundle']}` "
                         f"(in [{training.get('repo', 'the code repo')}](https://github.com/{training.get('repo', '')}))")
    return "\n".join(lines) + "\n"


def _check_repo_id(repo_id: str, what: str) -> None:
    owner, _, name = repo_id.partition("/")
    if not owner or not name or "/" in name or repo_id != repo_id.strip():
        raise ManifestError(f"{what} must be a Hub repo id `<user-or-org>/<name>`, not {repo_id!r}")


def dump_manifest(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, indent=2) + "\n"
