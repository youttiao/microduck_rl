"""What the microduck daemon would make of a manifest.json — before it reaches a robot.

The daemon (`pollen-robotics/microduck`) reads a community policy repo's manifest in
`updater/src/policy.rs`. Two things about that read matter more than anything else the
manifest says, and neither is visible from the manifest itself:

1. **A type error anywhere discards the whole manifest, silently.** The decoder is
   `serde_json::from_slice(&bytes).unwrap_or_default()` over a `#[serde(default)]` struct
   with no `deny_unknown_fields`. One field of the wrong type — `command.idle` with two
   numbers instead of three, `duration_s` as a string — makes `from_slice` fail, the
   `unwrap_or_default()` hands back an EMPTY default, and the policy still downloads and
   still runs with every field lost. There is no log at that site.

2. **Most of what survives is thrown away before it reaches the controller.** The community
   decoder's `PolicyManifest` has no `period_s`/`end_phase` in the `PolicyFetchResult` it
   forwards, so a phase-driven policy's period is the ROBOT's, not the manifest's. The
   manifest's `period_s` is still load-bearing — to the human, who has to type it into the
   robot's configuration — so it has to be right.

This module reproduces both, plus the four claims the daemon refuses on and the
`policy add` refusal, so a manifest can be checked on a laptop instead of on a duck.
`scripts/daemon_decode_sim.py` is the command line over it; `uv run publish` runs it in
strict mode before anything is uploaded.

Deliberately free of mjlab / torch imports, so it runs in milliseconds on a laptop.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# `duck_ipc_proto`: what this robot builds. The daemon refuses a manifest that disagrees.
EXPECTED_OBS_LEN = 61
EXPECTED_ACTION_LEN = 14
EXPECTED_MODEL_API = 1
EXPECTED_ROBOT_MODEL = "microduck"

# `robotd-params`' DEFAULT_GROUND_PICK_END_PHASE. The daemon hands a phase-driven policy
# back at this fraction of the cycle, and has no config key for it.
GROUND_PICK_END_PHASE = 0.7

# The org the daemon trusts without `policy.allow_community`.
OFFICIAL_ORG = "pollen-robotics"

# The slots the daemon knows.
SLOTS = ("walk", "stand", "sitstand", "ground_pick", "kick_left", "kick_right", "roulade")

# `updater/src/policy.rs`'s `PolicyManifest`, field by field, with the Rust types the
# decoder expects. Unknown keys are ignored (no `deny_unknown_fields`).
#
#   schema_version: Option<u32>     name: Option<String>        description: Option<String>
#   kind: Option<String>             duration_s: Option<f64>     action_scale: Option<f64>
#   unwind_s: Option<f64>            chain: bool                 ramp_s: Option<f64>
#   mode: Option<String>             entry_pose: Option<String>  command: Option<ManifestCommand>
#   obs_len: Option<usize>           action_len: Option<usize>   model_api: Option<u32>
#   robot: Option<ManifestRobot>
_MANIFEST_FIELDS: dict[str, str] = {
    "schema_version": "u32",
    "name": "str",
    "description": "str",
    "kind": "str",
    "duration_s": "f64",
    "action_scale": "f64",
    "unwind_s": "f64",
    "chain": "bool",
    "ramp_s": "f64",
    "mode": "str",
    "entry_pose": "str",
    "command": "command",
    "obs_len": "usize",
    "action_len": "usize",
    "model_api": "u32",
    "robot": "robot",
}

# `ManifestCommand`: encoding: Option<String>, idle: Option<[f64; 3]>, period_s: Option<f64>,
# end_phase: Option<f64>. `slots`, `sit`, `stand`, `twist`, `head`, `body` are NOT here — the
# community decoder does not read them.
_COMMAND_FIELDS: dict[str, str] = {
    "encoding": "str",
    "idle": "vec3",
    "period_s": "f64",
    "end_phase": "f64",
}

# `ManifestRobot`: model: Option<String>. hw_rev / servos / control_hz are not read.
_ROBOT_FIELDS: dict[str, str] = {"model": "str"}


class TypeMismatch(Exception):
    """A field of the wrong type — which is not a field error, it is a whole-manifest error."""


# Every type in the decoder is an `Option<T>` except `chain`, which is a plain `bool`.
# serde maps a JSON `null` onto `None` for an `Option<T>` — so `"duration_s": null` is a
# perfectly good manifest, and `null` for `chain` is a type error.
_OPTION_TYPES = frozenset({"u32", "str", "f64", "usize", "vec3", "command", "robot"})


def _check(value: Any, rust_type: str, where: str) -> None:
    """Whether `value` would deserialize into `rust_type`. Raises TypeMismatch if not."""
    if value is None:
        if rust_type in _OPTION_TYPES:
            return  # `Option<T>` takes a null
        raise TypeMismatch(f"{where}: expected a boolean, got null")
    if rust_type == "str":
        if not isinstance(value, str):
            raise TypeMismatch(f"{where}: expected a string, got {type(value).__name__}")
    elif rust_type == "bool":
        if not isinstance(value, bool):
            raise TypeMismatch(f"{where}: expected a boolean, got {type(value).__name__}")
    elif rust_type == "f64":
        # serde_json's f64 accepts an integer (visit_u64 -> as f64) but not a bool or a string.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeMismatch(f"{where}: expected a number, got {type(value).__name__}")
    elif rust_type == "u32":
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeMismatch(f"{where}: expected an unsigned integer, got {type(value).__name__}")
        if value < 0 or value > 2**32 - 1:
            raise TypeMismatch(f"{where}: {value} is out of range for u32")
    elif rust_type == "usize":
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeMismatch(f"{where}: expected an unsigned integer, got {type(value).__name__}")
        if value < 0:
            raise TypeMismatch(f"{where}: {value} is out of range for usize")
    elif rust_type == "vec3":
        if not isinstance(value, list):
            raise TypeMismatch(f"{where}: expected an array, got {type(value).__name__}")
        if len(value) != 3:
            raise TypeMismatch(f"{where}: expected exactly 3 numbers, got {len(value)}")
        for i, item in enumerate(value):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise TypeMismatch(f"{where}[{i}]: expected a number, got {type(item).__name__}")
    elif rust_type == "command":
        if not isinstance(value, dict):
            raise TypeMismatch(f"{where}: expected an object, got {type(value).__name__}")
        for key, item in value.items():
            if key not in _COMMAND_FIELDS:
                continue  # unknown keys are ignored by the decoder
            _check(item, _COMMAND_FIELDS[key], f"{where}.{key}")
    elif rust_type == "robot":
        if not isinstance(value, dict):
            raise TypeMismatch(f"{where}: expected an object, got {type(value).__name__}")
        for key, item in value.items():
            if key not in _ROBOT_FIELDS:
                continue
            _check(item, _ROBOT_FIELDS[key], f"{where}.{key}")
    else:  # pragma: no cover - the tables above are the only source of types
        raise TypeMismatch(f"{where}: unknown type {rust_type}")


def contract_assertions(data: Any) -> list[tuple[str, bool, str]]:
    """The two things a manifest has to carry, checked by name.

    * `command.idle` is `Option<[f64; 3]>` in the daemon's Rust parser. A wrong length makes
      `serde_json::from_slice` fail, `unwrap_or_default()` hands back an EMPTY manifest, and
      every field is lost — with no log line at that site. The policy still downloads and
      still runs, just with nothing in its manifest.
    * `entry_pose` is `standing` or `seated` (`sitting` is an alias the daemon honours).
      Anything else reads as ABSENT, which means standing — so a seated policy written that
      way is installed standing and refused from the seat, the one pose it works in.
    """
    checks: list[tuple[str, bool, str]] = []
    if not isinstance(data, dict):
        return checks

    command = data.get("command")
    idle = command.get("idle") if isinstance(command, dict) else None
    if idle is None:
        checks.append((
            "command.idle is exactly three numbers", True,
            "not present — the daemon then has no unwind twist",
        ))
    elif (
        isinstance(idle, list)
        and len(idle) == 3
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in idle)
    ):
        checks.append(("command.idle is exactly three numbers", True, f"{idle}"))
    else:
        count = len(idle) if isinstance(idle, list) else "a non-list"
        checks.append((
            "command.idle is exactly three numbers", False,
            (
                f"it has {count}; the daemon's Option<[f64; 3]> rejects it, "
                "serde_json::from_slice fails, and unwrap_or_default() hands back an EMPTY "
                "manifest — every field is silently lost, with no log line"
            ),
        ))

    pose = data.get("entry_pose")
    if pose is None:
        checks.append((
            "entry_pose is a pose the daemon knows", True, "absent — the daemon reads it as standing",
        ))
    elif isinstance(pose, str) and pose.strip().lower() in ("standing", "seated", "sitting"):
        checks.append((
            "entry_pose is a pose the daemon knows", True, f"{pose.strip().lower()!r}",
        ))
    else:
        checks.append((
            "entry_pose is a pose the daemon knows", False,
            (
                f"{pose!r} reads as ABSENT, which means standing; a seated policy written that "
                "way is refused from the seat, the one pose it works in"
            ),
        ))
    return checks


@dataclass
class DecodeResult:
    """What the daemon would see, and what it would do about it."""

    discarded: bool = False
    """The whole manifest would be dropped and every field lost. The policy still runs."""
    discard_reason: str | None = None
    fields: dict[str, Any] = field(default_factory=dict)
    """The fields the daemon would actually read (empty when discarded)."""
    rejections: list[str] = field(default_factory=list)
    """The four claims the daemon refuses on, before the download."""
    add_refusal: str | None = None
    """Why `policy add` would refuse this policy as a one-shot skill."""
    install_class: str | None = None
    """a = one-shot skill, b = gait slot, c = phase slot, s = posture-flag slot."""
    commands: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    assertions: list[tuple[str, bool, str]] = field(default_factory=list)
    """Named contract checks: (what, passed, why)."""

    @property
    def accepted(self) -> bool:
        """Would the daemon take this policy at all?"""
        return not self.discarded and not self.rejections

    @property
    def installable_as_skill(self) -> bool:
        return self.accepted and self.add_refusal is None

    @property
    def assertions_ok(self) -> bool:
        """Would every field be read the way it was written?"""
        return all(passed for _, passed, _ in self.assertions)

    @property
    def strict_ok(self) -> bool:
        """Could this manifest reach a repo? Nothing refused, nothing misread, nothing warned."""
        return self.accepted and self.assertions_ok and not self.warnings

    def problems(self) -> list[str]:
        """Everything that would stop this manifest reaching a repo, in one list."""
        out: list[str] = []
        if self.discarded:
            out.append(self.discard_reason or "the whole manifest would be lost")
        out.extend(self.rejections)
        out.extend(f"{what}: {why}" for what, passed, why in self.assertions if not passed)
        out.extend(self.warnings)
        return out


def _entry_pose(manifest: dict[str, Any], warnings: list[str]) -> str:
    """`EntryPose::from_manifest`: trim, lowercase; standing / seated / sitting; anything else
    is read as ABSENT, which means standing. A prose sentence is a note for a human."""
    raw = manifest.get("entry_pose")
    if raw is None:
        return "standing"
    if not isinstance(raw, str):
        return "standing"
    value = raw.strip().lower()
    if value == "standing":
        return "standing"
    if value in ("seated", "sitting"):
        return "seated"
    warnings.append(
        f"entry_pose {raw!r} is not a pose the daemon knows; it reads as absent, "
        "which means standing — a seated policy installed this way is refused from the seat"
    )
    return "standing"


def _period_text(period: Any) -> str:
    """The period as it has to be typed: six decimals. A rounded value is a different rate."""
    if isinstance(period, (int, float)) and not isinstance(period, bool):
        return f"{float(period):.6f}"
    return "<seconds>"


def _install_class(
    manifest: dict[str, Any], raw_slot: Any = None, repo_id: str | None = None
) -> tuple[str | None, list[str]]:
    """The install route, and the commands that take it.

    `raw_slot` is the `slot` field as it appears in the file. The daemon does not read it —
    the community decoder has no such field — but a reader (and our site) needs to know which
    slot to load into, so the command names it.
    """
    command = manifest.get("command") or {}
    encoding = command.get("encoding")
    encoding = encoding.lower() if isinstance(encoding, str) else "constant"
    kind = manifest.get("kind")
    kind = kind.lower() if isinstance(kind, str) else "episodic"
    name = manifest.get("name") or "<name>"
    repo = repo_id or "<repo>"

    if encoding == "phase":
        # The period is the robot's, not the manifest's — so the number has to reach the
        # human, at the precision the manifest states it.
        period = command.get("period_s")
        return "c", [
            "# one-time on the robot: sudo robotctl configure, then under [policy]",
            "#   allow_community = true",
            (
                f"#   ground_pick_period = {_period_text(period)}   # the one correct value — "
                "do not adjust it"
            ),
            f"sudo robotctl policy load ground_pick {repo}",
        ]
    if encoding == "posture_flag":
        return "s", [f"sudo robotctl policy load sitstand {repo}"]
    if kind == "perpetual" and manifest.get("unwind_s") is None:
        slot = raw_slot if isinstance(raw_slot, str) and raw_slot else None
        return "b", [f"sudo robotctl policy load {slot if slot else '<slot>'} {repo}"]
    return "a", [
        f"sudo robotctl policy add {name} {repo}",
        f"robotctl robot do {name}",
    ]


def decode_manifest(data: Any, repo_id: str | None = None) -> DecodeResult:
    """Run the daemon's decode over a parsed manifest and report what it would do."""
    result = DecodeResult()
    result.assertions = contract_assertions(data)

    # -- the read itself. A type error anywhere loses the whole manifest. -------------------
    if not isinstance(data, dict):
        result.discarded = True
        result.discard_reason = f"the manifest is a {type(data).__name__}, not an object"
        return result
    for key, value in data.items():
        if key not in _MANIFEST_FIELDS:
            continue  # unknown keys are ignored, not an error
        try:
            _check(value, _MANIFEST_FIELDS[key], key)
        except TypeMismatch as e:
            result.discarded = True
            result.discard_reason = (
                f"{e} — serde_json::from_slice fails on this, unwrap_or_default() hands back an "
                "EMPTY manifest, and every field is silently lost. The policy still downloads "
                "and still runs."
            )
            return result

    manifest = {k: data[k] for k in _MANIFEST_FIELDS if k in data}
    result.fields = manifest

    if "policies" in data:
        result.notes.append(
            "this is a set-shaped manifest (a `policies` array). The community path ignores "
            "that array entirely — only the top-level fields are read — so the per-policy "
            "entries below it mean nothing to `policy add` / `policy load`."
        )

    # -- the four claims the daemon refuses on, before the download. ------------------------
    obs = manifest.get("obs_len")
    if obs is not None and obs != EXPECTED_OBS_LEN:
        result.rejections.append(
            f"its manifest says observation width {obs}, and this robot builds {EXPECTED_OBS_LEN}"
        )
    actions = manifest.get("action_len")
    if actions is not None and actions != EXPECTED_ACTION_LEN:
        result.rejections.append(
            f"its manifest says {actions} actions, and this robot has {EXPECTED_ACTION_LEN}"
        )
    api = manifest.get("model_api")
    if api is not None and api > EXPECTED_MODEL_API:
        result.rejections.append(
            f"it needs model API {api} and this daemon speaks {EXPECTED_MODEL_API} — "
            "update the daemon first"
        )
    model = (manifest.get("robot") or {}).get("model")
    if model is not None and model.lower() != EXPECTED_ROBOT_MODEL:
        result.rejections.append(f"it is for a {model}, and this is a {EXPECTED_ROBOT_MODEL}")

    # -- `policy add`: what a one-shot skill needs. -----------------------------------------
    command = manifest.get("command") or {}
    encoding = command.get("encoding")
    encoding_lc = encoding.lower() if isinstance(encoding, str) else None
    name = manifest.get("name") or "<name>"
    if encoding_lc not in (None, "constant"):
        if encoding_lc == "phase":
            result.add_refusal = (
                f"{name} is driven by a phase the daemon generates, so it cannot be a one-shot "
                "skill — it is a ground pick: `robotctl policy load ground_pick <source>` puts "
                "it in that slot"
            )
        elif encoding_lc == "posture_flag":
            result.add_refusal = (
                f"{name} is driven by a posture flag the daemon flips, so it cannot be a one-shot "
                "skill — it is a sit↔stand: `robotctl policy load sitstand <source>` puts it in "
                "that slot"
            )
        else:
            result.add_refusal = (
                f"{name}'s manifest says its command encoding is {encoding!r}, which this daemon "
                "does not know how to drive — a skill needs a constant command"
            )

    kind = (manifest.get("kind") or "episodic").lower()
    duration = manifest.get("duration_s")
    if kind == "perpetual" and manifest.get("unwind_s") is None:
        result.add_refusal = result.add_refusal or (
            f"{name} has no length of its own — say how long with `--hold`. It is a gait, so "
            "the route that fits it is `robotctl policy load <slot> <repo>`."
        )
    if kind == "episodic" and encoding_lc in (None, "constant") and (duration is None or duration <= 0):
        result.add_refusal = result.add_refusal or (
            f"{name}'s manifest does not say how long it runs; give `--hold <seconds>`"
        )

    # -- what is left after the read, and what it means. ------------------------------------
    result.install_class, result.commands = _install_class(manifest, data.get("slot"), repo_id)
    _entry_pose(manifest, result.warnings)

    if encoding_lc == "phase":
        period = command.get("period_s")
        result.notes.append(
            "a phase policy's period is NOT read from this manifest: the community decoder "
            "parses `period_s` and then drops it, and the daemon drives the phase at the "
            "robot's own `[policy] ground_pick_period` — which on a stock robot is the "
            "OFFICIAL ground pick's rate, not ours"
            + (f" (this manifest says {period})" if period is not None else "")
        )
        result.notes.append(
            f"the daemon hands a phase policy back at {GROUND_PICK_END_PHASE} of the cycle and "
            "has no config key for it, so the move has to be over by then"
        )
        if period is not None:
            result.notes.append(
                "`ground_pick_period` is not validated on the daemon side at all — zero, a "
                "negative number or a wild value are accepted and trusted. Zero jumps the "
                "phase past the hand-back on the first tick, so the move never runs; a "
                "negative number never reaches the hand-back, so the ground pick never ends "
                "and the robot stays locked in the reach pose; a much larger period feeds "
                "the network phase samples it never saw. The number above is the one to "
                "type, exactly as written — do not adjust it."
            )
    if encoding_lc == "posture_flag":
        result.notes.append(
            "a posture-flag policy's `ramp_s` is only read from the official set, so the "
            "sit↔stand transition does not ramp on a community repo"
        )

    raw_slot = data.get("slot")
    if raw_slot is not None and raw_slot not in SLOTS:
        result.warnings.append(f"slot {raw_slot!r} is not one the daemon knows: {SLOTS}")
    if raw_slot is not None:
        result.notes.append(
            f"`slot` ({raw_slot!r}) is display-only — the community decoder does not read it, and "
            "it never reaches the daemon. The slot is the argument of "
            f"`robotctl policy load <slot> <repo>`; loading this policy into a slot other than "
            f"`{raw_slot}` runs it on a command it was never trained on."
        )

    dropped = [key for key in ("training", "eval", "media", "slot") if key in data]
    if dropped:
        result.notes.append(
            "the community decoder drops "
            + ", ".join(f"`{key}`" for key in dropped)
            + " — they are for the reader and for our site, not for the robot"
        )

    if repo_id:
        owner = repo_id.split("/", 1)[0]
        if owner != OFFICIAL_ORG:
            result.notes.append(
                f"{repo_id} is a community repo, so the robot refuses to download it until "
                "`policy.allow_community` is true (`sudo robotctl configure`). Only the org "
                f"`{OFFICIAL_ORG}` is trusted by default."
            )

    return result


def check_manifest(data: Any, repo_id: str | None = None, strict: bool = True) -> DecodeResult:
    """Decode a manifest and, in strict mode, insist that nothing about it is off.

    Strict is what a publisher wants: a manifest that would be refused, or that a field would
    be read differently from how it was written, must not reach a repo. The verdict is on
    `DecodeResult.strict_ok`; the reasons are in `DecodeResult.problems()`.
    """
    return decode_manifest(data, repo_id)


def format_report(result: DecodeResult, path: Path | str = "") -> str:
    """The report a person reads: the assertions, then the verdict, then the instructions."""
    lines: list[str] = []
    if path:
        lines.append(f"== {path}")
    for what, passed, why in result.assertions:
        lines.append(f"   assert {what}: {'ok' if passed else 'FAIL'} — {why}")
    if result.discarded:
        lines.append("   DISCARDED: the whole manifest would be lost.")
        lines.append(f"   {result.discard_reason}")
        return "\n".join(lines) + "\n"
    lines.append(f"   accepted by the daemon: {result.accepted}")
    for rejection in result.rejections:
        lines.append(f"   REFUSED: {rejection}")
    if result.add_refusal:
        lines.append(f"   `policy add` REFUSES: {result.add_refusal}")
    if result.install_class:
        lines.append(f"   install class: {result.install_class}")
        for command in result.commands:
            lines.append(f"     {command}")
    for warning in result.warnings:
        lines.append(f"   ! {warning}")
    for note in result.notes:
        lines.append(f"   - {note}")
    return "\n".join(lines) + "\n"


def load_and_check(path: Path, repo_id: str | None = None, strict: bool = True) -> DecodeResult:
    """Read a manifest file and decode it."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return check_manifest(data, repo_id, strict)
