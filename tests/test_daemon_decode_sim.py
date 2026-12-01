"""What the daemon would make of a manifest, reproduced on a laptop.

The two failures this exists to catch are invisible in the manifest itself:

* a field of the wrong type makes the daemon's `serde_json::from_slice(...).unwrap_or_default()`
  hand back an EMPTY manifest — the policy still downloads and still runs, and every field is
  silently lost, with no log at that site;
* a phase policy's `period_s` is parsed and then dropped before it reaches the controller, so
  the period the robot actually uses is the robot's own.

The manifests below are the ones that exist in the world: the community convention's
published example, the official set, and the ones we write.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]


def _load_sim():
    """The script lives in scripts/, which is not a package. Load it by path."""
    path = _ROOT / "scripts" / "daemon_decode_sim.py"
    spec = importlib.util.spec_from_file_location("daemon_decode_sim", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses needs the module registered
    spec.loader.exec_module(module)
    return module


sim = _load_sim()


# `RemiFabre/microduck-flamingo-cycle`'s published manifest: the community convention this
# schema had to stay compatible with. Note `duration_s: null` and a `twist` that is an ARRAY
# of strings — both fine, because `duration_s` is an Option and `twist` is never read.
FLAMINGO = {
    "schema_version": 2,
    "model_api": 1,
    "name": "flamingo-cycle",
    "kind": "perpetual",
    "obs_len": 61,
    "action_len": 14,
    "action_scale": 1.0,
    "entry_pose": "standing",
    "duration_s": None,
    "description": "Stand on one foot, either side, on command.",
    "command": {
        "twist": ["flag: 0 = two feet, 1 = one foot", "side: +1 right down", "unused"],
        "head": "unused (zeros)",
        "body": "unused (zeros)",
        "idle": [0, 0, 0],
    },
    "robot": {"model": "microduck", "hw_rev": 1, "servos": "xl330", "control_hz": 50},
    "training": {"task_id": "Mjlab-FlamingoCycleHard-Flat-MicroDuck"},
}

# The official set, as uploaded. Its shape is a `policies` array — the community path ignores
# that array and reads only the top-level fields.
OFFICIAL_SET = {
    "schema_version": 2,
    "model_api": 1,
    "obs_len": 61,
    "action_len": 14,
    "robot": {"model": "microduck", "hw_rev": 1, "servos": "xl330", "control_hz": 50},
    "policies": [
        {
            "file": "alpha_ground_pick.onnx", "name": "ground_pick", "kind": "episodic",
            "duration_s": 2.8,
            "command": {"encoding": "phase", "slots": "twist.vx,twist.vy", "period_s": 4.0, "end_phase": 0.7},
        },
    ],
}


# -- the silent failure ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutate, why",
    [
        (lambda m: m["command"].__setitem__("idle", [0.0, 0.0]), "exactly 3"),
        (lambda m: m["command"].__setitem__("idle", [0.0, 0.0, 0.0, 0.0]), "exactly 3"),
        (lambda m: m["command"].__setitem__("idle", "zeros"), "expected an array"),
        (lambda m: m.__setitem__("duration_s", "4.0"), "expected a number"),
        (lambda m: m.__setitem__("duration_s", True), "expected a number"),
        (lambda m: m.__setitem__("obs_len", 61.0), "unsigned integer"),
        (lambda m: m.__setitem__("obs_len", -61), "out of range"),
        (lambda m: m.__setitem__("model_api", -1), "out of range"),
        (lambda m: m.__setitem__("name", 7), "expected a string"),
        (lambda m: m.__setitem__("chain", "yes"), "expected a boolean"),
        (lambda m: m.__setitem__("chain", None), "expected a boolean"),
        (lambda m: m.__setitem__("robot", "microduck"), "expected an object"),
        (lambda m: m.__setitem__("command", []), "expected an object"),
    ],
)
def test_one_wrong_type_loses_the_whole_manifest(mutate, why):
    """One field of the wrong type is not a field error — `from_slice` fails, and
    `unwrap_or_default()` hands back an empty manifest. Every field is lost."""
    manifest = json.loads(json.dumps(FLAMINGO))
    mutate(manifest)
    result = sim.decode_manifest(manifest)
    assert result.discarded, "the manifest would have been silently emptied"
    assert why in result.discard_reason
    assert result.fields == {}
    assert not result.accepted


def test_a_null_is_not_a_wrong_type():
    """`duration_s: null` is a good manifest: `Option<f64>` takes a null. The published
    community example has exactly that."""
    result = sim.decode_manifest(FLAMINGO)
    assert not result.discarded
    assert result.accepted


def test_unknown_keys_are_ignored_rather_than_fatal():
    manifest = json.loads(json.dumps(FLAMINGO))
    manifest["something_new"] = {"a": 1}
    manifest["command"]["slots"] = "twist.vx,twist.vy"
    manifest["command"]["sit"] = 1.0
    manifest["robot"]["hw_rev"] = 1
    result = sim.decode_manifest(manifest)
    assert not result.discarded
    assert result.accepted


# -- the four claims the daemon refuses on ------------------------------------------------------


@pytest.mark.parametrize(
    "mutate, why",
    [
        (lambda m: m.__setitem__("obs_len", 51), "observation width 51"),
        (lambda m: m.__setitem__("action_len", 12), "12 actions"),
        (lambda m: m.__setitem__("model_api", 2), "model API 2"),
        (lambda m: m.__setitem__("robot", {"model": "reachy"}), "it is for a reachy"),
    ],
)
def test_a_present_and_wrong_claim_is_refused(mutate, why):
    manifest = json.loads(json.dumps(FLAMINGO))
    mutate(manifest)
    result = sim.decode_manifest(manifest)
    assert not result.accepted
    assert len(result.rejections) == 1
    assert why in result.rejections[0]


def test_absence_is_not_evidence():
    """A robot refuses a policy only on a claim that is present and wrong."""
    result = sim.decode_manifest({"name": "something", "unknown_field": 3})
    assert result.accepted
    assert result.rejections == []


def test_the_robot_model_is_compared_without_case():
    manifest = json.loads(json.dumps(FLAMINGO))
    manifest["robot"] = {"model": "MicroDuck"}
    assert sim.decode_manifest(manifest).accepted


# -- the `policy add` refusal --------------------------------------------------------------------


def test_a_phase_policy_cannot_be_a_one_shot_skill():
    manifest = {
        "schema_version": 2, "model_api": 1, "obs_len": 61, "action_len": 14,
        "robot": {"model": "microduck"},
        "name": "cmu43-walk", "kind": "episodic", "duration_s": 9.42,
        "slot": "ground_pick",
        "command": {"encoding": "phase", "idle": [0.0, 0.0, 0.0], "period_s": 13.457143, "end_phase": 0.7},
    }
    result = sim.decode_manifest(manifest)
    assert result.accepted  # the daemon will run it
    assert result.add_refusal is not None
    assert "ground_pick" in result.add_refusal
    assert result.install_class == "c"
    assert any("policy load ground_pick" in c for c in result.commands)
    # The period is the robot's, and the reader has to know that.
    assert any("ground_pick_period" in note for note in result.notes)


def test_a_posture_flag_policy_cannot_be_a_one_shot_skill_either():
    manifest = {
        "name": "sitstand", "kind": "scripted",
        "command": {"encoding": "posture_flag", "idle": [0.0, 0.0, 0.0]},
    }
    result = sim.decode_manifest(manifest)
    assert result.add_refusal is not None
    assert "sitstand" in result.add_refusal
    assert result.install_class == "s"


def test_an_unknown_encoding_is_refused():
    manifest = {"name": "x", "kind": "episodic", "duration_s": 1.0,
                "command": {"encoding": "telepathy", "idle": [0.0, 0.0, 0.0]}}
    result = sim.decode_manifest(manifest)
    assert result.add_refusal is not None
    assert "telepathy" in result.add_refusal


def test_a_constant_episodic_policy_is_a_skill():
    manifest = {
        "name": "polite-bow", "kind": "episodic", "duration_s": 4.0,
        "command": {"encoding": "constant", "idle": [0.0, 0.0, 0.0]},
    }
    result = sim.decode_manifest(manifest)
    assert result.accepted
    assert result.add_refusal is None
    assert result.install_class == "a"
    assert "sudo robotctl policy add polite-bow <repo>" in result.commands


def test_a_gait_is_refused_as_a_skill_but_loads_into_a_slot():
    manifest = {
        "name": "my-walk", "kind": "perpetual", "slot": "walk",
        "command": {"encoding": "constant", "idle": [0.0, 0.0, 0.0]},
    }
    result = sim.decode_manifest(manifest)
    assert result.accepted
    assert result.add_refusal is not None
    assert "--hold" in result.add_refusal
    assert result.install_class == "b"
    assert "sudo robotctl policy load walk <repo>" in result.commands


# -- what the reader is told ---------------------------------------------------------------------


def test_an_unrecognised_entry_pose_reads_as_standing_and_says_so():
    manifest = {
        "name": "x", "kind": "episodic", "duration_s": 1.0,
        "entry_pose": "sitting, after the official alpha_sitstand policy sits the duck down",
        "command": {"encoding": "constant", "idle": [0.0, 0.0, 0.0]},
    }
    result = sim.decode_manifest(manifest)
    assert any("entry_pose" in w for w in result.warnings)


def test_sitting_is_an_alias_for_seated():
    manifest = {
        "name": "x", "kind": "episodic", "duration_s": 1.0, "entry_pose": "Sitting",
        "command": {"encoding": "constant", "idle": [0.0, 0.0, 0.0]},
    }
    result = sim.decode_manifest(manifest)
    assert not any("entry_pose" in w for w in result.warnings)


def test_a_community_repo_needs_allow_community():
    result = sim.decode_manifest(FLAMINGO, "RemiFabre/microduck-flamingo-cycle")
    assert any("allow_community" in note for note in result.notes)
    official = sim.decode_manifest(FLAMINGO, "pollen-robotics/microduck-policies")
    assert not any("allow_community" in note for note in official.notes)


def test_a_set_shaped_manifest_says_the_array_is_ignored():
    result = sim.decode_manifest(OFFICIAL_SET)
    assert result.accepted
    assert any("policies" in note for note in result.notes)


# -- the command line ----------------------------------------------------------------------------


def test_the_command_line_fails_on_a_mangled_manifest(tmp_path, capsys):
    bad = tmp_path / "manifest.json"
    bad.write_text(json.dumps({**FLAMINGO, "command": {"idle": [0.0, 0.0]}}))
    assert sim.main([str(bad)]) == 1
    assert "DISCARDED" in capsys.readouterr().out


def test_the_command_line_passes_on_a_good_one(tmp_path):
    good = tmp_path / "manifest.json"
    good.write_text(json.dumps(FLAMINGO))
    assert sim.main([str(good)]) == 0
