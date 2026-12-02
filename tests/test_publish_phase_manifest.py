"""The publish pipeline for the policies a community robot can actually install.

Two families here, and the daemon treats them differently:

* a **constant-command** policy is a skill the owner triggers — `robotctl policy add`;
* a **phase-driven** policy is one the daemon drives itself, so it can only go into the
  `ground_pick` slot, at a period the ROBOT holds rather than the manifest.

Upstream's own publisher only builds the first family. These tests pin the second one, the
recipe that makes it playable to the end, and the paths the publisher writes.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from mjlab_microduck.publish import manifest as m

_ROOT = Path(__file__).resolve().parents[1]

#: The real `subprocess.run`, kept before anything patches it: the publisher also shells out
#: to git for the provenance, and that call must keep working.
_REAL_RUN = subprocess.run


def _tiny_policy(path: Path, obs_len: int = m.OBS_LEN, action_len: int = m.ACTION_LEN) -> Path:
    """A one-layer 'policy' with the daemon's shape, so the ONNX checks run without torch."""
    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.normal(0, 0.1, (obs_len, action_len)).astype(np.float32), "W")
    node = helper.make_node("MatMul", ["obs", "W"], ["actions"])
    graph = helper.make_graph(
        [node], "policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, obs_len])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, action_len])],
        initializer=[w],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


# -- the phase family -------------------------------------------------------------------------


def test_a_phase_manifest_is_the_ground_pick_shape():
    built = m.build_phase_manifest(
        name="cmu43-walk", description="Walks.", period_s=13.457142857142858,
    )
    m.validate_manifest(built)
    assert built["kind"] == "episodic"
    assert built["slot"] == "ground_pick"
    assert built["command"]["encoding"] == "phase"
    assert built["command"]["period_s"] == pytest.approx(13.457142857142858)
    assert built["command"]["end_phase"] == 0.7
    assert built["command"]["idle"] == [0.0, 0.0, 0.0]
    # The daemon hands back at end_phase, so that is how long the policy gets.
    assert built["duration_s"] == pytest.approx(9.42)
    assert built["duration_s"] == pytest.approx(built["command"]["period_s"] * 0.7)


def test_the_end_phase_default_is_the_daemons_own_number():
    """`robotd-params`' DEFAULT_GROUND_PICK_END_PHASE, which upstream's infer_policy.py
    mirrors with `if new_phase >= 0.7`. There is no config key for it."""
    assert m.PHASE_END_PHASE == 0.7
    built = m.build_phase_manifest(name="p", description="d", period_s=4.0)
    assert built["command"]["end_phase"] == 0.7
    assert built["duration_s"] == pytest.approx(2.8)


def test_the_official_sets_own_phase_entry_is_what_we_write():
    """`alpha_ground_pick`: period_s 4.0, end_phase 0.7, duration_s 2.8 — a 2.8 s move
    inside a 4 s phase. The recipe reproduces it exactly."""
    official = {
        "file": "alpha_ground_pick.onnx", "name": "ground_pick", "kind": "episodic",
        "duration_s": 2.8,
        "command": {"encoding": "phase", "slots": "twist.vx,twist.vy", "period_s": 4.0, "end_phase": 0.7},
    }
    m.validate_manifest(official)
    ours = m.build_phase_manifest(name="ground_pick", description="d", period_s=4.0)
    assert ours["duration_s"] == official["duration_s"]
    assert ours["command"]["period_s"] == official["command"]["period_s"]
    assert ours["command"]["end_phase"] == official["command"]["end_phase"]


@pytest.mark.parametrize(
    "kwargs, why",
    [
        (dict(period_s=0.0), "period_s"),
        (dict(period_s=-1.0), "period_s"),
        (dict(period_s=4.0, end_phase=0.0), "end_phase"),
        (dict(period_s=4.0, end_phase=1.0), "end_phase"),
        (dict(period_s=4.0, end_phase=1.5), "end_phase"),
        (dict(period_s=4.0, slot="walk"), "ground_pick"),
        (dict(period_s=4.0, chain=True), "chain"),
        (dict(period_s=4.0, unwind_s=1.0), "unwind_s"),
    ],
)
def test_the_phase_builder_refuses_what_the_daemon_cannot_drive(kwargs, why):
    with pytest.raises(m.ManifestError, match=why):
        m.build_manifest(name="x", kind="episodic", description="d", encoding="phase", **kwargs)


def test_a_phase_policy_must_be_episodic():
    with pytest.raises(m.ManifestError, match="episodic"):
        m.build_manifest(name="x", kind="perpetual", description="d", encoding="phase", period_s=4.0)


def test_an_end_phase_the_daemon_does_not_use_is_refused():
    """The daemon has no config key for the hand-back point — it is 0.7, always.

    A manifest claiming another one describes a move the robot will cut short, and a
    duration_s derived from it is a number nobody will ever see the policy reach.
    """
    with pytest.raises(m.ManifestError, match="end_phase"):
        m.build_manifest(
            name="x", kind="episodic", description="d", encoding="phase",
            period_s=4.0, end_phase=0.9,
        )
    good = m.build_phase_manifest(name="p", description="d", period_s=4.0)
    tampered = json.loads(json.dumps(good))
    tampered["command"]["end_phase"] = 0.9
    with pytest.raises(m.ManifestError, match="end_phase"):
        m.validate_manifest(tampered)


def test_a_duration_that_contradicts_the_period_is_refused():
    with pytest.raises(m.ManifestError, match="duration_s"):
        m.build_manifest(
            name="x", kind="episodic", description="d", encoding="phase",
            period_s=4.0, end_phase=0.7, duration_s=3.0,
        )


def test_validate_manifest_checks_the_phase_invariants_too():
    good = m.build_phase_manifest(name="p", description="d", period_s=4.0)
    m.validate_manifest(good)
    bad = json.loads(json.dumps(good))
    bad["command"]["period_s"] = 0.0
    with pytest.raises(m.ManifestError, match="period_s"):
        m.validate_manifest(bad)
    bad = json.loads(json.dumps(good))
    bad["command"]["end_phase"] = 1.4
    with pytest.raises(m.ManifestError, match="end_phase"):
        m.validate_manifest(bad)
    bad = json.loads(json.dumps(good))
    bad["duration_s"] = 3.0
    with pytest.raises(m.ManifestError, match="duration_s"):
        m.validate_manifest(bad)


# -- the constant family did not move ----------------------------------------------------------


def test_the_constant_family_is_byte_identical_to_what_it_was():
    """The upstream publisher only builds constant-command policies, and its tests pin the
    bytes. Adding the phase family must not have changed one of them."""
    built = m.build_manifest(
        name="polite-bow", kind="episodic", description="Bows.", duration_s=4.0,
        training={"task_id": "Mjlab-PoliteBow-Flat-MicroDuck", "commit": "abc"},
    )
    assert built == {
        "schema_version": 2,
        "model_api": 1,
        "obs_len": 61,
        "action_len": 14,
        "robot": {"model": "microduck", "hw_rev": 1, "servos": "xl330", "control_hz": 50},
        "name": "polite-bow",
        "kind": "episodic",
        "entry_pose": "standing",
        "description": "Bows.",
        "command": {
            "encoding": "constant",
            "idle": [0.0, 0.0, 0.0],
            "twist": "unused (zeros)",
            "head": "unused (zeros)",
            "body": "unused (zeros)",
        },
        "duration_s": 4.0,
        "chain": False,
        "training": {"task_id": "Mjlab-PoliteBow-Flat-MicroDuck", "commit": "abc"},
    }


def test_a_perpetual_policy_still_has_no_length_of_its_own():
    gait = m.build_manifest(name="my-walk", kind="perpetual", description="Walks.", slot="walk")
    assert gait["duration_s"] is None and "unwind_s" not in gait


# -- which route a policy takes ------------------------------------------------------------------


def test_the_install_class_follows_the_command_channel():
    skill = m.build_manifest(name="s", kind="episodic", description="d", duration_s=1.0)
    gait = m.build_manifest(name="g", kind="perpetual", description="d", slot="walk")
    hold = m.build_manifest(name="h", kind="perpetual", description="d", unwind_s=1.5)
    phase = m.build_phase_manifest(name="p", description="d", period_s=4.0)
    posture = m.build_manifest(
        name="f", kind="scripted", description="d", encoding="posture_flag",
    )
    assert m.install_class(skill) == "a"
    assert m.install_class(gait) == "b"
    assert m.install_class(hold) == "a"
    assert m.install_class(phase) == "c"
    assert m.install_class(posture) == "s"


def test_a_phase_policy_is_loaded_into_a_slot_not_added_as_a_skill():
    """`robotctl policy add` refuses a phase policy by name — the daemon guards on the
    encoding, so the only route is the slot the daemon drives the phase in."""
    phase = m.build_phase_manifest(name="cmu43-walk", description="d", period_s=13.457142857)
    commands = m.install_commands(phase, "u/microduck-cmu43-walk")
    assert "policy add" not in commands
    assert "sudo robotctl policy load ground_pick u/microduck-cmu43-walk" in commands
    # The period is the robot's, so the reader is told to configure it.
    assert "ground_pick_period = 13.457143" in commands
    assert "allow_community = true" in commands


def test_a_posture_flag_policy_goes_to_the_sitstand_slot():
    posture = m.build_manifest(
        name="sitstand", kind="scripted", description="d", encoding="posture_flag",
    )
    assert m.install_commands(posture, "u/microduck-sitstand") == (
        "sudo robotctl policy load sitstand u/microduck-sitstand"
    )


def test_the_constant_install_commands_are_unchanged():
    skill = m.build_manifest(name="bow", kind="episodic", description="d", duration_s=4.0)
    assert m.install_commands(skill, "u/microduck-bow") == (
        "sudo robotctl policy add bow u/microduck-bow\nrobotctl robot do bow"
    )
    gait = m.build_manifest(name="walk", kind="perpetual", description="d", slot="walk")
    assert m.install_commands(gait, "u/microduck-walk") == (
        "sudo robotctl policy load walk u/microduck-walk"
    )


def test_the_readme_says_the_period_is_not_the_manifests_to_decide():
    phase = m.build_phase_manifest(name="cmu43-walk", description="d", period_s=13.457142857)
    readme = m.render_readme(phase, "u/microduck-cmu43-walk")
    assert "ground_pick_period" in readme
    assert "read by nobody" in readme


# -- the preview clip ---------------------------------------------------------------------------


def test_the_preview_lands_where_the_robots_search_looks_first():
    """`updater/src/policy.rs`'s `preview_in`: `media/preview.mp4`, then `preview.mp4`, then
    any `preview*` video, then any video, then any gif. `replay.mp4` is the Hub's replay
    widget's name, not the robot's first choice."""
    assert m.PREVIEW_FILE == "media/preview.mp4"
    assert m.REPLAY_FILE == "replay.mp4"


# -- publishing a training run directory ---------------------------------------------------------


def _run_dir(tmp_path: Path, onnx_name: str = "run.onnx", checkpoints: tuple[int, ...] = (0, 4)) -> Path:
    """A training run directory, the way mjlab leaves one."""
    run = tmp_path / "logs" / "rsl_rl" / "expressive_cmu43t01walk" / "2026-12-01_14-23-16_run"
    run.mkdir(parents=True)
    _tiny_policy(run / onnx_name)
    for iteration in checkpoints:
        (run / f"model_{iteration}.pt").write_bytes(b"not a real checkpoint")
    return run


def test_a_run_directory_is_published_without_wandb(tmp_path, monkeypatch):
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert run(PublishConfig(
        repo="u/microduck-cmu43-walk",
        kind="episodic",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457142857142858,
        license="CMU Graphics Lab mocap - free for all uses",
        dry_run=True,
    )) == 0

    written = json.loads((tmp_path / "publish-cmu43-walk" / "manifest.json").read_text())
    assert written["command"]["encoding"] == "phase"
    assert written["command"]["period_s"] == pytest.approx(13.457142857142858)
    assert written["duration_s"] == pytest.approx(9.42)
    assert written["slot"] == "ground_pick"
    # The class is recorded so our site does not have to re-derive it.
    assert written["eval"]["install_class"] == "c"
    assert written["eval"]["license"] == "CMU Graphics Lab mocap - free for all uses"
    # The provenance comes from the run directory, not from wandb.
    assert written["training"]["run"] == "2026-12-01_14-23-16_run"
    assert written["training"]["checkpoint"] == 4
    assert (tmp_path / "publish-cmu43-walk" / "policy.onnx").is_file()
    assert (tmp_path / "publish-cmu43-walk" / "README.md").is_file()


def _write_env_yaml(run_dir: Path, period: float) -> None:
    """The training config a run directory carries: the phase period the policy trained at."""
    env_yaml = run_dir / "params" / "env.yaml"
    env_yaml.parent.mkdir(parents=True, exist_ok=True)
    env_yaml.write_text(f"commands:\n  twist:\n    period: {period}\n")


def test_the_manifest_records_the_period_the_policy_was_trained_at(tmp_path, monkeypatch):
    """The install period and the training period are two different facts, and only the first
    one used to be recorded. The daemon does not validate the number it is given, so a policy
    trained at the wrong rate looks exactly like one that works — the mismatch has to travel
    with the policy, in the manifest, where the installer can see it."""
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    _write_env_yaml(run_dir, 9.42)
    monkeypatch.chdir(tmp_path)
    assert run(PublishConfig(
        repo="u/microduck-cmu43-walk",
        kind="episodic",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457142857142858,
        dry_run=True,
    )) == 0

    staged = tmp_path / "publish-cmu43-walk"
    written = json.loads((staged / "manifest.json").read_text())
    assert written["training"]["trained_period_s"] == pytest.approx(9.42)
    assert written["command"]["period_s"] == pytest.approx(13.457142857142858)

    # and the README says what the difference means, because that is what a visitor reads.
    readme = (staged / "README.md").read_text()
    assert "trained_period_s" in readme
    assert "70%" in readme


def test_the_manifest_leaves_the_trained_period_out_when_the_run_does_not_say(tmp_path, monkeypatch):
    """A policy published from a bare ONNX has no training config to read — the field is
    absent, not zero."""
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert run(PublishConfig(
        repo="u/microduck-cmu43-walk",
        kind="episodic",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457142857142858,
        dry_run=True,
    )) == 0

    written = json.loads((tmp_path / "publish-cmu43-walk" / "manifest.json").read_text())
    assert "trained_period_s" not in written.get("training", {})


def test_the_readme_says_so_when_the_two_periods_agree(tmp_path, monkeypatch):
    """A policy trained at the rate the robot drives it at is the normal case: no warning."""
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    _write_env_yaml(run_dir, 13.457142857142858)
    monkeypatch.chdir(tmp_path)
    assert run(PublishConfig(
        repo="u/microduck-cmu43-walk",
        kind="episodic",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457142857142858,
        dry_run=True,
    )) == 0

    readme = (tmp_path / "publish-cmu43-walk" / "README.md").read_text()
    assert "trained_period_s" in readme
    assert "does not match" not in readme
    assert "the rate the policy was trained at" in readme


def test_a_difference_inside_a_tenth_of_a_percent_is_not_a_mismatch(tmp_path, monkeypatch):
    """The two numbers are rounded to six decimals on the way in and out, so the comparison
    has to be relative — the site compares them the same way, so the two never contradict."""
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    _write_env_yaml(run_dir, 13.4571430)
    monkeypatch.chdir(tmp_path)
    assert run(PublishConfig(
        repo="u/microduck-cmu43-walk",
        kind="episodic",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457143,
        dry_run=True,
    )) == 0

    readme = (tmp_path / "publish-cmu43-walk" / "README.md").read_text()
    assert "does not match" not in readme


def test_a_slower_robot_period_says_the_policy_meets_phases_it_never_saw(tmp_path, monkeypatch):
    """The other direction is not the same failure. The robot drives the phase slower than the
    policy expects, so the move ends early — and the robot keeps feeding the policy phase
    samples it has never seen."""
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    _write_env_yaml(run_dir, 15.0)
    monkeypatch.chdir(tmp_path)
    assert run(PublishConfig(
        repo="u/microduck-cmu43-walk",
        kind="episodic",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457142857142858,
        dry_run=True,
    )) == 0

    readme = (tmp_path / "publish-cmu43-walk" / "README.md").read_text()
    assert "phase samples it never saw" in readme
    # and the number is printed the way the reader has to type it — six decimals, verbatim.
    assert "`15.000000`" in readme


def test_the_trained_period_is_read_from_the_twist_command(tmp_path):
    """The env config carries other periods (the obs delays, the actuators); only the twist
    command's one is the phase."""
    from mjlab_microduck.publish import manifest as m

    run_dir = tmp_path / "run"
    (run_dir / "params").mkdir(parents=True)
    (run_dir / "params" / "env.yaml").write_text(
        "commands:\n"
        "  twist:\n"
        "    period: 13.457143\n"
        "  head:\n"
        "    period: 99.0\n"
    )
    assert m.read_trained_period(run_dir) == pytest.approx(13.457143)
    assert m.read_trained_period(tmp_path / "nothing") is None


def test_the_publisher_refuses_an_install_class_that_contradicts_the_manifest(tmp_path, monkeypatch):
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        run(PublishConfig(
            repo="u/microduck-cmu43-walk",
            kind="episodic",
            from_run_dir=str(run_dir),
            encoding="phase",
            period_s=13.457142857142858,
            install_class="a",
            dry_run=True,
        ))
    assert exit_info.value.code == 2


def test_the_publisher_writes_the_preview_at_both_paths(tmp_path, monkeypatch):
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    clip = tmp_path / "rollout.mp4"
    clip.write_bytes(b"not a real mp4")
    monkeypatch.chdir(tmp_path)
    assert run(PublishConfig(
        repo="u/microduck-cmu43-walk",
        kind="episodic",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457142857142858,
        video=str(clip),
        dry_run=True,
    )) == 0
    staged = tmp_path / "publish-cmu43-walk"
    assert (staged / "media" / "preview.mp4").is_file()
    assert (staged / "replay.mp4").is_file()


def test_a_run_directory_and_a_task_are_one_source_not_two(tmp_path, monkeypatch):
    """`--task` names the task the run trained; it is not a second source of weights."""
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert run(PublishConfig(
        repo="u/microduck-cmu43-walk",
        kind="episodic",
        task="Mjlab-Expressive-Cmu43T01Walk-MicroDuck",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457142857142858,
        dry_run=True,
    )) == 0
    written = json.loads((tmp_path / "publish-cmu43-walk" / "manifest.json").read_text())
    assert written["training"]["task_id"] == "Mjlab-Expressive-Cmu43T01Walk-MicroDuck"


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(onnx="out.onnx", from_run_dir="run"),
        dict(onnx="out.onnx", task="Mjlab-StandUp-Flat-MicroDuck"),
        dict(from_run_dir="run", checkpoint_file="model_4.pt"),
    ],
)
def test_two_sources_are_refused(kwargs):
    from mjlab_microduck.publish.cli import PublishConfig, run

    with pytest.raises(SystemExit) as exit_info:
        run(PublishConfig(repo="u/microduck-x", kind="episodic", **kwargs))
    assert exit_info.value.code == 2


# -- provenance says where the code actually is ---------------------------------------------------


def test_the_provenance_repo_is_the_checkout_not_a_constant():
    """A policy trained in a fork must not claim it came from upstream: provenance that
    names the wrong repo is worse than no provenance."""
    remote = m.remote_repo()
    assert remote == "youttiao/microduck_rl"
    assert remote != m.DEFAULT_REPO


def test_the_published_provenance_names_the_checkout(tmp_path, monkeypatch):
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert run(PublishConfig(
        repo="u/microduck-cmu43-walk",
        kind="episodic",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457142857142858,
        dry_run=True,
    )) == 0
    written = json.loads((tmp_path / "publish-cmu43-walk" / "manifest.json").read_text())
    assert written["training"]["repo"] == m.remote_repo()


def test_the_repo_id_takes_its_owner_from_the_account_you_are_logged_in_as(monkeypatch):
    from mjlab_microduck.publish import cli

    monkeypatch.setattr(cli, "_default_owner", lambda: "someone")
    repo_id, name = cli._resolve_repo(cli.PublishConfig(name="cmu43-walk"))
    assert repo_id == "someone/microduck-cmu43-walk"
    assert name == "cmu43-walk"
    # A bare repo name keeps its name and takes the same owner.
    repo_id, name = cli._resolve_repo(cli.PublishConfig(repo="microduck-other"))
    assert repo_id == "someone/microduck-other"
    assert name == "other"


def test_an_explicit_owner_is_left_alone(monkeypatch):
    from mjlab_microduck.publish import cli

    def _no_network() -> str | None:
        raise AssertionError("an explicit owner must not need the Hub")

    monkeypatch.setattr(cli, "_default_owner", _no_network)
    repo_id, name = cli._resolve_repo(cli.PublishConfig(repo="someone/microduck-x"))
    assert repo_id == "someone/microduck-x"
    assert name == "x"


def test_without_a_name_or_a_repo_there_is_nothing_to_publish_to(monkeypatch):
    from mjlab_microduck.publish import cli

    monkeypatch.setattr(cli, "_default_owner", lambda: "someone")
    with pytest.raises(SystemExit) as exit_info:
        cli._resolve_repo(cli.PublishConfig())
    assert exit_info.value.code == 2


# -- the entry pose the daemon can read -----------------------------------------------------------


def test_the_publisher_refuses_an_entry_pose_the_daemon_cannot_read():
    """The daemon knows `standing` and `seated` (`sitting` is an alias). Anything else reads
    as absent, which means standing — a seated policy written that way is refused from the
    seat, the one pose it works in."""
    with pytest.raises(m.ManifestError, match="entry_pose"):
        m.build_manifest(
            name="x", kind="episodic", description="d", duration_s=1.0,
            entry_pose="sitting, after the official alpha_sitstand policy sits the duck down",
        )


def test_sitting_is_written_as_the_canonical_seated():
    built = m.build_manifest(
        name="x", kind="episodic", description="d", duration_s=1.0, entry_pose="Sitting",
    )
    assert built["entry_pose"] == "seated"
    assert m.build_manifest(
        name="x", kind="episodic", description="d", duration_s=1.0, entry_pose="standing",
    )["entry_pose"] == "standing"


def test_the_idle_is_always_exactly_three_numbers():
    """`Option<[f64; 3]>` in the daemon: a wrong length silently discards the whole manifest."""
    built = m.build_manifest(name="x", kind="episodic", description="d", duration_s=1.0)
    assert built["command"]["idle"] == [0.0, 0.0, 0.0]
    assert len(built["command"]["idle"]) == 3
    with pytest.raises(m.ManifestError, match="idle"):
        m.build_manifest(name="x", kind="episodic", description="d", duration_s=1.0, idle=(0.0, 0.0))


def test_the_model_card_uses_the_right_article():
    skill = m.build_manifest(name="x", kind="episodic", description="d", duration_s=1.0)
    gait = m.build_manifest(name="x", kind="perpetual", description="d", slot="walk")
    assert "An **episodic** policy" in m.render_readme(skill, "u/microduck-x")
    assert "A **perpetual** policy" in m.render_readme(gait, "u/microduck-x")


# -- the gate: nothing the daemon would misread reaches a repo ----------------------------------


def test_the_publisher_refuses_a_manifest_the_daemon_would_misread(tmp_path, monkeypatch):
    """The exact bytes that would be uploaded are checked against the daemon's own rules
    before anything leaves the machine — a prose `entry_pose` reads as standing on the
    robot, so the policy is refused at the door by `control::pose_blocks`."""
    from mjlab_microduck.publish import manifest as manifest_module
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    monkeypatch.chdir(tmp_path)

    original = manifest_module.build_manifest

    def build_with_a_prose_pose(**kwargs):
        built = original(**kwargs)
        built["entry_pose"] = "sitting, after the official alpha_sitstand policy sits the duck down"
        return built

    monkeypatch.setattr(manifest_module, "build_manifest", build_with_a_prose_pose)

    with pytest.raises(SystemExit) as exit_info:
        run(PublishConfig(
            repo="u/microduck-x",
            kind="episodic",
            from_run_dir=str(run_dir),
            dry_run=True,
        ))
    assert exit_info.value.code == 2
    assert not (tmp_path / "publish-x").exists()


def test_a_good_manifest_passes_the_gate(tmp_path, monkeypatch):
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert run(PublishConfig(
        repo="u/microduck-x",
        kind="episodic",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457142857142858,
        dry_run=True,
    )) == 0
    assert (tmp_path / "publish-x" / "manifest.json").is_file()




# -- the canonical preview: the clip the duck will actually make ----------------------------------
#
# Two clips can exist: a REPLAY (a training-time recording) and the canonical PREVIEW — the
# one at `media/preview.mp4`, the first path `robotctl policy search` looks at. The preview
# has to show the duck under the DAEMON's rules: for a phase policy, driven at the period
# the reader will be configured with and handed back at 70% of the cycle. A training-time
# replay shows something the robot will not do.


def test_the_preview_goes_to_the_media_path_and_the_video_to_the_replay_path(tmp_path, monkeypatch):
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    replay = tmp_path / "rollout.mp4"
    replay.write_bytes(b"replay")
    preview = tmp_path / "daemon_faithful.mp4"
    preview.write_bytes(b"preview")
    monkeypatch.chdir(tmp_path)
    assert run(PublishConfig(
        repo="u/microduck-cmu43-walk",
        kind="episodic",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457142857142858,
        video=str(replay),
        preview=str(preview),
        dry_run=True,
    )) == 0
    staged = tmp_path / "publish-cmu43-walk"
    assert (staged / "media" / "preview.mp4").read_bytes() == b"preview"
    assert (staged / "replay.mp4").read_bytes() == b"replay"


def test_one_clip_fills_both_homes_when_there_is_only_one(tmp_path, monkeypatch):
    """A `--video` and nothing else: the robot's search and the Hub's widget show the same
    clip, because there is only one."""
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    clip = tmp_path / "rollout.mp4"
    clip.write_bytes(b"one clip")
    monkeypatch.chdir(tmp_path)
    assert run(PublishConfig(
        repo="u/microduck-cmu43-walk",
        kind="episodic",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457142857142858,
        video=str(clip),
        dry_run=True,
    )) == 0
    staged = tmp_path / "publish-cmu43-walk"
    assert (staged / "media" / "preview.mp4").read_bytes() == b"one clip"
    assert (staged / "replay.mp4").read_bytes() == b"one clip"


def test_the_render_report_is_recorded_in_the_eval_block(tmp_path, monkeypatch):
    """The report is what our site shows beside the video: did the duck fall, did the move
    finish before the hand-back, which period was it driven at. The daemon reads none of it."""
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    report = tmp_path / "preview.json"
    report.write_text(json.dumps({"fell_over": False, "motion_completes_at_phi": 0.7}))
    monkeypatch.chdir(tmp_path)
    assert run(PublishConfig(
        repo="u/microduck-cmu43-walk",
        kind="episodic",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457142857142858,
        eval_json=str(report),
        dry_run=True,
    )) == 0
    written = json.loads((tmp_path / "publish-cmu43-walk" / "manifest.json").read_text())
    assert written["eval"]["render"]["fell_over"] is False
    assert written["eval"]["render"]["motion_completes_at_phi"] == 0.7


def test_a_render_report_that_is_not_an_object_is_refused(tmp_path, monkeypatch):
    from mjlab_microduck.publish.cli import PublishConfig, run

    run_dir = _run_dir(tmp_path)
    report = tmp_path / "preview.json"
    report.write_text("[1, 2, 3]")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        run(PublishConfig(
            repo="u/microduck-cmu43-walk",
            kind="episodic",
            from_run_dir=str(run_dir),
            encoding="phase",
            period_s=13.457142857142858,
            eval_json=str(report),
            dry_run=True,
        ))
    assert exit_info.value.code == 2


# -- the simulator that renders the preview -------------------------------------------------------


def _fake_sim(tmp_path: Path) -> Path:
    """A stand-in for the `microduck-sim` checkout."""
    sim = tmp_path / "microduck-sim"
    (sim / "scripts").mkdir(parents=True)
    (sim / "scripts" / "render_policy.py").write_text("# not the real renderer\n")
    return sim


def test_the_simulator_checkout_is_found_where_it_was_named(tmp_path, monkeypatch):
    from mjlab_microduck.publish import cli

    sim = _fake_sim(tmp_path)
    monkeypatch.setenv(cli.SIM_ENV_VAR, str(sim))
    cfg = cli.PublishConfig()
    assert cli._sim_root(cfg) == sim.resolve()
    # And it can be named outright.
    monkeypatch.delenv(cli.SIM_ENV_VAR)
    assert cli._sim_root(cli.PublishConfig(sim_repo=str(sim))) == sim.resolve()


def test_a_missing_simulator_checkout_is_refused_with_a_way_out(tmp_path, monkeypatch):
    from mjlab_microduck.publish import cli

    monkeypatch.setenv(cli.SIM_ENV_VAR, str(tmp_path / "nowhere"))
    monkeypatch.setattr(cli, "_repo_root", lambda: tmp_path / "elsewhere")
    with pytest.raises(SystemExit) as exit_info:
        cli._sim_root(cli.PublishConfig())
    assert exit_info.value.code == 2


def test_the_console_script_is_preferred_over_the_script_path(tmp_path):
    from mjlab_microduck.publish import cli

    sim = _fake_sim(tmp_path)
    command = cli._render_command(sim)
    assert command[0].endswith("python") or command[0] == "uv"
    # With an environment, the console script it installs is the way in.
    (sim / ".venv" / "bin").mkdir(parents=True)
    (sim / ".venv" / "bin" / "render-policy").write_text("#!/bin/sh\n")
    command = cli._render_command(sim)
    assert command == [str(sim / ".venv" / "bin" / "render-policy")]


class _FakeRender:
    """Stands in for the renderer subprocess.

    Only the render is faked: the publisher also shells out to git for the provenance, and
    that must keep working.
    """

    def __init__(self, report: dict, fail: bool = False):
        self.report = report
        self.fail = fail
        self.cmd: list[str] = []
        self.env: dict = {}
        self.folder: dict[str, bytes] = {}

    def __call__(self, cmd, env=None, cwd=None, **kwargs):
        cmd = list(cmd)
        if "--out" not in cmd:
            return _REAL_RUN(cmd, env=env, cwd=cwd, **kwargs)
        self.cmd = cmd
        self.env = dict(env or {})
        # The render folder is a temporary directory the publisher cleans up afterwards, so
        # what it held is remembered here rather than read back later.
        render_dir = Path(cmd[cmd.index("--onnx") + 1]).parent
        self.folder = {
            path.relative_to(render_dir).as_posix(): path.read_bytes()
            for path in sorted(render_dir.rglob("*"))
            if path.is_file()
        }
        if self.fail:
            return type("R", (), {"returncode": 3})()
        out = Path(cmd[cmd.index("--out") + 1])
        out.write_bytes(b"rendered clip")
        out.with_suffix(".json").write_text(json.dumps(self.report))
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()


def test_the_preview_is_rendered_from_the_manifest_and_the_trained_period(tmp_path, monkeypatch):
    """The renderer reads a folder: the manifest for the class and the period the robot will
    be configured with, and the training config for the period the policy was TRAINED at.
    The two are the whole point — a policy trained at the wrong one is cut off at 70%."""
    from mjlab_microduck.publish import cli

    run_dir = _run_dir(tmp_path)
    env_yaml = run_dir / "params" / "env.yaml"
    env_yaml.parent.mkdir(parents=True)
    env_yaml.write_text("commands:\n  twist:\n    period: 9.42\n")

    sim = _fake_sim(tmp_path)
    monkeypatch.setenv(cli.SIM_ENV_VAR, str(sim))
    fake = _FakeRender({"fell_over": False, "motion_completes_at_phi": 1.0})
    monkeypatch.setattr(cli.subprocess, "run", fake)
    monkeypatch.chdir(tmp_path)

    assert cli.run(cli.PublishConfig(
        repo="u/microduck-cmu43-walk",
        kind="episodic",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457143,
        render_preview=True,
        dry_run=True,
    )) == 0

    # The renderer was pointed at a folder holding the manifest, the weights and the
    # training config — not at the run directory.
    assert set(fake.folder) == {"policy.onnx", "manifest.json", "params/env.yaml"}
    # The folder is named after the policy, because the renderer names a policy after the
    # folder it was given, and that name goes into the report the site shows.
    assert Path(fake.cmd[fake.cmd.index("--onnx") + 1]).parent.name == "cmu43-walk"
    rendered_manifest = json.loads(fake.folder["manifest.json"])
    # The manifest the renderer saw is the one that gets published.
    published = json.loads((tmp_path / "publish-cmu43-walk" / "manifest.json").read_text())
    assert rendered_manifest["command"]["period_s"] == published["command"]["period_s"]
    assert rendered_manifest["eval"]["install_class"] == "c"
    # The renderer is told where the training checkout is, for the scene and the phase rules.
    assert fake.env["MICRODUCK_RL"].endswith("microduck_rl")

    staged = tmp_path / "publish-cmu43-walk"
    assert (staged / "media" / "preview.mp4").read_bytes() == b"rendered clip"
    assert (staged / "replay.mp4").read_bytes() == b"rendered clip"
    assert published["eval"]["render"]["motion_completes_at_phi"] == 1.0


def test_a_given_video_keeps_the_replay_and_the_render_keeps_the_preview(tmp_path, monkeypatch):
    from mjlab_microduck.publish import cli

    run_dir = _run_dir(tmp_path)
    replay = tmp_path / "rollout.mp4"
    replay.write_bytes(b"training replay")
    sim = _fake_sim(tmp_path)
    monkeypatch.setenv(cli.SIM_ENV_VAR, str(sim))
    monkeypatch.setattr(cli.subprocess, "run", _FakeRender({"fell_over": False}))
    monkeypatch.chdir(tmp_path)

    assert cli.run(cli.PublishConfig(
        repo="u/microduck-cmu43-walk",
        kind="episodic",
        from_run_dir=str(run_dir),
        encoding="phase",
        period_s=13.457143,
        video=str(replay),
        render_preview=True,
        dry_run=True,
    )) == 0
    staged = tmp_path / "publish-cmu43-walk"
    assert (staged / "media" / "preview.mp4").read_bytes() == b"rendered clip"
    assert (staged / "replay.mp4").read_bytes() == b"training replay"


def test_two_canonical_previews_are_refused(tmp_path, monkeypatch):
    from mjlab_microduck.publish import cli

    run_dir = _run_dir(tmp_path)
    preview = tmp_path / "daemon_faithful.mp4"
    preview.write_bytes(b"preview")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        cli.run(cli.PublishConfig(
            repo="u/microduck-cmu43-walk",
            kind="episodic",
            from_run_dir=str(run_dir),
            encoding="phase",
            period_s=13.457143,
            preview=str(preview),
            render_preview=True,
            dry_run=True,
        ))
    assert exit_info.value.code == 2


def test_a_renderer_that_fails_stops_the_publish(tmp_path, monkeypatch):
    from mjlab_microduck.publish import cli

    run_dir = _run_dir(tmp_path)
    sim = _fake_sim(tmp_path)
    monkeypatch.setenv(cli.SIM_ENV_VAR, str(sim))

    def _fail(cmd, env=None, cwd=None, **kwargs):
        if "--out" not in list(cmd):
            return _REAL_RUN(cmd, env=env, cwd=cwd, **kwargs)
        return type("R", (), {"returncode": 3})()
    monkeypatch.setattr(cli.subprocess, "run", _fail)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        cli.run(cli.PublishConfig(
            repo="u/microduck-cmu43-walk",
            kind="episodic",
            from_run_dir=str(run_dir),
            encoding="phase",
            period_s=13.457143,
            render_preview=True,
            dry_run=True,
        ))
    assert exit_info.value.code == 2
    assert not (tmp_path / "publish-cmu43-walk").exists()
