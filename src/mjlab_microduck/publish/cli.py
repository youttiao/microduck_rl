"""`uv run publish` — put a policy on the Hub in the shape the microduck daemon loads.

    # From a wandb run (exports with the normalizer baked in — the only safe path from a checkpoint)
    uv run publish --task Mjlab-PoliteBow-Flat-MicroDuck --wandb-run-path ent/proj/run --checkpoint 3000 \\
        --repo <user>/microduck-polite-bow --kind episodic --duration-s 4.0

    # From a training run directory — no wandb, no network, what an offline training box produces
    uv run publish --from-run-dir logs/rsl_rl/<exp>/<run> --task Mjlab-Expressive-Cmu43T01Walk-MicroDuck \\
        --repo <user>/microduck-cmu43-walk --encoding phase --period-s 13.46

    # From an ONNX file you already exported
    uv run publish --onnx out.onnx --repo <user>/microduck-flamingo --kind perpetual --unwind-s 1.5

    # A gait for a slot (no hold, no unwind: it runs until told otherwise)
    uv run publish --onnx walk.onnx --repo <user>/microduck-my-walk --kind perpetual --slot walk

Either way the repo gets `policy.onnx`, a schema-2 `manifest.json` and a README (plus `replay.mp4`
and `media/preview.mp4` when there is a clip to put there), the file is
checked for the 61 -> 14 shape and smoke-run before anything is uploaded, and an existing
`policy.onnx` is not overwritten without `--force`. `--dry-run` writes the repo contents to a
local directory and stops.

The canonical preview — the clip at `media/preview.mp4`, the first path `robotctl policy search`
looks at — is the one the SIMULATOR renders (`--render-preview`, the `microduck-sim` repo): the
duck under the daemon's own rules, driven at the period the reader will be configured with and
handed back at 70% of the cycle. A training-time replay shows something the robot will not do.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, NoReturn

import tyro

from mjlab_microduck.publish import manifest as m


@dataclass(frozen=True)
class PublishConfig:
    # -- where it goes
    repo: str | None = None
    """Hub repo id. `<owner>/<name>`, or a bare `<name>` to publish under the account you are
    logged in as. Leave it out and it becomes `<owner>/microduck-<name>` for that account,
    with the name from `--name`. Created (private) if it does not exist."""
    kind: Literal["episodic", "perpetual", "scripted"] = "episodic"
    """episodic: runs `duration_s` and comes back on its own. perpetual: holds until told.
    scripted: the daemon interrupts it (the posture-flag family)."""

    # -- where the weights come from: exactly one of (--task + checkpoint), --onnx, --from-run-dir
    task: str | None = None
    """Task id to export from, e.g. Mjlab-PoliteBow-Flat-MicroDuck. Needs a checkpoint."""
    wandb_run_path: str | None = None
    """`entity/project/run_id`. With --task, the checkpoint source."""
    checkpoint: int | None = None
    """Checkpoint iteration (model_<N>.pt). Default: the run's latest."""
    checkpoint_file: str | None = None
    """A local model_<N>.pt instead of wandb."""
    onnx: str | None = None
    """An already-exported ONNX. Validated, not re-exported."""
    from_run_dir: str | None = None
    """A training run directory (`logs/rsl_rl/<exp>/<run>`). Uses the ONNX the run already
    exported, or re-exports the newest `model_<N>.pt` in it. No wandb, no network."""
    video: str | None = None
    """An MP4 of the policy running. Produced by the renderer in the `microduck-sim` repo:
    `uv run --project ../microduck-sim render-policy --onnx policy.onnx --out clip.mp4`
    (a phase policy also needs `--encoding phase --install-class c --period-s <s>` —
    the period is what the robot will play it at). Uploaded as `replay.mp4`, which the
    Hub's replay widget shows."""
    preview: str | None = None
    """The canonical preview clip, uploaded as `media/preview.mp4` — the path
    `robotctl policy search` looks for first. Give it the clip that shows the duck under the
    daemon's OWN rules: for a phase policy, driven at the period the reader will configure,
    not the one it was trained at. Falls back to `--video`."""
    eval_json: str | None = None
    """A JSON report recorded in the manifest's `eval` block — e.g. the one the renderer
    writes beside its clip (`fell_over`, `handed_back_at_phi`, `motion_completes_at_phi`,
    `period_used_s` vs `period_trained_s`). The daemon reads none of it; it is the evidence
    our site shows on the policy page."""
    render_preview: bool = False
    """Render the canonical preview with the simulator in the `microduck-sim` repo and upload
    it as `media/preview.mp4`. The clip shows the duck under the DAEMON's rules — for a
    phase policy, driven at the period the reader will configure and handed back at 70% of
    the cycle — which is not what a training-time replay shows. The render's report is
    recorded in the manifest's `eval.render`."""
    sim_repo: str | None = None
    """Where the `microduck-sim` checkout is. Default: `$MICRODUCK_SIM`, else the sibling
    directory."""

    base_model: str | None = None
    """Remix: the Hub repo of the policy this one was trained from (warm start / fine-tune).
    Declared as `base_model` in the model card so the Hub links the two."""

    # -- what the manifest says
    name: str | None = None
    """What a client asks for (`robotctl robot do <name>`). Default: the repo's stem minus `microduck-`."""
    description: str | None = None
    """One line. Default: the task id."""
    duration_s: float | None = None
    """episodic only: seconds it runs. For a phase policy it is period_s * end_phase."""
    chain: bool = False
    """episodic only: a held button chains another run (roulade does, a kick does not)."""
    unwind_s: float | None = None
    """perpetual held pose (flamingo): seconds the daemon drives `idle` before handing back. Leave unset for a gait."""
    slot: Literal["walk", "stand", "sitstand", "ground_pick", "kick_left", "kick_right", "roulade"] | None = None
    """perpetual gait: which slot it is for (walk, stand, ...). Display-only; drives the install hint."""
    idle: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """The twist that means 'stop doing the thing'. Zeros for every one-shot published so far."""
    action_scale: float | None = None
    """The policy's own output scale, if it wants one. Default: the gait's."""
    entry_pose: str = "standing"
    """The pose the policy expects to start from."""
    servos: str | None = None
    """Which servo the policy was trained against: `xl330` (the original) or
    `hd1910` (the Feetech). The same duck body carries both, and a policy
    learned on one does not transfer to the other, so the manifest has to say
    which one it is for. Left unset, it is read off the task id (a
    `-HD1910` suffix means the HD-1910); say it explicitly if the task id does
    not carry the answer."""
    twist_help: str | None = None
    """Prose for `command.twist` when the slots mean something (flamingo: '[flag, side, 0]')."""

    # -- how the robot will be driven
    encoding: Literal["constant", "phase", "posture_flag"] = "constant"
    """How the daemon feeds the twist. constant: a skill the owner triggers. phase: the daemon
    drives the phase, so it can only go into the `ground_pick` slot. posture_flag: the daemon
    flips the flag, so it can only go into the `sitstand` slot."""
    period_s: float | None = None
    """Phase encoding: seconds per cycle. The robot runs it at `ground_pick_period`, which is
    read from the robot's configuration — the daemon drops this manifest's value."""
    end_phase: float | None = None
    """Phase encoding: where in the cycle the move hands back. The robot uses 0.7 and has no
    config key for it; this is written for the reader and for `duration_s`."""
    install_class: Literal["a", "b", "c", "s"] | None = None
    """Assert which install route this policy takes (a = one-shot skill, b = gait slot,
    c = phase slot, s = posture-flag slot). The publisher computes it; this only checks that
    the manifest says what you think it says."""

    # -- for the humans and our site (the daemon reads none of this)
    license: str | None = None
    """The licence the policy's weights are under, e.g. 'CMU Graphics Lab mocap - free for all
    uses'. Written into the manifest's `eval` block, which the daemon never reads."""

    # -- training checkpoint (opt-in)
    share_training: bool = False
    """Also share the training checkpoint (+ its distillation teachers) as a bundle in a SEPARATE repo
    (`share-training`, docs/training_checkpoints.md); the manifest's `training.bundle` points to it.
    Needs a checkpoint source (--wandb-run-path or --checkpoint-file), not --onnx."""
    training_repo: str | None = None
    """Bundle repo. Default: `<owner of --repo>/microduck-training`."""
    training_public: bool = False
    """Create the bundle repo public (existing repos keep their visibility)."""

    # -- how
    private: bool = True
    """Create the repo private (--no-private for public). Existing repos keep their visibility."""
    force: bool = False
    """Overwrite an existing policy.onnx in the repo."""
    tag: str | None = None
    """Tag the resulting revision, e.g. v1."""
    smoke: bool = True
    """Run the network on plausible inputs and refuse NaNs before uploading."""
    dry_run: bool = False
    """Write policy.onnx, manifest.json and README.md to ./publish-<name>/ and stop."""
    device: str | None = None
    """Export device. Default: cuda:0 if available, else cpu."""


def _fail(msg: str) -> NoReturn:
    print(f"[publish] error: {msg}", file=sys.stderr)
    sys.exit(2)


def _training_provenance() -> dict:
    """Where the weights came from.

    The repo is the checkout's own `origin` remote, not a constant: a policy trained in a
    fork must not claim it came from upstream — provenance that names the wrong repo is
    worse than none.
    """
    return {"repo": m.remote_repo() or m.DEFAULT_REPO, **m.git_provenance()}


def _default_owner() -> str | None:
    """The account the cached Hub token belongs to — where an upload goes when no owner is
    given. `None` when there is no token, or the Hub cannot be reached."""
    try:
        from huggingface_hub import HfApi

        account = HfApi().whoami()
    except Exception:  # noqa: BLE001 - any failure here just means "no owner we can see"
        return None
    if isinstance(account, dict):
        name = account.get("name")
        if isinstance(name, str) and name:
            return name
    return None


def _resolve_repo(cfg: PublishConfig) -> tuple[str, str]:
    """(repo id, policy name).

    An explicit `<owner>/<name>` is taken as it stands. A bare name, or no repo at all,
    means the account you are logged in as — falling back to the checkout's own remote when
    the Hub cannot be reached.
    """
    if cfg.repo and "/" in cfg.repo:
        return cfg.repo, (cfg.name or _default_name(cfg.repo))

    owner = _default_owner()
    if owner is None:
        remote = m.remote_repo()
        owner = remote.split("/")[0] if remote else None
    if owner is None:
        _fail(
            "cannot work out which account to publish under: give --repo <owner>/<name>, "
            "or log in with `hf auth login`"
        )
    if cfg.repo:
        return f"{owner}/{cfg.repo}", (cfg.name or _default_name(cfg.repo))
    if not cfg.name:
        _fail("give --repo <owner>/<name>, or --name <name> (the repo id is built from it)")
    return f"{owner}/microduck-{cfg.name}", cfg.name


def _latest_checkpoint(run_dir: Path, not_after: float | None = None) -> tuple[Path, int] | None:
    """The newest `model_<N>.pt` in a run directory, and its iteration.

    `not_after` bounds the search by mtime, so the checkpoint that a given ONNX was exported
    from can be told apart from one written after it.
    """
    found: list[tuple[int, Path]] = []
    for path in run_dir.glob("model_*.pt"):
        match = re.fullmatch(r"model_(\d+)\.pt", path.name)
        if not match:
            continue
        if not_after is not None and path.stat().st_mtime > not_after + 1.0:
            continue
        found.append((int(match.group(1)), path))
    if not found:
        return None
    iteration, path = max(found, key=lambda item: item[0])
    return path, iteration


def _servos_for(explicit: str | None, task_id: str | None) -> str:
    """Which servo the manifest should say this policy is for.

    An explicit `--servos` wins. Otherwise the task id carries the answer: the
    HD-1910 twins are the tasks with a `-HD1910` suffix, and everything else is
    the XL330 the duck shipped with. A task id that says neither (a policy
    exported from an ONNX someone else trained) falls back to the default
    rather than guessing — and the publisher can still be told.
    """
    if explicit:
        return explicit
    text = (task_id or "").upper()
    if text.endswith("-HD1910") or "-HD1910" in text:
        return "hd1910"
    return m.DEFAULT_SERVOS


def _task_id_for_run_dir(run_dir: Path) -> str | None:
    """The task a run directory belongs to, read from the registry's experiment names.

    `logs/rsl_rl/<experiment_name>/<run>/` — and every task's `experiment_name` is unique, so
    the directory names the task. Used when `--task` was not given.
    """
    experiment = run_dir.parent.name
    if not experiment:
        return None
    try:
        import mjlab.tasks  # noqa: F401  (populates the registry)
        from mjlab.tasks.registry import list_tasks, load_rl_cfg
    except Exception:  # noqa: BLE001 - the registry needs the full mjlab install
        return None
    matches = []
    for task_id in list_tasks():
        try:
            cfg = load_rl_cfg(task_id)
        except Exception:  # noqa: BLE001, S112 - a task we cannot load is not a match
            continue
        if getattr(cfg, "experiment_name", None) == experiment:
            matches.append(task_id)
    if len(matches) == 1:
        return matches[0]
    return None


def _resolve_from_run_dir(cfg: PublishConfig, workdir: Path) -> tuple[Path, dict]:
    """The ONNX a training run produced, and the provenance it carries.

    A training run exports its policy next to the checkpoints, so the usual case needs no
    rebuild and no wandb: the file is already there, with the normalizer baked in. When the
    run has no ONNX, the newest checkpoint is re-exported.
    """
    run_dir = Path(cfg.from_run_dir)
    if not run_dir.is_dir():
        _fail(f"--from-run-dir {cfg.from_run_dir}: not a directory")

    task_id = cfg.task or _task_id_for_run_dir(run_dir)
    if task_id is None:
        _fail(
            f"--from-run-dir {cfg.from_run_dir}: cannot tell which task this run trained "
            "(no unique experiment_name in the registry); pass --task <id>"
        )

    training: dict = _training_provenance()
    training["task_id"] = task_id
    training["run"] = run_dir.name
    # The phase period the run was trained at. It has to match the period the robot is driven
    # at, or the policy meets a phase it has never seen — and the daemon does not validate the
    # number, so the fact belongs in the manifest where the installer can see it.
    trained_period = m.read_trained_period(run_dir)
    if trained_period is not None:
        training["trained_period_s"] = round(trained_period, 6)

    exported = sorted(run_dir.glob("*.onnx"), key=lambda p: p.stat().st_mtime)
    if exported:
        onnx_path = exported[-1]
        checkpoint = _latest_checkpoint(run_dir, not_after=onnx_path.stat().st_mtime)
        if checkpoint is not None:
            training["checkpoint"] = checkpoint[1]
        return onnx_path, training

    checkpoint = _latest_checkpoint(run_dir)
    if checkpoint is None:
        _fail(
            f"--from-run-dir {cfg.from_run_dir}: no ONNX and no model_<N>.pt in it; "
            "is this a training run directory?"
        )
    path, iteration = checkpoint
    training["checkpoint"] = iteration

    import mjlab.tasks  # noqa: F401  (populates the registry)
    from mjlab_microduck.export import ExportConfig, run_export

    out = workdir / m.POLICY_FILE
    result = run_export(
        task_id,
        ExportConfig(
            onnx_file=str(out),
            checkpoint_file=str(path),
            num_envs=1,
            device=cfg.device,
        ),
    )
    return result.onnx_path, training


def _resolve_weights(cfg: PublishConfig, workdir: Path) -> tuple[Path, dict]:
    """The ONNX to publish and the provenance it carries. Exports when given a checkpoint."""
    if cfg.from_run_dir is not None:
        # A run directory is a source on its own; `--task` may still name the task it trained.
        if cfg.onnx is not None:
            _fail("give exactly one source: --onnx <file> or --from-run-dir <dir>")
        if cfg.checkpoint_file is not None or cfg.wandb_run_path is not None:
            _fail(
                "give exactly one source: --from-run-dir <dir>, or --task <id> with "
                "--wandb-run-path/--checkpoint-file"
            )
    else:
        from_checkpoint = cfg.task is not None or cfg.checkpoint_file is not None
        if (cfg.onnx is None) == (not from_checkpoint):
            _fail(
                "give exactly one source: --onnx <file>, --from-run-dir <dir>, or --task <id> "
                "with --wandb-run-path/--checkpoint-file"
            )

    training: dict = _training_provenance()
    if cfg.onnx is not None:
        src = Path(cfg.onnx)
        training["source_file"] = src.name
        if cfg.task:
            training["task_id"] = cfg.task
        return src, training

    if cfg.from_run_dir is not None:
        return _resolve_from_run_dir(cfg, workdir)

    if cfg.task is None:
        _fail("--checkpoint-file needs --task <id> to build the env it was trained in")
    if cfg.wandb_run_path is None and cfg.checkpoint_file is None:
        _fail("--task needs --wandb-run-path (and optionally --checkpoint) or --checkpoint-file")

    # Heavy imports only on this path: the ONNX path must work without a GPU or mjlab's registry.
    import mjlab.tasks  # noqa: F401  (populates the registry)
    from mjlab_microduck.export import ExportConfig, run_export

    out = workdir / m.POLICY_FILE
    result = run_export(
        cfg.task,
        ExportConfig(
            onnx_file=str(out),
            wandb_run_path=cfg.wandb_run_path,
            checkpoint=cfg.checkpoint,
            checkpoint_file=cfg.checkpoint_file,
            num_envs=1,
            device=cfg.device,
        ),
    )
    training["task_id"] = cfg.task
    if result.wandb_run_path:
        training["run"] = result.wandb_run_path
    if result.checkpoint_iteration is not None:
        training["checkpoint"] = result.checkpoint_iteration
    return result.onnx_path, training


def _share_training(cfg: PublishConfig, onnx_path: Path, training: dict) -> str:
    """Bundle the checkpoint this ONNX came from; returns its hf:// spec for the manifest."""
    from mjlab_microduck.publish.training import DEFAULT_REPO_NAME, ShareConfig, share

    if cfg.onnx is not None:
        _fail("--share-training needs the checkpoint: publish with --task + --wandb-run-path/--checkpoint-file, not --onnx")
    if cfg.checkpoint_file is None and cfg.wandb_run_path is None:
        _fail(
            "--share-training needs --wandb-run-path or --checkpoint-file; "
            "--from-run-dir has neither (use --checkpoint-file to name the checkpoint)"
        )
    owner = cfg.repo.split("/", 1)[0]
    return share(
        ShareConfig(
            wandb_run_path=cfg.wandb_run_path if cfg.checkpoint_file is None else None,
            checkpoint=training.get("checkpoint"),
            checkpoint_file=cfg.checkpoint_file,
            task=cfg.task,
            repo=cfg.training_repo or f"{owner}/{DEFAULT_REPO_NAME}",
            public=cfg.training_public,
            dry_run=cfg.dry_run,
        ),
        onnx_files=[(onnx_path, {"repo": cfg.repo, "file": m.POLICY_FILE})],
    )


def _default_name(repo: str) -> str:
    stem = repo.rsplit("/", 1)[-1]
    return stem.removeprefix("microduck-").removeprefix("microduck_") or stem


# -- the canonical preview ----------------------------------------------------------------------


#: Where the `microduck-sim` checkout is, when it is not the sibling directory.
SIM_ENV_VAR = "MICRODUCK_SIM"


def _repo_root() -> Path:
    """This checkout's root."""
    return Path(__file__).resolve().parents[3]


def _sim_root(cfg: PublishConfig) -> Path:
    """The `microduck-sim` checkout that renders the preview."""
    candidates: list[Path] = []
    if cfg.sim_repo:
        candidates.append(Path(cfg.sim_repo).expanduser())
    env = os.environ.get(SIM_ENV_VAR)
    if env:
        candidates.append(Path(env).expanduser())
    candidates.append(_repo_root().parent / "microduck-sim")
    for candidate in candidates:
        if (candidate / "scripts" / "render_policy.py").is_file():
            return candidate.resolve()
    _fail(
        "--render-preview needs the microduck-sim checkout (the renderer). Looked in "
        + ", ".join(str(c) for c in candidates)
        + f". Set {SIM_ENV_VAR} or --sim-repo."
    )


def _render_command(sim_root: Path) -> list[str]:
    """How to run the renderer."""
    script = sim_root / "scripts" / "render_policy.py"
    # A console script, when the environment has one: it takes the arguments itself.
    for console in (
        sim_root / ".venv" / "bin" / "render-policy",
        sim_root / ".venv" / "Scripts" / "render-policy.exe",
    ):
        if console.is_file():
            return [str(console)]
    # Otherwise the environment's own python runs the script.
    for venv_python in (
        sim_root / ".venv" / "bin" / "python",
        sim_root / ".venv" / "Scripts" / "python.exe",
    ):
        if venv_python.is_file():
            return [str(venv_python), str(script)]
    # No environment yet: let uv make one, from the project's own lock.
    return ["uv", "run", "--project", str(sim_root), "python", str(script)]


def _render_preview(
    cfg: PublishConfig, workdir: Path, onnx_path: Path, manifest: dict, training: dict
) -> tuple[Path, dict]:
    """Render the canonical preview — the clip that shows what the ROBOT will do.

    The renderer reads a FOLDER: the manifest for the install class, the period the reader
    will be told to configure and the duration; the training config for the period the
    policy was TRAINED at. The two periods are the whole point — a phase policy trained at
    the wrong one is cut off at 70% of the cycle, and a preview that hid that would be
    lying. (The simulator reuses upstream's own `update_ground_pick_phase`, so the hand-back
    lands where the daemon's lands.)

    Returns the clip and the report.
    """
    sim_root = _sim_root(cfg)
    # The folder is named after the policy: the renderer names a policy after the folder it
    # was given, and that name goes into the report the site shows beside the video.
    render_dir = workdir / "render" / (cfg.name or "policy")
    (render_dir / "params").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(onnx_path, render_dir / m.POLICY_FILE)
    (render_dir / "manifest.json").write_text(m.dump_manifest(manifest), encoding="utf-8")
    if cfg.from_run_dir:
        env_yaml = Path(cfg.from_run_dir) / "params" / "env.yaml"
        if env_yaml.is_file():
            shutil.copyfile(env_yaml, render_dir / "params" / "env.yaml")

    out = render_dir / "preview.mp4"
    cmd = [
        *_render_command(sim_root),
        "--onnx",
        str(render_dir / m.POLICY_FILE),
        "--out",
        str(out),
    ]
    task_id = training.get("task_id")
    if task_id:
        cmd += ["--task-id", str(task_id)]

    print(f"[publish] rendering the preview with {sim_root}", flush=True)
    env = dict(os.environ)
    # The renderer reads the training checkout for the scene and the phase rules.
    env["MICRODUCK_RL"] = str(_repo_root())
    try:
        result = subprocess.run(cmd, env=env, cwd=str(sim_root), check=False)
    except OSError as e:
        _fail(f"--render-preview: cannot run the renderer ({e})")
    if result.returncode != 0:
        _fail(f"--render-preview: the renderer failed (exit {result.returncode})")

    report_path = out.with_suffix(".json")
    if not report_path.is_file():
        _fail(f"--render-preview: the renderer wrote no report at {report_path}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        _fail(f"--render-preview: cannot read the render report ({e})")
    if not isinstance(report, dict):
        _fail("--render-preview: the render report is not a JSON object")
    return out, report


def _check_manifest_for_the_daemon(path: Path, repo_id: str) -> None:
    """The gate: would the daemon read this manifest the way it was written?

    Strict, so a warning is a failure too — the two silent failures we know of (a prose
    `entry_pose`, a slot the daemon does not know) are exactly what a warning is. The file
    checked is the one about to be uploaded, byte for byte.
    """
    from mjlab_microduck.publish import daemon_decode as dd

    result = dd.load_and_check(path, repo_id, strict=True)
    if result.strict_ok:
        print(f"[publish] manifest gate: ok (install class {result.install_class})")
        return
    for problem in result.problems():
        print(f"[publish] manifest gate: {problem}", file=sys.stderr)
    _fail("the manifest would not survive the daemon — not publishing")


def run(cfg: PublishConfig) -> int:
    repo_id, name = _resolve_repo(cfg)
    cfg = replace(cfg, repo=repo_id, name=name)
    video = Path(cfg.video) if cfg.video is not None else None
    if video is not None and (not video.is_file() or video.suffix.lower() != ".mp4"):
        _fail(f"--video {cfg.video}: expected an existing .mp4 file")
    preview = Path(cfg.preview) if cfg.preview is not None else None
    if preview is not None and (not preview.is_file() or preview.suffix.lower() != ".mp4"):
        _fail(f"--preview {cfg.preview}: expected an existing .mp4 file")
    if preview is None:
        # One clip, two homes: the Hub's replay widget and the robot's search both get it.
        preview = video
    eval_json = Path(cfg.eval_json) if cfg.eval_json is not None else None
    if eval_json is not None and not eval_json.is_file():
        _fail(f"--eval-json {cfg.eval_json}: expected an existing file")
    if cfg.render_preview and cfg.preview is not None:
        _fail("--render-preview and --preview are two different canonical previews; give one")

    workdir = Path(tempfile.mkdtemp(prefix="microduck-publish-"))
    try:
        onnx_path, training = _resolve_weights(cfg, workdir)
        shape = m.check_onnx(onnx_path)
        print(f"[publish] {onnx_path.name}: {shape.obs_len} -> {shape.action_len}, ok")
        if cfg.smoke:
            m.smoke_run_onnx(onnx_path)
            print("[publish] smoke run: finite, non-constant output")

        if cfg.share_training:
            training["bundle"] = _share_training(cfg, onnx_path, training)

        command_help = {"twist": cfg.twist_help} if cfg.twist_help else None
        eval_block: dict = {}
        if cfg.license:
            eval_block["license"] = cfg.license
        if eval_json is not None:
            # What the render measured: did the duck fall over, did the move finish before
            # the hand-back, was the period the one it was trained at. The daemon reads none
            # of this — it is the evidence our site shows on the policy page.
            try:
                report = json.loads(eval_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                _fail(f"--eval-json {cfg.eval_json}: cannot read it ({e})")
            if not isinstance(report, dict):
                _fail(f"--eval-json {cfg.eval_json}: expected a JSON object")
            eval_block["render"] = report
        manifest = m.build_manifest(
            name=name,
            kind=cfg.kind,
            description=cfg.description or training.get("task_id") or name,
            duration_s=cfg.duration_s,
            chain=cfg.chain,
            unwind_s=cfg.unwind_s,
            idle=cfg.idle,
            action_scale=cfg.action_scale,
            entry_pose=cfg.entry_pose,
            slot=cfg.slot,
            command_help=command_help,
            training=training,
            eval=eval_block or None,
            encoding=cfg.encoding,
            period_s=cfg.period_s,
            end_phase=cfg.end_phase,
            servos=_servos_for(cfg.servos, training.get("task_id")),
        )
        m.validate_manifest(manifest)

        # The install class follows from the manifest, and our site routes on it — so it is
        # recorded here rather than re-derived by whoever reads the repo.
        install_class = m.install_class(manifest)
        if cfg.install_class is not None and cfg.install_class != install_class:
            _fail(
                f"--install-class {cfg.install_class}, but this manifest is class {install_class} "
                f"(encoding {cfg.encoding}, kind {cfg.kind})"
            )
        manifest.setdefault("eval", {})["install_class"] = install_class

        staged = workdir / "repo"
        staged.mkdir()
        shutil.copyfile(onnx_path, staged / m.POLICY_FILE)

        if cfg.render_preview:
            # The canonical preview: the duck under the daemon's own rules. It needs the
            # manifest (for the class and the period the robot will be configured with),
            # so it is rendered from a copy of it — and the report it produces goes back
            # into the manifest, as the evidence our site shows beside the video.
            clip, report = _render_preview(cfg, workdir, onnx_path, manifest, training)
            manifest.setdefault("eval", {})["render"] = report
            preview = clip
            if video is None:
                # The render is a replay too, and it is the honest one.
                video = clip

        (staged / "manifest.json").write_text(m.dump_manifest(manifest), encoding="utf-8")
        _check_manifest_for_the_daemon(staged / "manifest.json", cfg.repo)
        (staged / "README.md").write_text(
            m.render_readme(manifest, cfg.repo, cfg.base_model), encoding="utf-8")
        if video is not None:
            shutil.copyfile(video, staged / m.REPLAY_FILE)
        if preview is not None:
            # The path the robot's `policy search` looks for first.
            preview_path = staged / m.PREVIEW_FILE
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(preview, preview_path)

        if cfg.dry_run:
            dest = Path.cwd() / f"publish-{name}"
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(staged, dest)
            print(f"[publish] dry run: wrote {dest}/ ({', '.join(sorted(p.name for p in dest.iterdir()))})")
            print(f"[publish] install class: {install_class}")
            for line in m.install_commands(manifest, cfg.repo).splitlines():
                print(f"[publish] on a robot: {line}")
            return 0

        from huggingface_hub import HfApi

        api = HfApi()
        if cfg.base_model is not None and not api.repo_exists(cfg.base_model, repo_type="model"):
            _fail(f"--base-model {cfg.base_model}: no such model repo on the Hub (or no access)")
        api.create_repo(cfg.repo, repo_type="model", private=cfg.private, exist_ok=True)
        existing = set(api.list_repo_files(cfg.repo))
        onnx_files = {f for f in existing if f.endswith(".onnx")}
        if onnx_files and not cfg.force:
            _fail(
                f"{cfg.repo} already carries {sorted(onnx_files)}; --force overwrites. "
                "A repo carries exactly one .onnx, so a second name is a new repo."
            )
        stale = onnx_files - {m.POLICY_FILE}
        commit = api.upload_folder(
            repo_id=cfg.repo,
            folder_path=str(staged),
            commit_message=f"publish {name}: {cfg.kind}, {training.get('task_id', onnx_path.name)}",
            delete_patterns=sorted(stale) or None,
        )
        url = getattr(commit, "commit_url", None) or f"https://huggingface.co/{cfg.repo}"
        print(f"[publish] uploaded: {url}")
        if cfg.tag:
            api.create_tag(cfg.repo, tag=cfg.tag, tag_message=f"{name} {cfg.tag}")
            print(f"[publish] tagged {cfg.tag}")
        print(f"[publish] install class: {install_class}")
        for line in m.install_commands(manifest, cfg.repo).splitlines():
            print(f"[publish] on a robot: {line}")
        return 0
    except m.ManifestError as e:
        _fail(str(e))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    return 0


def main() -> int:
    cfg = tyro.cli(PublishConfig)
    return run(cfg)


if __name__ == "__main__":
    sys.exit(main())
