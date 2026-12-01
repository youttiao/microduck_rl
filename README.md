# Microduck RL

> ### 🌐 这是 [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) 的 fork
>
> 在上游基础上加了两块东西，**上游的原始代码一行没改**：
>
> | 分支 | 内容 |
> |---|---|
> | `develop`（默认分支） | **Windows 移植 + 表达性/踏步环境**，克隆下来就能用 |
> | `upstream-develop` | 上游 2026-11-10 的原样，可直接 diff |
> | `windows-expressive` | 同 `develop`，换个名字 |
>
> **① Windows 上装得起来、跑得动**
>
> 上游在 Windows 上是**坏的**：`uv sync` 会装到 **CPU 版 torch**（`2.9.1+cpu`，`torch.version.cuda is None`），
> 于是 `torch.cuda.device_count() == 0`，mjlab 的 `select_gpus()`（`mjlab/utils/gpu.py:70`）直接
> `IndexError`，训练第一步都进不去。
>
> 原因：上游注释说"x86_64 留在 PyPI 就行，因为 wheel 自带 `nvidia-*-cu12` 依赖"—— 这在 Linux 上对，
> **Windows 上不对**：Linux 的 CUDA 是靠那些依赖包带进来的，Windows 的 torch wheel 是自包含的，
> 而 PyPI 发的 Windows 版恰好是 CPU 那一个。
>
> 修法：给 win32 加一条 CUDA 索引路由（`pytorch-cu128`）：
>
> ```toml
> [tool.uv.sources]
> torch       = [{ index = "pytorch-cu128", marker = "sys_platform == 'win32'" }]
> torchvision = [{ index = "pytorch-cu128", marker = "sys_platform == 'win32'" }]
> ```
>
> **torchvision 也要一起路由**：它是 rsl-rl-lib 的传递依赖，而 uv 的 `[tool.uv.sources]` 只对
> **直接依赖**生效，所以得把它提上来，否则 CPU 版 torchvision 会装到 CUDA torch 旁边。
>
> 选 **cu128** 而不是 cu130：warp 1.12.0 自带 CUDA **12.9**，torch 没有 cu129 的 Windows wheel，
> 而 warp↔torch 的零拷贝互操作要求两边 CUDA 主版本一致。cu128 同时也是 Blackwell (sm_120) 的标准构建。
>
> **不需要装系统级 CUDA Toolkit** —— warp 的 Windows wheel 自带 CUDA 12.9，cu128 的 torch wheel 自带 12.8。
>
> **② 表达性动作 / 带脚步的训练环境**
>
> 上游有这两个分支，但**从没合并进 `develop`**：
>
> - `expressive-motions`（2026-10-30）—— 身体和头动、脚踩地不动
> - `dance-steps`（2026-10-30）—— 同一套环境的全身版本，带接触时间表和每只脚的目标
>
> 这里把它们合并进来了（**零冲突**，两边都是纯新增），新增 **19 个表达性/踏步任务 + 5 个 ground-grasp 任务**：
>
> ```
> Mjlab-Expressive-Sassy-MicroDuck          Mjlab-Expressive-Tremendous-MicroDuck
> Mjlab-Expressive-Proud-MicroDuck          Mjlab-Expressive-Tremendous-70-MicroDuck
> Mjlab-Expressive-Shy-MicroDuck            Mjlab-Expressive-Tremendous-V3-MicroDuck
> Mjlab-Expressive-Excited-MicroDuck        Mjlab-Expressive-Tremendous-V3-Bold-MicroDuck
> Mjlab-Expressive-Giggle-MicroDuck         Mjlab-Expressive-Tremendous-V4-MicroDuck
> Mjlab-Expressive-Hmph-MicroDuck           Mjlab-Expressive-TremendousSteps-MicroDuck
> Mjlab-Expressive-<你的动作>-MicroDuck      Mjlab-Expressive-TremendousSteps-Feet-MicroDuck
> ```
>
> 相位 φ 走指令通道 `[cos 2πφ, sin 2πφ, 0]` —— **策略不负责计时**（上游试过让策略自己数拍子，十次全挂）。
> 观测契约（61 维）不变，所以这些策略照样能和走路/站立策略热切换。
>
> 另附三个用真实重定向做出来的样例动作（`demo_sway` / `demo_walk` / `soma_walk_forward`），当回归测试用。
>
> **怎么用**
>
> ```bash
> git clone https://github.com/youttiao/microduck_rl.git
> cd microduck_rl
> uv sync
> uv run list-envs
> uv run train Mjlab-Expressive-Sassy-MicroDuck --env.scene.num-envs 4096
> ```
>
> **Windows 上再补一步**：先把 `torch` / `torchvision` 路由到 cu128 索引（就是上面那两行），
> 否则装到 CPU 版 torch。完整说明见
> **[youttiao/microduck-rl-windows](https://github.com/youttiao/microduck-rl-windows)** 的
> `docs/Windows训练环境.md`，那里有完整的坑清单、重定向工具链和社区资源调研。
>
> **测试**：`uv run --with pytest pytest tests/ -q` → **390 passed, 4 skipped, 0 failed**
>
> 版权仍是上游的 Apache-2.0；机器人的 3D 模型文件（`*.stl`）是 **CC BY-NC-SA 4.0（非商用）**。

<img width="2215" height="884" alt="image" src="https://github.com/user-attachments/assets/5db7cc83-b3ce-4f7c-83f0-0572a63baed7" />


RL training environments for [Microduck](https://github.com/pollen-robotics/microduck) —
a ~800 g, ~25 cm tall bipedal robot — built on
[mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp) with PPO.
Policies are trained here at 50 Hz, exported to ONNX, and deployed on the real
robot by the runtime in [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck).

<!-- HERO VIDEO — real robot montage: walking, standup, roulade, roller skating.
     Keep it short (~30 s) and real-robot-first: this is the "why should I care" shot. -->

https://github.com/user-attachments/assets/50c3d537-8db2-4005-9d9c-3472faeec4d0

The repo encodes the full sim2real recipe: [BAM](https://github.com/Rhoban/bam)
actuator physics, domain randomization, backlash simulation, and the
reward-design lessons that made it work
(see [AGENTS.md](AGENTS.md) for the distilled playbook).

## Quickstart

Requires a CUDA GPU (training runs through MuJoCo Warp) and [uv](https://docs.astral.sh/uv/).

> **On ARM boxes (DGX Spark / GB10, Jetson):** `uv sync` pulls ~2 GB of CUDA
> wheels on first run and uv's default 30 s HTTP timeout can abort mid-download.
> Export `UV_HTTP_TIMEOUT=600` for the first sync. 

```bash
git clone https://github.com/pollen-robotics/microduck_rl
cd microduck_rl

# train the walking policy (uses your GPU; ~1-2 h for a usable gait at 4096 envs)
uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096

# watch a trained policy in the viewer
uv run play Mjlab-Velocity-Flat-MicroDuck --wandb-run-path <entity/project/run_id>

# export to ONNX for deployment
uv run scripts/export.py Mjlab-Velocity-Flat-MicroDuck --wandb-run-path <...>
uv run publish --onnx output.onnx --repo <user>/microduck-<name> --kind episodic --duration-s 4.0   # share it (see "Publishing a policy")

# drive the exported policy in CPU MuJoCo with the keyboard
uv run scripts/infer_policy.py --walking output.onnx
```

Resume from a checkpoint:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096 \
    --agent.run-name resume --agent.load-checkpoint model_29999.pt --agent.resume True
```

No GPU? Add `--hf-jobs` to any train command to run it on Hugging Face Jobs
instead of locally (see [scripts/hf/README.md](scripts/hf/README.md)).

## Tasks

`uv run list-envs` prints the live registry. Flat/Rough variants exist where noted.

<!-- SHOWCASE GRID — one short GIF per task family (sim or real), 3 per row.
     Priority order if you only record a few: Velocity, VelStand (fall+recover),
     Roulade, SitStand, Rollers/Swizzle, BallKick. -->

| Task id | Terrain | Description |
|---|---|---|
| `Mjlab-Velocity-{Flat,Rough}-MicroDuck` | flat/rough | **The main task**: walking with velocity commands + head-pose commands |
| `Mjlab-VelStand-{Flat,Rough}-MicroDuck` | flat/rough | Walking + fall recovery in one policy |
| `Mjlab-StandUp-{Flat,Rough}-MicroDuck` | flat/rough | Stand up from face-down/face-up/sitting, then hold the stand + body-pose control |
| `Mjlab-SitStand-{Flat,Rough}-MicroDuck` | flat/rough | Commanded sit ↔ stand in one policy, gently, head commandable |
| `Mjlab-GroundPick-{Flat,Rough}-MicroDuck` | flat/rough | Crouch and touch the ground with the mouth tip, return to stand |
| `Mjlab-BallKick-Flat-MicroDuck` | flat | Kick a 70 mm / 15 g ball forward (actor is ball-blind) |
| `Mjlab-Roulade-Flat-MicroDuck` | flat | Forward roll over the head, land back on the feet |
| `Mjlab-Velocity-Flat-MicroDuck-Rollers` | flat | Roller-skate velocity tracking (passive wheels under the feet) |
| `Mjlab-Velocity-Swizzle-MicroDuck` | flat | Classic symmetric swizzle skating |
| `Mjlab-RollerCrouch-Flat-MicroDuck` | flat | Crouch while gliding on rollers |
| `Mjlab-RollerSlope-Flat-MicroDuck` | slope | Glide down slopes on rollers |
| `Mjlab-RollerStandUp-Flat-MicroDuck` | flat | Stand up from the ground onto the wheels |
| `Mjlab-Spin-Flat-MicroDuck` | flat | Fast spin in place on rollers |

At deployment the runtime hot-swaps these policies (walk / recover / trick)
behind a shared 61-dimensional observation contract, so any of them can take
over the robot at any moment. `scripts/infer_policy.py` rehearses exactly that:

```bash
uv run scripts/infer_policy.py --walking walk.onnx --standing stand.onnx \
    --sitstand sitstand.onnx --roulade roulade.onnx --new-cmd-obs
```

Keyboard-driven (velocity commands, `G` ground pick, `Y` sit/stand, `R` roulade,
`K`/`L` kicks); `--debug`, `--save-csv`, `--record` support sim2real comparisons.
The servos are simulated with the same BAM M6 XL330 model the policies are
trained against (voltage control + load-dependent friction, via
`bam.mujoco.MujocoController`); `--vin` / `--vin-drop-gain` / `--kp-fw` pin the
training DR ranges to one value, `--no-bam` falls back to the XML PD actuators.

### Backlash variants

Every main task has a **Backlash** twin that trains on a model with ±1° of gear
play (2° total) in series with each of the 14 servo joints: insert `-Backlash`
before `MicroDuck` in the task id, e.g. `Mjlab-Velocity-Flat-Backlash-MicroDuck`.

The backlash is modeled properly for sim2real: each servo gets an unactuated
`passive_<joint>_backlash` hinge, and because the real encoder sits on the
output side of the play, both the firmware PD emulation
(`BacklashEncoderBamActuator`) and the `joint_pos`/`joint_vel` observations
read *through* the backlash (`qpos[servo] + qpos[backlash]`). Observation and
action dims are unchanged, so ONNX export and the runtime need no changes.
See `src/mjlab_microduck/tasks/backlash.py`.

## Actuator model

All tasks use the [BAM](https://github.com/Rhoban/bam) M6 actuator model for
the Dynamixel XL330 (voltage control law, back-EMF, Coulomb/Stribeck/load-dependent
friction), with per-env domain randomization on battery voltage, voltage sag
under load, command delay, and friction magnitude
(`FrictionDRBamActuator` in `src/mjlab_microduck/actuator/`).

At this scale — tiny servos driving a ~800 g biped — actuator fidelity is most
of the sim2real gap, which is why the actuator is modeled down to its voltage
control law instead of an ideal PD.

## Robot models

MJCF models live in `src/mjlab_microduck/robot/microduck/` and are exported
from Onshape with [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot),
one `config_mjcf_*.json` per model:

| XML | Used by |
|---|---|
| `robot_walk.xml` | Velocity (stripped trunk/head contacts — falling is cheap) |
| `robot_groundcontact.xml` | VelStand, StandUp, SitStand, GroundPick, BallKick, Roulade (curated collision set for the parts that touch the floor — body can physically lie on the ground; formerly `robot_allcollisions.xml`) |
| `robot_groundcontact_rollers.xml` | Roller tasks (passive wheels) |
| `robot_allcollisions.xml` | True full-collision model — every part has a collision geom. No task uses it yet |
| `robot_*_backlash.xml` | Backlash task variants (generated by `add_backlash.py`) |

`scene*.xml` files wrap the robots with a floor + keyframes (STAND/SIT/FOLD)
for quick viewing and for `infer_policy.py`.

<!-- IMAGE — side-by-side render: walk model vs rollers model (or a collision-geom
     visualization). One image here makes the model-variant story instant. -->

## Project structure

```
src/mjlab_microduck/
├── robot/
│   ├── microduck/                    # MJCF exports, export configs, scenes, add_backlash.py
│   └── microduck_constants.py        # robot cfgs, HOME frame, BAM actuator cfg
├── actuator/friction_dr_bam.py       # BAM + friction DR + backlash encoder feedback
├── tasks/
│   ├── __init__.py                   # task registration (base + backlash variants)
│   ├── mdp.py                        # rewards, events, observations, custom classes
│   ├── backlash.py                   # make_backlash_variant() env-cfg wrapper
│   └── microduck_*_env_cfg.py        # one cfg module per task family
├── train_cli.py                      # `train` script (identical to mjlab's)
├── train_hook.py                     # intercepts `train ... --hf-jobs`
└── hf_jobs.py                        # Hugging Face Jobs submission

scripts/retarget/                     # human motion -> the "Tremendous" reference
                                      # channels the expressive/stepping envs track
                                      # (see scripts/retarget/README.md)
```

Conventions worth knowing:

- The observation layout is shared across every policy (61-dim actor obs:
  48 proprioception + commands `[twist(3), head_pose(4), body_pose(6)]`), which
  is what makes runtime policy hot-swapping possible. Envs that don't use a
  command slot zero-pad it rather than dropping it.
- Unactuated joints are all named `passive_*` (roller wheels, backlash
  hinges); actuators, joint observations and pose rewards select servo joints
  with `^(?!passive_).*`.
- Domain-randomization toggles are `ENABLE_*` booleans at the top of each
  env cfg file.
- Joint layout (14 servos): 0–4 left leg (hip_yaw, hip_roll, hip_pitch, knee,
  ankle), 5–8 neck/head (neck_pitch, head_pitch, head_yaw, head_roll),
  9–13 right leg.
- The exporter bakes the observation normalizer into the ONNX graph — always
  deploy ONNX produced by `scripts/export.py`, never a hand-converted
  checkpoint, or the policy sees unnormalized observations at runtime.

[AGENTS.md](AGENTS.md) documents the env-building workflow and the reward-design
rules learned across the project (also aimed at AI coding agents working in
this repo).

## Publishing a policy

`uv run publish` puts a policy on the Hugging Face Hub in the shape the robot's
daemon loads: one `policy.onnx` with the observation normalizer baked in, a
`manifest.json` following schema 2 of the
[microduck policy manifest](https://github.com/pollen-robotics/microduck/blob/main/docs/policy-manifest.md),
and a README saying how to run it. Anyone with a microduck can then install it
with one command, no daemon release needed.

```bash
# From a wandb run — exports through the one safe path, then uploads
uv run publish --task Mjlab-PoliteBow-Flat-MicroDuck \
    --wandb-run-path <entity/project/run_id> --checkpoint 3000 \
    --repo <user>/microduck-polite-bow --kind episodic --duration-s 4.0 \
    --description "Bows from a two-foot stand and comes back up."

# From an ONNX you already exported (validated, not re-exported)
uv run publish --onnx output.onnx --repo <user>/microduck-flamingo \
    --kind perpetual --unwind-s 1.5 --twist-help "[flag, side, 0]"

# A new gait for a slot
uv run publish --onnx output.onnx --repo <user>/microduck-my-walk --kind perpetual --slot walk

# Ship a rollout video too. The canonical preview — media/preview.mp4, the path
# `robotctl policy search` looks for first — is rendered by the simulator in the microduck-sim
# repo, next door: the duck under the daemon's own rules. A training-time replay goes to
# replay.mp4 (the Hub's replay widget) instead.
uv run publish --onnx output.onnx --repo <user>/microduck-bow --kind episodic --duration-s 4.0 \
    --render-preview
# or, if you rendered it yourself:
uv run --project ../microduck-sim render-policy --onnx output.onnx --out media/bow.mp4
uv run publish --onnx output.onnx --repo <user>/microduck-bow --kind episodic --duration-s 4.0 \
    --video media/bow.mp4

# A remix (warm-started / fine-tuned from someone's published policy): name the parent so the
# model card sets `base_model` and the Hub links the two
uv run publish --onnx output.onnx --repo <user>/microduck-deep-bow --kind episodic --duration-s 5.0 \
    --base-model <owner>/microduck-polite-bow

# See what would be uploaded without touching the Hub
uv run publish --onnx output.onnx --repo <user>/microduck-bow --kind episodic --duration-s 4.0 --dry-run
```

Then on a robot:

```bash
sudo robotctl policy add polite-bow <user>/microduck-polite-bow   # episodic: length comes from the manifest
sudo robotctl policy add flamingo <user>/microduck-flamingo --hold 5   # held pose: you pick how long
sudo robotctl policy load walk <user>/microduck-my-walk                # gait: into the walk slot
robotctl robot do polite-bow
```

What `--kind` means, and what each needs:

- **episodic** — runs for `--duration-s` and returns itself to a standing pose
  (kicks, roulade, a bow). Add `--chain` if holding the button should repeat it.
- **perpetual** — runs until told otherwise. Two shapes:
  - a **gait** (a new walk or stand): add `--slot walk` (or `stand`) and
    nothing else; the owner installs it with `robotctl policy load walk <repo>`.
  - a **held pose** (the flamingo): give `--unwind-s`, how long the daemon
    drives the idle twist (`--idle`, zeros by default) before handing back to
    the gait, so the robot is not let go of on one foot. The owner runs it as a
    one-shot with `policy add ... --hold <seconds>`.

Before anything is uploaded, `publish` checks the graph is `[1,61] -> [1,14]`
(a 51-D legacy policy is refused with a message), runs it on plausible inputs
and refuses NaNs or a constant output, fills the `training` block from git and
wandb (task, commit, branch, dirty flag, run, checkpoint), and refuses to
overwrite an existing `.onnx` in the repo without `--force`. Repos are created
private; `--no-private` for public, `--tag v1` to tag the revision.

All three command families can be published from here. A **constant-command**
policy (`--encoding constant`, the default) becomes a one-shot skill the owner
triggers. A **phase-driven** one (`--encoding phase --period-s <s>`) is what the
daemon drives itself, so it goes into the `ground_pick` slot and the robot's
own `[policy] ground_pick_period` has to match — the period in the manifest is
read by nobody, and the model card says so. A **posture-flag** one
(`--encoding posture_flag`) is the sit↔stand family and goes into the
`sitstand` slot. `uv run publish` runs the daemon's own decoding rules over the
manifest it is about to upload and refuses to publish one the daemon would
reject or read differently; `scripts/daemon_decode_sim.py` runs the same check
on any manifest on its own. See `docs/community_publishing.md`.

## Tests

```bash
uv run --with pytest pytest tests/
```

CPU-only config-invariant and reward-function regression tests — they lock in
joint-index mappings, reward sign conventions, and NaN guards.

## Related projects

- [microduck](https://github.com/pollen-robotics/microduck) — the Microduck project home, including the onboard runtime that runs the exported policies
- [mjlab](https://github.com/mujocolab/mjlab) — the training framework (MuJoCo Warp + rsl_rl)
- [BAM](https://github.com/Rhoban/bam) — better actuator models, by Rhoban

## License

The code in this repository is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.

The 3D model files (the `.stl` meshes in `src/mjlab_microduck/robot/microduck/assets/`
and `src/mjlab_microduck/robot/xl330_test_bench/assets/`) are licensed under
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/).
See [LICENSE-MODELS.md](LICENSE-MODELS.md) for the exact scope and attribution.
