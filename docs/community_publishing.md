# 把训好的策略变成真机认的仓库

> `uv run publish` 上游已经能做大部分事。这一页写的是它**原来做不了的那部分**：
> 从一台离线训练的机器上，把一个 run 目录变成真机肯装的仓库 —— 包括相位类策略。

---

## 一、真机有四条解码路径，不是两条

`updater/src/policy.rs`（社区仓库）和 `robotd-params/src/lib.rs`（官方集合）是**两套解析器**，
而且社区那套**把大部分字段丢掉**。所以策略分四类，装法完全不同：

| 类 | manifest 形态 | 安装命令 | 摩擦 |
|---|---|---|---|
| **A** 一次性技巧 | `kind: episodic` + `duration_s` + `command.encoding: constant` | `sudo robotctl policy add <name> <repo>`<br>`robotctl robot do <name>` | 零 |
| **B** 步态 | `kind: perpetual` + `slot: walk\|stand`（仅显示） | `sudo robotctl policy load walk <repo>` | 零 |
| **C** 相位把戏 | `kind: episodic` + `command.encoding: phase` | `sudo robotctl configure`（设周期）<br>`sudo robotctl policy load ground_pick <repo>` | 中 |
| **S** 官方槽位 | `kind: scripted` + `command.encoding: posture_flag` | `sudo robotctl policy load sitstand <repo>` | 只能占官方槽 |

**B 类拿到的是调用方的实时 twist**（手柄/App），不是零 —— 所以"给鸭子换一副新腿"是零摩擦的。

**C 类的三条硬约束：**

1. `policy add` 明确拒收相位策略（`robotctl/src/main.rs::skill_encoding_refusal`）：
   > "{name} is driven by a phase the daemon generates, so it cannot be a one-shot skill —
   > it is a ground pick: `robotctl policy load ground_pick <source>` puts it in that slot"

2. **`ground_pick` 是唯一驱动相位的槽位**，而且 `policy load` **不检查 encoding** ——
   装错槽位，机器人会"看着对其实错"地乱动。这比拒装更糟。

3. **社区 manifest 的 `period_s` / `end_phase` 被解析后丢弃**，从不进入 robotd。真机用的是：

   ```rust
   ground_pick_period: self.ground_pick_period      // robotd.toml [policy]
       .or(pick.map(|t| t.period_s))                // 官方集合 manifest
       .unwrap_or(mode == Walk ? 4.0 : 3.0),
   ground_pick_end_phase: pick.map(|t| t.end_phase)
       .unwrap_or(DEFAULT_GROUND_PICK_END_PHASE),    // 0.7，且没有对应的 config 键
   ```

   **真机完全不管这个数对不对** —— `Params::validate` 从不检查它，TUI 的
   `Kind::OptionalFloat` 也只做一次 `input.parse::<f64>()`。零、负数、离谱的值都会被照单全收：
   - `0` → `dt / 0` → 相位在第一个 tick 就冲过交还点 → **动作根本不跑**
   - 负数 → 相位永远到不了交还点 → **ground pick 永不结束，机器人锁在够取的姿势里**，
     别的动作都叫不动
   - 远大于训练值 → 网络被喂了它没见过的相位采样 → **踉跄、或者摔**

   所以打印出来的那个数是**唯一正确的值，不要改**。

### C 类怎么把周期写进机器人（没有 CLI 的那条路）

`robotctl configure` 是**纯 TUI**，没有 TTY 直接拒绝运行
（`if !crate::monitor::stdout_is_a_terminal() { return Err("configure is interactive") }`），
没有 `--set`，也没有 `robotctl config set`。所以 C 类的安装是整套流程里最硌手的一步。

上游库里其实有**正好是安装器想要的那个 setter，而它从来没有被调用过**：

```rust
// robotd-params/src/edit.rs:833
pub fn set_key(path: key, value) -> Result<()>
```

它做的是和 TUI 编辑器**同一套校验 + 原子写**，并且会解析到用户层
（`/var/lib/robot/robotd.toml`）—— **这是唯一安全的程序化写法**。但它没有暴露在任何 CLI 上。

另一条路是 **`robot.reloadPolicies` 这个 JSON-RPC，走 `/run/robotd.sock`** —— 那就是 reload 的通道，
**不切电机电源**。

两条路的坑一样要注意：

| 文件 | 写坏了会怎样 |
|---|---|
| `/var/lib/robot/robotd.toml`（用户层） | **整层丢弃** —— 任何一个键类型错或范围越界，这层全部作废，机器人静默退回基础层，health 显示 `degraded`。未知键只是被忽略并警告（这种错是安全的） |
| `/etc/robot/robotd.toml`（基础层） | **致命** —— robotd 退出，systemd `Restart=always` 变成崩溃循环。**永远不要写这里** |

改 `[policy]` 不会掉电机 —— reload 只重读 `[policy]`，`mode` 保持运行中的值。

---

## 二、相位配方：动作要占相位的 70%

**相位窗口恒为 `[0, 0.7)`。** 三处独立印证：

- `robotd-params` 的 `DEFAULT_GROUND_PICK_END_PHASE = 0.7`
- 上游自己的彩排脚本 `scripts/infer_policy.py`：`if new_phase >= 0.7: exit`
- 官方集合：`alpha_ground_pick` 的 `period_s 4.0` × `end_phase 0.7` = `duration_s 2.8`
  —— 一个 2.8 秒的动作放在 4 秒的相位里，正好 70%

参考是按 `phi * motion.period / dt` 采样的，所以**动作 CSV 的时长 T 在相位 `T / period` 处结束**。
要让动作刚好在 daemon 交还控制权的那一刻播完：

```
period             = T / 0.7          ← 训练 env 的 `motion.period`
ground_pick_period = T / 0.7          ← 用户写进 robotd.toml 的那个
duration_s         = T                ← manifest 里写的（= 0.7 × period）
end_phase          = 0.7              ← daemon 无论如何都用这个
settle_from        ≈ 0.68             ← 腿要在 0.70 前回到 HOME，不能是 0.982
```

`scripts/phase_recipe.py` 就是这个配方：

```bash
uv run python scripts/phase_recipe.py --task Mjlab-Expressive-Cmu43T01Walk-MicroDuck
uv run python scripts/phase_recipe.py --all      # TASKS.json 里的每一个 C 类任务
```

它会打印新周期、`robotd.toml` 该加什么、manifest 字段、以及 `settle_from` 要不要往下调。

> ⚠️ **现在我们的 CMU 动作是 T 占 100% 相位**（`StepMotion("Cmu43T01Walk", 9.42, ...)`，
> CSV 实测 472 行 / 9.42 s）。**必须先把 `motion.period` 改成 `T / 0.7` 再训**，
> 否则动作会被从中间掐断。
>
> 上游自己也踩过同一个坑，`microduck_ground_pick_env_cfg.py:105` 留着一句：
> "RISE_END=0.80 > coupure φ=0.7 du script infer_policy : la remontée n'est
> complète que si le slot joue jusqu'à φ~1.0" —— 连官方 ground pick 的 rise-back 都没播完。

---

## 三、发布一个 run 目录（不需要 wandb）

离线训练的机器上，一个 run 目录长这样：

```
logs/rsl_rl/<experiment>/<timestamp>_<run>/
├── <timestamp>_<run>.onnx        ← 训练时自动导出的（归一化已经烤进去了）
├── model_N.pt
├── events.out.tfevents.*
├── params/{agent,env}.yaml       ← env.yaml 里有 commands.twist.period
└── git/microduck_rl.diff
```

一条命令：

```bash
uv run python scripts/publish_from_run.py logs/rsl_rl/<exp>/<run> \
    --repo <user>/microduck-<name> --license "CMU Graphics Lab mocap — free for all uses"
```

它会自己判断这个任务属于哪一类、算出该用哪个周期，**并且检查这个 run 是不是用错周期训的**
（run 目录的 `params/env.yaml` 记着训练时的周期）：

```
[publish-from-run] WARNING: this run was trained with a period of 9.42 s, not 13.4571 s.
The daemon will drive it at 13.4571 s and cut it at 70% of the cycle, so the move will be
truncated. Retrain the task with the motion's period set to 13.457143
(see scripts/phase_recipe.py) before publishing it.
```

或者直接用 publisher（`--from-run-dir` 是它的入口）：

```bash
uv run publish --from-run-dir logs/rsl_rl/<exp>/<run> \
    --repo <user>/microduck-cmu43-walk --encoding phase --period-s 13.457143 \
    --license "CMU Graphics Lab mocap — free for all uses" --dry-run
```

`--task` 可以一起给（用来写溯源），它不算第二个来源。

### 仓库 id 和溯源里的 owner

- **`--repo` 可以只给名字**，或者干脆只给 `--name`：owner 从**登录的账号**来
  （`hf auth login` 那个），拿不到就退回 checkout 自己的远端 owner。
  显式写 `<owner>/<name>` 原样使用，而且**不联网**。
- **`training.repo` 读的是 checkout 自己的 `origin` 远端**，不是写死的
  `pollen-robotics/microduck_rl`。**从 fork 训出来的策略不该声称来自上游** ——
  指向错仓库的溯源比没有溯源更糟。

---

## 四、上架之前先让真机"读"一遍

真机读 manifest 的方式和我们的直觉不一样，而且**有一种失败是静默的**：

```rust
let manifest: PolicyManifest = match http::get_bytes(&client, &manifest_url, None).await {
    Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_default(),
    Err(_) => PolicyManifest::default(),
};
```

**任何一处类型不对，`from_slice` 就失败，`unwrap_or_default()` 交回一个空 manifest ——
策略照跑不误，字段全丢，而且那个位置没有日志。** 最容易踩的是 `command.idle`：
类型是 `Option<[f64; 3]>`，写成两个数就会触发。

`scripts/daemon_decode_sim.py` 把真机这套逻辑搬到了本机：

```bash
uv run python scripts/daemon_decode_sim.py publish-<name>/manifest.json --repo <user>/microduck-<name>
```

它会报：

- manifest 会不会被**整份丢弃**（类型检查，照抄 serde 的规则）
- **两条按名字断言的契约**：`command.idle` 恰好三个数、和 `entry_pose` 是 daemon 认得的姿势
  —— 断言是直接读原始文件的，所以**即使 manifest 会被丢弃也照样报出来**
- 真机会不会**拒收**（就那四条：`obs_len != 61`、`action_len != 14`、
  `model_api > daemon 的`、`robot.model != "microduck"`）
- `policy add` 会不会**拒收**（encoding 非 constant）
- 这个策略落在**哪一类**，以及对应的 `robotctl` 命令
- 哪些字段真机**根本不看**（`slot` / `training` / `eval` / `media` / `command.slots` …）

输出长这样：

```
   assert command.idle is exactly three numbers: ok — [0.0, 0.0, 0.0]
   assert entry_pose is a pose the daemon knows: ok — 'standing'
```

退出码非零 = 会被拒收、会被静默弄坏、或契约断言没过。

**`--strict`** 把警告也变成失败。默认模式下，一个 daemon 肯收但会读歪的 manifest
（比如散文体的 `entry_pose`、一个它不认识的槽位）仍然退出 0 —— 因为那正是 daemon 对它的行为。
`uv run publish` 用**严格模式**检查即将上传的那份 `manifest.json`，
**所以读歪的 manifest 到不了仓库**。

---

## 五、写 manifest 时的几个静默坑

| 坑 | 后果 |
|---|---|
| `command.idle` 不是**恰好 3 个数** | **整份 manifest 静默作废**，策略照跑、字段全丢、该处无日志 |
| `entry_pose` 写了 `standing, from the seat` 这种句子 | **静默当成 standing**（只认 `standing` / `seated`，`sitting` 是别名） |
| `slot` 写了别的 | 真机不看这个字段 —— 槽位是 `policy load <slot>` 的参数 |
| `command.slots` 写了别的 | 真机不看 —— 相位**硬编码**在 twist 的第 0、1 槽 |
| `duration_s` 写成字符串 | 整份 manifest 静默作废 |
| `duration_s: null` | **没问题** —— `Option<f64>` 收 null（官方社区示例里就是这样的） |

真机会拒收的**只有那四条**硬检查。其余的都不拒 —— 所以**"没报错"不等于"装得上"**。

---

## 六、预览视频：replay 和 preview 不是一回事

真机按**路径约定**找预览视频，顺序是：

```
media/preview.mp4  →  preview.mp4  →  任何 preview* 开头的视频  →  任何视频  →  任何 gif
```

上游的 publisher 只写 `replay.mp4`（那是 Hub replay widget 的名字），会落到第 4 条规则上。
现在**两个都写**：`media/preview.mp4` 给 `robotctl policy search`，`replay.mp4` 给 Hub。

但这两个位置上的**片子应该不是同一段**：

| | 是什么 | 谁看 |
|---|---|---|
| `replay.mp4` | 训练时录的回放，或渲染出来的片段 | Hub 的 replay widget |
| `media/preview.mp4` | **真机自己的规则下**的鸭子 | `robotctl policy search` |

对 C 类来说这两者**不一样**：训练时的回放按**训练用的周期**播，而真机按
**它自己配的周期**播、相位到 0.7 就交还控制权。给用户看训练时的回放 =
给用户看一件真机永远不会做的事。所以 canonical preview 由 `microduck-sim` 渲染：

```bash
# 离线训练机上发布时顺手渲一段
uv run publish --from-run-dir logs/rsl_rl/<exp>/<run> \
    --repo <user>/microduck-<name> --encoding phase --period-s 13.457143 \
    --render-preview --dry-run

# 或者 scripts/publish_from_run.py --render-preview
```

渲染器在 `microduck-sim` 仓库里（`$MICRODUCK_SIM`，默认找同级目录；
`--sim-repo` 可以指到别处）。**训练机上也得有一份** —— 预览是在训练机上渲的，
服务器渲不动（无头软件光栅化一帧 2.7 秒，一条策略要挂 5 分钟）。

Windows 那台训练机上要做的：

```powershell
cd <父目录>                      # 和 microduck_rl 同一个父目录
git clone https://github.com/youttiao/microduck-sim.git
cd microduck-sim
uv sync                          # 装 mujoco / onnxruntime / bam
```

`microduck-sim` 钉死 `requires-python = ">=3.12,<3.13"`（bam 的要求），
uv 会自己拉一个 CPython 3.12；`uv.lock` 里 `win_amd64` 的 wheel 都钉好了，
Windows 上直接能用。渲染走 WGL（Windows 自带 GL 上下文），
**不用管 `MUJOCO_GL`** —— 那是 Linux 无头机器上的事。

`publish` 跑渲染器的方式是 `uv run --project <microduck-sim>`，
第一次会现建环境，慢一点；之后有缓存。

它读的是**一个文件夹**：

```
<folder>/policy.onnx        # 权重
<folder>/manifest.json      # 类别 + 真机要配的周期 + 时长
<folder>/params/env.yaml    # 训练时用的周期（只有从 run 目录发布时才有）
```

**两个周期是这段预览的全部意义**：manifest 里的 `period_s` 是读者要填进
`robotd.toml` 的那个数，`params/env.yaml` 里的是策略**训练**时用的数。
两者不一致 = 真机在 0.70 把动作掐断。渲染器会把这件事写进
`eval.render.notes` 和 `eval.render.motion_completes_at_phi`，**网站要把它显示在视频旁边**。

`motion_completes_at_phi` 是动作**结束**在哪个相位：**大于 0.7 = 被掐断**
（daemon 在 0.70 就把控制权拿走了，动作还没播完）；**小于等于 0.7 = 装得下**。
方向别搞反 —— 模拟器自己的判据是 `completes > 0.7` 就是掐断
（`microduck-sim/md_sim/policy.py`）。

渲染报告（`fell_over` / `handed_back_at_phi` / `period_used_s` / `period_trained_s` /
`motion_completes_at_phi` / `renderer_version` / `renderer_commit` / `truncated` / `notes`）会写进 manifest 的
`eval.render` 块 —— daemon 一个字都不读，它是给人看的证据。已经渲染过的话可以自己塞进去：

```bash
uv run publish ... --eval-json preview.json      # 报告进 eval.render
uv run publish ... --preview clip.mp4             # 指定 canonical preview
```

三点网站要知道：

- **`renderer_version`** 是"这份报告是哪一版渲染器出的"，纯版本号，在哪跑都是同一个字符串。
  报告是**快照**，渲染器修好了它不会自己刷新 —— 拿它跟 `/sim/healthz` 的版本号比：相等 =
  快照是当前渲染器出的；不等 = 旧渲染器的快照，该重渲；**没有这个键 = 未知**
  （早于这个键发布的报告），不是"新鲜"。
- **`renderer_commit`** 是具体构建的短 commit（tar 部署上是 `null`）。它只回答"这份是哪
  一份代码出的"，**永远不要拿它当版本比** —— 同一个渲染器在不同 checkout 上是不同的 commit。
- **`fell_over` 判的是躯干朝向，不是高度**。坐下的鸭子是低但笔直，不算摔；`min_up_z` 是
  躯干 up 轴的最低值（+1 是笔直，低于 0 就是翻了）。
- **`truncated: true`** 是预览被机器的时间上限截断了 —— 机器慢，不是策略的错。但这时
  `fell_over: false` 说明不了什么：鸭子可能还没走到会摔的那一步。

---

## 七、目录里放的东西

一个策略 = 一个 HF 仓库：

```
<user>/microduck-<name>/
├── policy.onnx            # 恰好一个，名字固定
├── manifest.json          # schema 2
├── media/preview.mp4      # 给真机的搜索：真机自己的规则下渲染的
├── replay.mp4             # 给 Hub 的 replay widget
└── README.md              # 自动生成，不会过期
```

manifest 里 `eval` 块记的 `license`、`install_class` 和 `render`（渲染报告）
**daemon 一个都不读** —— 它们是给人看的，
也是给我们的网站用的（省得网站再推一遍哪一类该怎么装）。
