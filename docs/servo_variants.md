# 两套舵机：XL330 与 HD-1910

> 一句话：**不是两种鸭子，是同一只鸭子的两套舵机。** 身体（几何、质量、惯量）完全一样，
> 换的是"植物"（plant）—— 电机模型、固件刚度、电压下限。所以**策略不能跨舵机通用**。

本文是这一件事的**唯一权威说明**。要找"这俩到底差在哪"，看这张表就够；
要改代码，���下"代码在哪"一节；要发策略，看"清单/站点/模拟器"一节。

---

## 1. 对照表

| 维度 | **XL330**（出厂） | **HD-1910**（国产，飞特 Feetech） |
|---|---|---|
| 厂商 / 型号 | Dynamixel XL330 | 飞特 Feetech HD-1910 M6 |
| 身体 MJCF | `robot/microduck/*.xml` | **同一份**（没有 HD-1910 专用 MJCF） |
| 质量 / 惯量 / HOME 姿态 | 实测值 | **同一份**（仍是原 sim 值，未按 HD-1910 实机校准） |
| 观测 / 动作 / 频率 | 61D obs / 14D act / 50 Hz | **同一份**（观测布局、关节顺序全同） |
| BAM 控制器 | `motor_name="xl330"`, `model="m6"`（参数在 bam 包内） | `STS3215Actuator` + `robot/hd1910/1910_m6.json` |
| 电机参数来源 | bam 自带 | **LuwuDynamics/xgoduck_rl 公开参数**（Apache-2.0，非本项目自辨识） |
| 固件刚度 `kp_fw` | **200.0** | **5.0**（上游训练用 P=5；其 Arduino 运行时是 P=6/D=20，未验证等价） |
| 电池电压 `vin_range` | (6.5, 8.2) | (7.4, 8.0) |
| 电压下限 `vin_min` | 6.0 | 7.0 |
| 负载压降增益 | (0.0, 0.2) | (0.0, 0.2)（相同） |
| 目标限速 | 无 | 有：`max_velocity=100` 的斜率限速器（`q_target_smooth`） |
| 命令延迟（仿真步） | 3–6 | 3–6（相同） |
| 视觉 mesh | `robot/microduck/assets/xl330.part` | **仍是 xl330.part**（HD-1910 任务里外壳看着也是 XL330 的，见 §5 缺口） |
| Backlash 变体 | 有（`-Backlash-`） | **没有**（普通 Feetech 执行器无法复现穿过后隙读编码器） |
| Warm-start 自 XL330 | 基线 | **不行**：`FromPick*` 类任务的孪生版改为从零训练 |

**关键推论**：`kp_fw` 差 40 倍、电压下限不同、HD-1910 还带限速器 ⇒ 这是两台不同的机器。
XL330 的权重装到 HD-1910 鸭子上（或反过来）不会"失败"，只是行为完全不同 —— 这也是
manifest 里必须写 `robot.servos` 的原因。

---

## 2. 代码在哪

### 训练侧（`microduck_rl/`）

| 文件 | 作用 |
|---|---|
| `src/mjlab_microduck/robot/microduck_constants.py` | **XL330 侧**：`_BAM_ACTUATOR_KWARGS`（`kp_fw=200`, `vin_range`, `vin_min`）+ HOME 帧 + 所有 MJCF 入口 |
| `src/mjlab_microduck/robot/hd1910/1910_m6.json` | **HD-1910 侧**：辨识/公开参数集（kt, R, 摩擦, `max_velocity`, `actuator="sts3215"`） |
| `src/mjlab_microduck/robot/hd1910/README.md` | 参数出处、许可证、与实机的差距（必读） |
| `src/mjlab_microduck/actuator/feetech_bam.py` | `FeetechBamActuator`：给 STS3215 的 `q_target_smooth` 播种（**否则首帧 AttributeError**） |
| `src/mjlab_microduck/actuator/friction_dr_bam.py` | 两者共用的 BAM + 摩擦 DR + backlash 编码器基类 |
| `src/mjlab_microduck/tasks/microduck_hd1910_env_cfg.py` | HD-1910 velocity 任务：velocity 配方 **只换执行器** |
| `src/mjlab_microduck/tasks/hd1910_twins.py` | 把注册表里每个 Microduck 任务镜像成 `-HD1910` 孪生任务 |
| `src/mjlab_microduck/tasks/__init__.py` | 任务注册（velocity 的 HD1910 在顶部；孪生任务在文件末尾注册） |
| `tests/test_hd1910_cfg.py`, `tests/test_hd1910_rollout.py` | HD-1910 约定与 rollout 回归 |

### 清单 / 站点 / 模拟器

| 文件 | 作用 |
|---|---|
| `microduck_rl/src/mjlab_microduck/publish/manifest.py` | 写 manifest 的 `robot.servos`（`xl330` / `hd1910`，非法值直接拒绝发布） |
| `microduck-platform/app/policy.py` | 站点侧的 `SERVOS` / `DEFAULT_SERVOS` / `normalise_servos` / `strip_servo_suffix` |
| `microduck-platform/app/catalog.py` / `app/main.py` | 目录页按舵机分组、列出同动作的另一套舵机版本、`?servo=xl330|hd1910` 筛选 |
| `microduck-sim/md_sim/policy.py` | 模拟器侧同一套拼写规则（与站点一致） |
| `microduck-sim/md_sim/render.py` | `SERVO_PROFILES`：渲染时选哪套 BAM 参数（kp_fw / vin / vin_min / json_path） |

**三处拼写规则必须一致**：`HD-1910` / `hd-1910` / `hd1910` 是同一个舵机；
`xl-330` / `xl_330` / `xl330` 也是。站点和模拟器不一致时，站点说 HD-1910、模拟器拒绝渲染，
读起来像"预览坏了"而不是"谁写错了拼写"。

---

## 3. 任务 ID 约定

```
Mjlab-<Family>-<Terrain>-MicroDuck            ← XL330
Mjlab-<Family>-<Terrain>-MicroDuck-HD1910     ← 飞特 HD-1910
```

当前注册表里 **79 个 `-HD1910` 任务**（`uv run list-envs | grep HD1910`），
是 XL330 任务家族的全量孪生（velocity / standup / sitstand / velstand / spin /
side-roll / roulade / flamingo-cycle / ground-grasp / ground-pick / moonwalk /
ball-kick / roller-* / expressive 全家桶 / CMU 重定向动作）。

孪生规则（`hd1910_twins.py`）：

- **只换执行器**，其它一律不动；基准任务对象永不被改（deepcopy）。
- 只镜像 `MicroDuck` 任务（mjlab 自带的 cartpole / G1 没有鸭子）。
- **跳过 `-Backlash-`** 和 `FromPick*`（前者执行器/编码器耦合没法复现，后者改成从零训练）。
- 每个孪生任务有自己的 `experiment_name`（`<slug>_hd1910`），否则夜跑的队列会拿错 checkpoint。

发布侧同一条约定：策略名后缀 `-hd1910` 表示"这条是照着 HD-1910 训的"，
`strip_servo_suffix()` 把它去掉后，两条策略就归到同一个"动作家族"下 ——
所以一条 XL330 策略可以列出它的 HD-1910 孪生版本，反之亦然。

---

## 4. 已知的坑

1. **`q_target_smooth` 必须播种。** BAM 只在 `load_log()` 里建这个字段，mjlab 不走那条路 ⇒
   `AttributeError: 'STS3215Actuator' object has no attribute 'q_target_smooth'`。
   `feetech_bam.py` 在世界重置后用当前关节位置重新播种。
2. **HD-1910 没有 backlash 变体。** 穿过后隙读编码器的是 `BacklashEncoderBamActuatorCfg`，
   没有 Feetech + backlash 的对应实现。
3. **参数不是自辨识的。** `1910_m6.json` 来自 LuwuDynamics 的公开分享；实机的逐关节零位表、
   编码器方向、运行时增益都还没按我们的 HD-1910 实机校准。
4. **manifest 不写 `servos` 会被读成 `xl330`**（鸭子出厂就是 XL330）。这在站点和模拟器里一致。
5. **名字里的 `-v2` 只有在舵机后缀也在时才是"版本"。** `expressive-tremendous-v3` 是一个独立家族，
   不是 `expressive-tremendous` 的第 3 版 —— 当成版本会把两个家族并成一个。
6. **几何没有跟着换。** HD-1910 任务用的还是 `xl330.part` 网格，碰撞几何也没按 HD-1910 实物复核。

---

## 5. 已知缺口

- **真机运行时不在本仓库。** 舵机寄存器层面的差异（XL330 的 Dynamixel 协议 vs STS3215 协议、
  位置/速度环、零位表、固件参数）在 Rust 的 `robotd` / `robotctl` 仓库里
  （`pollen-robotics/microduck`），本地工作区没有它 —— 换舵机不只是换训练任务。
- HD-1910 的实机标定（零位表、编码器方向、增益、极限）尚未做。
- HD-1910 的质量/惯量仍用原 sim 值，未按实物复核。

---

## 6. 新任务 / 新项目怎么接

| 我要做的事 | 改哪里 |
|---|---|
| 给 HD-1910 加一个新动作族 | 写 XL330 版任务 → `hd1910_twins.py` 自动镜像成 `-HD1910`（确认不在 `SKIP_SUBSTRINGS` 里） |
| 改 HD-1910 的电机/摩擦参数 | `robot/hd1910/1910_m6.json`（改之前先读那个目录的 README：参数有出处和许可证） |
| 改 HD-1910 的固件刚度/电压 | `tasks/microduck_hd1910_env_cfg.py` 里的 `FeetechBamActuatorCfg`（孪生任务从这里读，不重复写） |
| 站点/模拟器认新的舵机名 | `microduck-platform/app/policy.py` 的 `SERVOS` **和** `microduck-sim/md_sim/policy.py` 的 `SERVOS`（两处必须一起改） |
| 发布一条策略 | `publish --servos xl330|hd1910`（不给就从 task id 推断；非法值拒绝发布） |
| 训练 | XL330 用 `Mjlab-...-MicroDuck`，HD-1910 用 `Mjlab-...-MicroDuck-HD1910`；**checkpoint 不能混用** |

相关文档：`src/mjlab_microduck/robot/hd1910/README.md`（参数出处）、
`AGENTS.md` 的 "One robot, many servos" 一节（不变量）。
