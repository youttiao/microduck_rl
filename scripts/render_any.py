#!/usr/bin/env python3
"""Render any exported MicroDuck ONNX policy to MP4, headless, on this machine.

`scripts/render_policy.py` (from origin/develop) only covers velstand / sitstand / kick and needs
`kick_bench.py` / `sitstand_bench.py`, which this branch does not carry. This script goes through the
task registry instead, so it works for every one of the 38 queued families:

    python render_any.py <task_id> <policy.onnx> <out.mp4> [--seconds S] [--device cpu]

The policy runs in the task's own training env, so what the video shows is what the ONNX does.
Defaults to CPU: the night queue owns the GPU, and a 1-env rollout does not need it.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import torch

import mjlab.tasks  # noqa: F401  (populates the registry)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

# Camera: follows the trunk (ViewerConfig.origin_type=ASSET_BODY, body_name='trunk_base').
VIEW = dict(height=480, width=640, distance=1.6, elevation=-12.0)
FRONT_QUARTER = 135.0  # deg from behind: front-left three-quarter view


def aim(env, offset_deg: float = FRONT_QUARTER) -> None:
    """Point the camera relative to the robot's heading: resets randomise the yaw, so a fixed world
    azimuth would show a different side every episode."""
    w, x, y, z = env.scene["robot"].data.root_link_quat_w[0].tolist()
    yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    env._offline_renderer._cfg.azimuth = yaw + offset_deg


def build_env(task: str, device: str, seed: int = 0, view: dict | None = None):
    cfg = load_env_cfg(task, play=False)
    cfg.scene.num_envs = 1
    cfg.seed = seed
    episode_s = float(cfg.episode_length_s)  # read before the override below
    cfg.episode_length_s = 1e5
    for k in ("time_out", "fallen_too_long", "fell_over", "out_of_terrain_bounds"):
        cfg.terminations.pop(k, None)
    for k in ("push_robot", "topple_push"):
        cfg.events.pop(k, None)
    # A curriculum that drives a removed event (e.g. Flamingo's `push_magnitude` drives
    # `push_robot`) would fail at reset with "Event term ... not found in active terms".
    for k in list(cfg.curriculum):
        target = (cfg.curriculum[k].params or {}).get("event_name")
        if target is not None and target not in cfg.events:
            cfg.curriculum.pop(k)
    for k, v in {**VIEW, **(view or {})}.items():
        setattr(cfg.viewer, k, v)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode="rgb_array")
    # Every remaining DR curriculum at its final stage: this is the policy as it would ship.
    env.common_step_counter = 10**9
    return env, episode_s


def load_policy(onnx: str, device: str):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    providers = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx, so, providers=providers)
    name = sess.get_inputs()[0].name
    want = sess.get_inputs()[0].shape
    return lambda obs: sess.run(None, {name: obs})[0], want


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("onnx")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = one episode of the task's motion")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--render-every", type=int, default=1)
    ap.add_argument("--azimuth", type=float, default=FRONT_QUARTER)
    # Camera overrides: the duck is 14 cm tall, so the default 1.6 m distance
    # leaves it a speck in the frame — for the moonwalk (all the action is in
    # the feet) you want to be close and low.
    ap.add_argument("--distance", type=float, default=VIEW["distance"])
    ap.add_argument("--elevation", type=float, default=VIEW["elevation"])
    ap.add_argument("--width", type=int, default=VIEW["width"])
    ap.add_argument("--height", type=int, default=VIEW["height"])
    args = ap.parse_args()

    torch.manual_seed(0)
    env, episode_s = build_env(
        args.task,
        args.device,
        view={
            "distance": args.distance,
            "elevation": args.elevation,
            "width": args.width,
            "height": args.height,
        },
    )
    policy, want = load_policy(args.onnx, args.device)

    env.reset()
    aim(env, args.azimuth)
    obs = env.observation_manager.compute(update_history=True)

    actor = obs["actor"]
    print(f"[render_any] obs['actor'] {tuple(actor.shape)} · onnx wants {want}", flush=True)
    if want and isinstance(want[-1], int) and want[-1] != actor.shape[-1]:
        print(f"[render_any] OBS MISMATCH: env gives {actor.shape[-1]}, onnx wants {want[-1]}",
              file=sys.stderr)
        env.close()
        return 2

    seconds = args.seconds or episode_s
    steps = int(seconds / env.step_dt)
    fps = 1.0 / env.step_dt / args.render_every
    print(f"[render_any] {args.task}: {steps} steps ({seconds:.2f}s) at {fps:.1f} fps", flush=True)

    frames: list[np.ndarray] = []
    t0 = time.time()
    for i in range(steps):
        act = policy(actor.detach().cpu().numpy().astype(np.float32))
        act = torch.as_tensor(np.asarray(act), dtype=torch.float32, device=args.device)
        if act.ndim == 1:
            act = act.unsqueeze(0)
        obs, *_ = env.step(act)
        actor = obs["actor"]
        if i % args.render_every == 0:
            aim(env, args.azimuth)
            frames.append(env.render())
        if i % 100 == 0:
            print(f"[render_any]   step {i}/{steps} · {len(frames)} frames · "
                  f"{time.time() - t0:.0f}s", flush=True)

    import mediapy

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    mediapy.write_video(args.out, frames, fps=fps)
    env.close()
    size = os.path.getsize(args.out)
    print(f"[render_any] {len(frames)} frames at {fps:.1f} fps -> {args.out} ({size} bytes)",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
