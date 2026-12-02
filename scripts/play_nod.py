"""Make a trained HD1910 policy NOD (rock its head fore/aft) while standing.

Key idea — NO retraining needed
-------------------------------
`head_pose` is a 4-D COMMAND the walking policy was ALREADY trained to follow
(order: neck_pitch, head_pitch, head_yaw, head_roll; values are deltas from the
HOME pose). The head_pose_range curriculum widened these during training, so the
policy faithfully tracks whatever head command it is given. "Nodding" is just
feeding a fore/aft sinusoid into neck_pitch + head_pitch while standing still
(twist = 0). This runs on the EXISTING walking checkpoint — no new training.

What this script does each step:
  - twist      -> [0, 0, 0]              (stand in place)
  - head_pose  -> [A·sin, A·sin, 0, 0]   (neck_pitch & head_pitch nod together)
  - body_pose  -> 0

Usage
-----
    uv run python scripts/play_nod.py \
        --checkpoint logs/rsl_rl/velocity/<run>/model_8998.pt \
        [--amp 0.5] [--period 2.0] [--viewer native|viser]

--amp is the nod amplitude in radians (0.5 ≈ 29°). --period is seconds per full
up-down-up cycle.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab_microduck.tasks  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.viewer.native.viewer import NativeMujocoViewer
from mjlab.viewer.viser.viewer import ViserPlayViewer


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, help="Path to a trained model_*.pt")
    p.add_argument("--task", default="Mjlab-Velocity-Flat-MicroDuck-HD1910")
    p.add_argument("--amp", type=float, default=0.5, help="nod amplitude (rad); 0.5≈29°")
    p.add_argument("--period", type=float, default=2.0, help="seconds per nod cycle")
    p.add_argument("--viewer", choices=("native", "viser"), default="native")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def _install_nod(env: ManagerBasedRlEnv, amp: float, period: float) -> None:
    """Drive twist=0 (stand) and a fore/aft head-pitch sinusoid, every step."""
    cm = env.command_manager
    zero3 = torch.zeros(3, device=env.device)

    for name in ("twist", "head_pose", "body_pose"):
        if name not in cm.active_terms:
            continue
        term = cm.get_term(name)
        original = term.compute

        def make_hook(_term, _original, _name):
            def hook(dt):
                _original(dt)  # keep internal state consistent
                if _name == "twist":
                    _term.command[:] = zero3
                elif _name == "head_pose":
                    # Time from the sim clock → smooth continuous sinusoid.
                    t = (env.episode_length_buf.float() * env.step_dt)
                    s = amp * torch.sin(2 * math.pi * t / period)  # (num_envs,)
                    _term.command.zero_()
                    _term.command[:, 0] = s  # neck_pitch delta
                    _term.command[:, 1] = s  # head_pitch delta (nod together)
                else:  # body_pose
                    _term.command.zero_()
            return hook

        term.compute = make_hook(term, original, name)
        print(f"[nod] command '{name}' hooked")


def main() -> None:
    args = _parse_args()
    device = args.device

    env_cfg = load_env_cfg(args.task, play=True)
    agent_cfg = load_rl_cfg(args.task)
    env_cfg.scene.num_envs = 1

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
    _install_nod(env, args.amp, args.period)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(str(Path(args.checkpoint)), load_cfg={"actor": True},
                strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

    if args.viewer == "native":
        NativeMujocoViewer(env, policy).run()
    else:
        ViserPlayViewer(env, policy).run()

    env.close()


if __name__ == "__main__":
    main()
