"""Play a trained HD1910 walking policy with the HEAD/BODY commands locked to 0.

Why this exists
---------------
`head_pose` and `body_pose` are COMMAND inputs the policy was trained to follow.
During training they are randomly resampled (the head_pose range curriculum
widens head_yaw to ~±80 deg), so in a plain `uv run play` the head keeps
"looking around" — the policy is faithfully tracking a random head command.

The kissqy Training Studio runtime does exactly one thing to stop this: after
each official command update it forces head_pose/body_pose to zero and only
drives `twist` from the gamepad (see kissqy training/runtime_adapter.py). This
script reproduces that: it monkeypatches each command term's `compute` to run
the original update and then zero head/body, leaving twist at a fixed forward
walk. The policy and the model are unchanged — only the command inputs differ.

Usage
-----
    uv run python scripts/play_locked_head.py \
        --checkpoint logs/rsl_rl/velocity/<run>/model_8998.pt \
        [--task Mjlab-Velocity-Flat-MicroDuck-HD1910] \
        [--vx 0.2] [--vy 0.0] [--wz 0.0] \
        [--viewer native|viser]

Set --vx 0 --vy 0 --wz 0 to make it stand still with a steady head.
"""

from __future__ import annotations

import argparse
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
    p.add_argument("--vx", type=float, default=0.2, help="forward velocity command (m/s)")
    p.add_argument("--vy", type=float, default=0.0, help="lateral velocity command (m/s)")
    p.add_argument("--wz", type=float, default=0.0, help="yaw-rate command (rad/s)")
    p.add_argument("--viewer", choices=("native", "viser"), default="native")
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def _lock_commands(env: ManagerBasedRlEnv, vx: float, vy: float, wz: float) -> None:
    """Freeze head_pose/body_pose to 0 and twist to (vx, vy, wz), every step.

    Mirrors kissqy runtime_adapter: wrap each command term's `compute` so the
    original update runs first (keeps all internal state consistent) and then
    the command tensor is overwritten.
    """
    cm = env.command_manager
    twist = torch.tensor([vx, vy, wz], device=env.device)

    for name in ("twist", "head_pose", "body_pose"):
        if name not in cm.active_terms:
            continue
        term = cm.get_term(name)
        original = term.compute

        def make_hook(_term, _original, _name):
            def hook(dt):
                _original(dt)
                if _name == "twist":
                    _term.command[:] = twist
                else:
                    _term.command.zero_()
            return hook

        term.compute = make_hook(term, original, name)
        print(f"[locked-head] command '{name}' hooked "
              f"({'twist=%s' % twist.tolist() if name == 'twist' else 'zeroed'})")


def main() -> None:
    args = _parse_args()
    device = args.device

    env_cfg = load_env_cfg(args.task, play=True)
    agent_cfg = load_rl_cfg(args.task)
    env_cfg.scene.num_envs = 1

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)

    # Lock commands BEFORE wrapping / running so the hook is in place for step 0.
    _lock_commands(env, args.vx, args.vy, args.wz)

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
