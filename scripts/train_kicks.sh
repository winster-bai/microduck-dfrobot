#!/usr/bin/env bash
# Train the two BALL KICKS (right foot, then left foot) in sequence.
#
# NOTE on "left turn / right turn": these are NOT separate models. Turning is
# the WALKING (velocity) policy under a yaw command. Use your existing walk
# checkpoint and just feed a yaw command in play — no training needed:
#
#   # left turn  (walk forward + turn left):
#   uv run python scripts/play_locked_head.py \
#       --checkpoint logs/rsl_rl/velocity/<run>/model_XXXX.pt \
#       --viewer native --vx 0.2 --vy 0 --wz 0.8
#   # right turn:  same but  --wz -0.8
#
# Only the kicks are trained below. Each is an EPISODIC one-shot policy
# (stand → kick once → settle), trained with the official BallKick recipe
# (kissqy uses the same recipe; we train 15000 iters vs their 10000 because
# the kick is a dynamic one-footed move that benefits from longer training).
#
# Run from the project root:  bash scripts/train_kicks.sh
set -euo pipefail

cd "$(dirname "$0")/.."   # project root (microduck-dfrobot)

ENVS=4096
ITERS=15000
LOGGER=tensorboard        # avoids the wandb 403; metrics saved locally

KICK_TASKS=(
  "Mjlab-BallKick-Flat-MicroDuck-HD1910"       # right foot
  "Mjlab-BallKickLeft-Flat-MicroDuck-HD1910"   # left foot
)

for TASK in "${KICK_TASKS[@]}"; do
  echo ""
  echo "=================================================================="
  echo " SMOKE TEST: $TASK (64 envs, 5 iters)"
  echo "=================================================================="
  uv run train "$TASK" --env.scene.num-envs 64 --agent.max-iterations 5 --agent.logger "$LOGGER"

  echo ""
  echo "=================================================================="
  echo " FULL TRAIN: $TASK ($ENVS envs, $ITERS iters)"
  echo "=================================================================="
  uv run train "$TASK" --env.scene.num-envs "$ENVS" --agent.max-iterations "$ITERS" --agent.logger "$LOGGER"
done

echo ""
echo "All kick trainings done. Checkpoints in logs/rsl_rl/ball_kick_right/ and ball_kick_left/."
echo "View a kick (episodic, stand->kick->settle):"
echo "  uv run play Mjlab-BallKick-Flat-MicroDuck-HD1910 --checkpoint-file logs/rsl_rl/ball_kick_right/<run>/model_XXXX.pt --viewer native --num-envs 1"
