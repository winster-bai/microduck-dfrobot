"""Microduck SQUAT / BOB task — stand in place, raise & lower the trunk.

A symmetric sagittal motion: both legs flex together so the trunk bobs up and
down (a slow squat cycle) while both feet stay planted. This is much more
RL-friendly than the lateral sway:
  - symmetric → no left/right weight-shift balance crisis,
  - feet always on the ground → stable support,
  - a clear geometric target (trunk height) → "stand frozen" scores ~0.

Design (phase-driven, 61-D obs contract unchanged):
  - twist slot carries [cos(2πφ), sin(2πφ), 0] via GroundPickPhaseCommand.
  - MAIN reward `squat_height_tracking`: trunk z follows mid+half·sin(2πφ).
  - `squat_vertical_bonus`: pays trunk vertical speed in the target direction,
    so actually bobbing beats standing still (anti-"stand" basin).
  - `feet_on_ground`, `stay_in_place`, `pitch_upright`: planted, in place, no
    fore/aft topple.
  - REMOVED: walking air_time / foot_clearance / foot_swing_height /
    velocity tracking, AND `pose` — `pose` rewards legs near HOME (standing),
    which directly fights the knee/hip flexion a squat needs (same lesson as
    the sway task).

Measured HD1910 stand height (trunk z, settled from HOME): ~0.116 m. We squat
~3 cm to 0.085 m — conservative; deepen once it trains cleanly.
"""

import math
import dataclasses
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlModelCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckRlCfg,
)

# ── Task tunables ─────────────────────────────────────────────────────────────
# Period shortened 4.0 → 2.5 s and squat deepened to 0.080 m so the target
# vertical speed peaks at ~0.045 m/s (was a barely-there 0.024) — a stronger,
# easier-to-learn motion signal.
SQUAT_PERIOD = 2.5         # seconds per full down-up cycle
SQUAT_HEIGHT_HIGH = 0.116  # measured stand height (trunk z, m)
SQUAT_HEIGHT_LOW = 0.080   # squat-down height (~3.6 cm lower)
# Position std: low-weight shaping, tight so "freeze at mid" can't farm it.
SQUAT_TRACK_STD = 0.004
# Velocity std: the KEY number. Must be << the target peak speed (0.045 m/s) so
# that standing still (vz=0) scores low. At 0.008: frozen≈0.10, follow=1.0.
# (A loose std like 0.03 let a frozen robot farm 0.74 — the bug we just hit.)
SQUAT_VEL_STD = 0.008


def make_microduck_squat_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    # ── Command: cyclic phase in the twist slot ───────────────────────────────
    base_cmd = deepcopy(cfg.commands["twist"])
    base_cmd.rel_standing_envs = 0.0
    base_cmd.rel_heading_envs = 0.0
    allowed = {f.name for f in dataclasses.fields(microduck_mdp.GroundPickPhaseCommandCfg)}
    carried = {k: v for k, v in vars(base_cmd).items() if k in allowed}
    carried.update(class_type=microduck_mdp.GroundPickPhaseCommand, period=SQUAT_PERIOD)
    cfg.commands["twist"] = microduck_mdp.GroundPickPhaseCommandCfg(**carried)
    cfg.curriculum.pop("command_vel", None)

    # ── Remove walking terms + `pose` (pose fights knee/hip flexion) ──────────
    for name in ("air_time", "foot_clearance", "foot_swing_height",
                 "track_linear_velocity", "track_angular_velocity", "pose"):
        cfg.rewards.pop(name, None)

    # Keep fore/aft upright only (the squat is symmetric; roll stays controlled
    # by the standard upright, which we DON'T need to fight here — but pitch is
    # the toppling axis during a deep squat). Replace full upright with pitch-only
    # for consistency with the working stability term.
    cfg.rewards.pop("upright", None)
    cfg.rewards["pitch_upright"] = RewardTermCfg(
        func=microduck_mdp.pitch_only_upright_penalty,
        weight=1.0,
        params={"std": 0.2},
    )

    # Soften the late-curriculum action_rate so it doesn't over-damp the bob.
    # (velocity ramps it to -1.0 by iter 1500; a slow squat is fine but we keep
    # some smoothing headroom.) Done via the reward weight; the curriculum still
    # runs but we cap the term here by removing the curriculum entry.
    cfg.curriculum.pop("action_rate_weight", None)
    if "action_rate_l2" in cfg.rewards:
        cfg.rewards["action_rate_l2"].weight = -0.3

    # ── MAIN objective: track the trunk VERTICAL VELOCITY of the sinusoid ─────
    # Freezing at mid-height has vz=0 → matches the target only at turning points
    # → ~0 average reward. The ONLY way to score is to actually move up/down on
    # schedule. This replaces the position Gaussian as the primary signal (which
    # the previous run farmed by standing at mid-height: height_tracking=2.95 but
    # squat_vertical≈0, i.e. it never moved).
    cfg.rewards["squat_velocity_tracking"] = RewardTermCfg(
        func=microduck_mdp.squat_velocity_tracking,
        weight=3.0,
        params={
            "height_high": SQUAT_HEIGHT_HIGH,
            "height_low": SQUAT_HEIGHT_LOW,
            "period_s": SQUAT_PERIOD,
            "std": SQUAT_VEL_STD,
            "command_name": "twist",
        },
    )

    # Position tracking kept as LOW-weight shaping (says where in the range to
    # be), with a tight std so it can't be farmed by standing at mid-height.
    cfg.rewards["squat_height_tracking"] = RewardTermCfg(
        func=microduck_mdp.squat_height_tracking,
        weight=1.0,
        params={
            "height_high": SQUAT_HEIGHT_HIGH,
            "height_low": SQUAT_HEIGHT_LOW,
            "std": SQUAT_TRACK_STD,
            "command_name": "twist",
        },
    )

    # Feet planted.
    cfg.rewards["feet_on_ground"] = RewardTermCfg(
        func=microduck_mdp.feet_on_ground,
        weight=1.0,
        params={"sensor_name": "feet_ground_contact"},
    )

    # Stay in place (self-negating → positive weight).
    cfg.rewards["stay_in_place"] = RewardTermCfg(
        func=microduck_mdp.stay_in_place_penalty,
        weight=1.0,
        params={},
    )

    return cfg


MicroduckSquatRlCfg = deepcopy(MicroduckRlCfg)
MicroduckSquatRlCfg.experiment_name = "squat"
MicroduckSquatRlCfg.run_name = "squat"
MicroduckSquatRlCfg.max_iterations = 3000
