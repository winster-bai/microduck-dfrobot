"""Microduck SWAY task (v2) — stand in place, rock the trunk left/right.

Rebuilt with everything learned from the working BOW task. The v1 sway failed
because it rewarded hip_roll JOINT angles (the policy satisfied the joint target
with the trunk staying vertical — no real rock). v2 mirrors the bow recipe:

  - MAIN reward in TASK SPACE: track the trunk ROLL angle A·sin(2πφ), not a
    joint angle. The body must actually lean side to side; the policy discovers
    the hip_roll (bus 11/21) + ankle coordination itself.
  - `sway_roll_depth`: pay trunk roll VELOCITY in the target direction →
    actually rocking beats standing still (anti-"freeze", like bow_depth).
  - Remove `pose` (pins legs to HOME → fights the lean) and all walking terms.
  - `pitch_upright`: keep fore/aft upright (roll is free, pitch is not) so it
    doesn't topple forward/back while rolling.
  - `feet_on_ground` heavy (2.5), `horizontal_drift`, head trained steady,
    push_robot removed in play — all exactly as the bow task, for stability and
    a clean demo.

NOTE: side-to-side rocking shifts weight between the feet, so it is inherently
less stable than the (symmetric, sagittal) bow. The amplitude is kept MODEST
(0.20 rad ≈ 11°) to start; raise it once it trains cleanly.
"""

import dataclasses
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlModelCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    make_microduck_velocity_env_cfg,
    MicroduckRlCfg,
)

# ── Task tunables ─────────────────────────────────────────────────────────────
SWAY_PERIOD = 4.0           # seconds per full left-right-left cycle (slow = stable)
SWAY_AMPLITUDE_RAD = 0.20   # target peak trunk roll (~11°); modest to start
SWAY_TRACK_STD = 0.10       # Gaussian std on roll-tracking error (rad)


def make_microduck_sway_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    # ── Command: cyclic phase in the twist slot ───────────────────────────────
    base_cmd = deepcopy(cfg.commands["twist"])
    base_cmd.rel_standing_envs = 0.0
    base_cmd.rel_heading_envs = 0.0
    allowed = {f.name for f in dataclasses.fields(microduck_mdp.GroundPickPhaseCommandCfg)}
    carried = {k: v for k, v in vars(base_cmd).items() if k in allowed}
    carried.update(class_type=microduck_mdp.GroundPickPhaseCommand, period=SWAY_PERIOD)
    cfg.commands["twist"] = microduck_mdp.GroundPickPhaseCommandCfg(**carried)
    cfg.curriculum.pop("command_vel", None)

    # ── Remove walking terms + `pose` (pose pins legs to HOME, fights the lean) ─
    for name in ("air_time", "foot_clearance", "foot_swing_height",
                 "track_linear_velocity", "track_angular_velocity", "pose"):
        cfg.rewards.pop(name, None)

    # Roll is the task → DON'T penalize roll. Replace full upright with a
    # PITCH-ONLY upright penalty so it can't topple fore/aft while the roll is
    # left free to sway.
    cfg.rewards.pop("upright", None)
    cfg.rewards["pitch_upright"] = RewardTermCfg(
        func=microduck_mdp.pitch_only_upright_penalty,
        weight=1.0,
        params={"std": 0.2},
    )

    # Soften late action_rate so it doesn't over-damp the rock.
    cfg.curriculum.pop("action_rate_weight", None)
    if "action_rate_l2" in cfg.rewards:
        cfg.rewards["action_rate_l2"].weight = -0.3

    # ── MAIN: track the trunk ROLL angle (TASK-SPACE, like the bow's pitch) ────
    cfg.rewards["sway_roll_tracking"] = RewardTermCfg(
        func=microduck_mdp.sway_trunk_roll_tracking,
        weight=4.0,
        params={"amplitude_rad": SWAY_AMPLITUDE_RAD, "std": SWAY_TRACK_STD,
                "command_name": "twist"},
    )

    # Depth/motion bonus: pay roll velocity in the target direction → actually
    # rocking beats freezing at center.
    cfg.rewards["sway_roll_depth"] = RewardTermCfg(
        func=microduck_mdp.sway_trunk_roll_depth,
        weight=1.0,
        params={"amplitude_rad": SWAY_AMPLITUDE_RAD, "command_name": "twist"},
    )

    # ── STAND TALL: pin the non-sway leg joints to HOME ───────────────────────
    # The sway is a trunk ROLL, driven by hip_ROLL. The knee/ankle/hip_pitch
    # joints play NO part in it and should stay straight. With `pose` removed,
    # nothing constrained them, so the policy crouched (big knee/ankle angles =
    # bus 23/24/13/14) and staggered its feet to balance while rocking. Pin just
    # those "standing-skeleton" joints to HOME (hip_pitch, knee, ankle) while
    # leaving hip_roll (and hip_yaw) FREE for the sway. This keeps it standing
    # tall and rocking only at the hips — exactly what you asked for.
    cfg.rewards["stand_tall"] = RewardTermCfg(
        func=microduck_mdp.neck_joint_pos_l2,  # generic "joints → HOME" L2 penalty
        weight=-2.0,  # L2 ≥0 → negative weight
        params={"pattern": r".*(hip_pitch|knee|ankle).*"},
    )

    # ── Stability (same as the working bow) ───────────────────────────────────
    # Feet planted, heavily weighted: a wide support base is critical here since
    # rocking shifts weight between the feet.
    cfg.rewards["feet_on_ground"] = RewardTermCfg(
        func=microduck_mdp.feet_on_ground,
        weight=2.5,
        params={"sensor_name": "feet_ground_contact"},
    )
    # Trunk angular-velocity damping (roll rate is wanted, but damp the rest).
    if "body_ang_vel" in cfg.rewards:
        cfg.rewards["body_ang_vel"].weight = -0.10

    # Keep the head steady (train it in, don't lock in play).
    if "head_pose" in cfg.commands:
        hp = cfg.commands["head_pose"]
        hp.ranges = tuple((0.0, 0.0) for _ in hp.ranges)
    cfg.curriculum.pop("head_pose_range", None)
    cfg.curriculum.pop("head_pose_bias_weight", None)
    cfg.rewards["sway_head_steady"] = RewardTermCfg(
        func=microduck_mdp.neck_joint_pos_l2,
        weight=-1.0,
        params={},
    )

    # Stay in place: speed² + distance-from-spawn (the latter is what actually
    # stops a slow drift, as learned on the bow).
    cfg.rewards["stay_in_place"] = RewardTermCfg(
        func=microduck_mdp.stay_in_place_penalty,
        weight=1.0,
        params={},
    )
    cfg.rewards["horizontal_drift"] = RewardTermCfg(
        func=microduck_mdp.horizontal_drift_penalty,
        weight=5.0,
        params={},
    )

    # Clean demo: drop the inherited random push in PLAY only (keep it in
    # training for push-robustness). Without this the demo looks shoved.
    if play:
        cfg.events.pop("push_robot", None)

    return cfg


MicroduckSwayRlCfg = deepcopy(MicroduckRlCfg)
MicroduckSwayRlCfg.experiment_name = "sway"
MicroduckSwayRlCfg.run_name = "sway"
MicroduckSwayRlCfg.max_iterations = 3000
