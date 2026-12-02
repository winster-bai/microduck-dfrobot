"""Microduck BOW task — stand, lean forward (bow), hold, return to standing.

This copies the GROUND_PICK recipe, which is the structure that actually
converges on this robot: a phase-GATED POSE target (STAND -> BOW -> STAND)
blended by phase_pose_blend, NOT a continuous sinusoid. The earlier sway/squat
tasks failed because continuous position/velocity tracking lets the policy park
at the midpoint; a phased pose target with a single clear goal per segment does
not have that exploit (official AGENTS.md: "the path is what RL should discover
— don't track a dense trajectory").

Phase segments (in the twist slot [cos2πφ, sin2πφ, 0], period BOW_PERIOD):
    [0, descent_end)      stand -> bow      (lean forward)
    [descent_end, hold)   hold the bow
    [hold, rise_end)      bow -> stand      (straighten up)
    [rise_end, 1)         stand (rest)

Rewards (mirrors ground_pick):
    bow_pose_tracking   — track the phase-blended bow pose (MAIN)
    bow_depth           — reward actually reaching bow depth (anti-"freeze")
    feet_on_ground      — feet planted
    pitch? no: the bow IS a pitch motion, so we DON'T penalize pitch. Keep roll
                          controlled via the standard upright but at low weight.
    stay_in_place       — no drift
Removed: walking terms + `pose` (pose pins legs at HOME, fighting the bow).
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
BOW_PERIOD = 5.0            # 4→5 s: slower bow = more time to stay balanced
# Bow is now defined by the TRUNK PITCH ANGLE (task-space), not a joint angle.
# Forward lean (nose down) is +2·qy; 0.6 rad ≈ 34° bow.
BOW_PITCH_RAD = 0.6
BOW_PITCH_STD = 0.2         # Gaussian std on trunk-pitch tracking error (rad)
# Phase segmentation (fractions of the cycle).
# TUNED FOR ONE-SHOT (episodic) DEPLOYMENT: the runtime plays phase 0 → END_PHASE
# once and stops (kissqy's infer uses end_phase=0.7). So the bow+rise+settle MUST
# finish BEFORE 0.7, or the one-shot clip gets cut off mid-rise (ground_pick has
# exactly this bug: its RISE_END=0.80 > 0.70, author flagged it). We put the
# rise fully done by 0.65 and leave 0.65→1.0 as a standing "settle" segment so
# that at the 0.70 cut the duck is already standing clean.
END_PHASE = 0.7             # must match the runtime's episodic cutoff
DESCENT_END = 0.30          # down by 30% of the cycle
HOLD_END = 0.42             # short hold at the bottom
RISE_END = 0.65             # fully back up BEFORE the 0.70 cutoff


def make_microduck_bow_env_cfg(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    # ── Command: cyclic phase in the twist slot ───────────────────────────────
    base_cmd = deepcopy(cfg.commands["twist"])
    base_cmd.rel_standing_envs = 0.0
    base_cmd.rel_heading_envs = 0.0
    allowed = {f.name for f in dataclasses.fields(microduck_mdp.GroundPickPhaseCommandCfg)}
    carried = {k: v for k, v in vars(base_cmd).items() if k in allowed}
    carried.update(class_type=microduck_mdp.GroundPickPhaseCommand, period=BOW_PERIOD,
                   # ONE-SHOT: start every episode at phase 0 (standing), like the
                   # runtime where the button starts the cycle from standing. This
                   # trains "bow once from standing", matching episodic playback —
                   # not the random-phase continuous loop (that's for perpetual).
                   randomize_phase=False)
    cfg.commands["twist"] = microduck_mdp.GroundPickPhaseCommandCfg(**carried)
    cfg.curriculum.pop("command_vel", None)

    # ── Remove walking terms + `pose` (pose pins legs to HOME, fights the bow) ─
    for name in ("air_time", "foot_clearance", "foot_swing_height",
                 "track_linear_velocity", "track_angular_velocity", "pose"):
        cfg.rewards.pop(name, None)

    # The bow IS a forward pitch, so DON'T penalize pitch. Keep the standard
    # upright but weak and only to stop sideways (roll) topple / overshoot.
    if "upright" in cfg.rewards:
        cfg.rewards["upright"].weight = 0.3

    # Remove the inherited random push in PLAY only. The velocity env injects a
    # random body velocity every 0.5-1 s in play mode (antidisturbance DR) — in a
    # stand-in-place bow demo that just looks like the robot getting shoved
    # ("the green command arrow suddenly spikes and it staggers"). Keep it during
    # TRAINING so the policy still learns to be robust to pushes; only drop it for
    # a clean demo.
    if play:
        cfg.events.pop("push_robot", None)

    # Soften the late action_rate so it doesn't over-damp the bow motion.
    cfg.curriculum.pop("action_rate_weight", None)
    if "action_rate_l2" in cfg.rewards:
        cfg.rewards["action_rate_l2"].weight = -0.3

    _phase = dict(descent_end=DESCENT_END, hold_end=HOLD_END, rise_end=RISE_END,
                  command_name="twist")

    # ── MAIN: track the TRUNK PITCH ANGLE of the bow (TASK-SPACE, like ──────────
    #    ground_pick rewards the mouth's world height — NOT a joint angle). ──────
    # The previous joint-angle version failed: the policy flexed both hips in
    # opposite directions to satisfy "hip_pitch delta" while the TRUNK stayed
    # vertical (measured trunk_z unchanged) — no actual bow. Rewarding the trunk
    # pitch angle forces the body to really lean forward; the policy discovers
    # the hip+ankle coordination itself.
    cfg.rewards["bow_pitch_tracking"] = RewardTermCfg(
        func=microduck_mdp.bow_trunk_pitch_tracking,
        weight=4.0,
        params={"bow_pitch_rad": BOW_PITCH_RAD, "std": BOW_PITCH_STD, **_phase},
    )

    # Depth bonus on ACTUAL forward trunk pitch — ~0 when upright even if the
    # blend asks for a bow, so staying vertical can't farm the tracking Gaussian.
    cfg.rewards["bow_depth"] = RewardTermCfg(
        func=microduck_mdp.bow_trunk_pitch_depth,
        weight=2.0,
        params={"bow_pitch_rad": BOW_PITCH_RAD, **_phase},
    )

    # ── GET BACK UP: a strong return-phase reward, like ground_pick ───────────
    # The first bow runs leaned down fine but didn't stand back up: there was a
    # `bow_depth` incentive to go DOWN but nothing rewarding the return, and
    # `upright` was weakened to 0.3 so standing straight paid almost nothing
    # (final upright reward was ~0.09). ground_pick fixes exactly this with a
    # phase-gated return-upright term (weight 4.0) + return-pose term (6.0) that
    # only fire during the rise. Reuse them.
    cfg.rewards["bow_return_upright"] = RewardTermCfg(
        func=microduck_mdp.ground_pick_return_upright_phased,
        weight=4.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "std": 0.3,
                "command_name": "twist", "hold_end": HOLD_END, "rise_end": RISE_END},
    )
    # Return to HOME leg/neck pose during the rise (brings it fully upright and
    # re-plants the feet). Legs + neck, like ground_pick's two return_pose terms.
    cfg.rewards["bow_return_pose"] = RewardTermCfg(
        func=microduck_mdp.ground_pick_return_pose_phased,
        weight=6.0,
        params={"std": 0.3, "command_name": "twist",
                "joint_indices": [0, 1, 2, 3, 4, 9, 10, 11, 12, 13],  # both legs
                "hold_end": HOLD_END, "rise_end": RISE_END},
    )

    # ── Keep the HEAD steady throughout (train it in, like ground_pick) ───────
    # The head wandered because nothing constrained it AND head_pose was still
    # being randomly sampled (inherited from velocity). Official tasks keep the
    # head calm via a reward (ground_pick's return_pose_neck), not by locking it
    # in play. Do both: (1) pin the head_pose command to 0 so the policy isn't
    # told to look around, (2) reward neck/head joints staying near HOME across
    # the WHOLE cycle (always-on gate via a full-range rise window).
    if "head_pose" in cfg.commands:
        hp = cfg.commands["head_pose"]
        hp.ranges = tuple((0.0, 0.0) for _ in hp.ranges)  # never command a head move
    cfg.curriculum.pop("head_pose_range", None)   # don't widen it back open
    cfg.curriculum.pop("head_pose_bias_weight", None)
    cfg.rewards["bow_head_steady"] = RewardTermCfg(
        func=microduck_mdp.neck_joint_pos_l2,
        weight=-1.0,  # L2 deviation ≥0 → negative weight; pulls neck/head to HOME
        params={},    # uses its default neck/head joint selector
    )

    # Feet planted throughout — WEIGHT RAISED 1.0 → 2.5. The last run had
    # feet_on_ground only 0.68/1.0: feet were lifting/rocking during the bow,
    # which is the main source of the wobble (small, unstable support base).
    # A stronger incentive to keep BOTH soles down widens the support base and
    # is the most direct stability fix here.
    cfg.rewards["feet_on_ground"] = RewardTermCfg(
        func=microduck_mdp.feet_on_ground,
        weight=2.5,
        params={"sensor_name": "feet_ground_contact"},
    )

    # Trunk angular-velocity penalty raised (velocity default -0.05 → -0.15):
    # the bow run showed body_ang_vel reward -0.12, i.e. the trunk was rotating
    # fast/jerkily during the lean. Damping it makes the bow & rise smoother.
    if "body_ang_vel" in cfg.rewards:
        cfg.rewards["body_ang_vel"].weight = -0.15

    # Stay in place — two complementary self-negating penalties (positive weight):
    #   stay_in_place: xy SPEED² — damps fast lurching during the motion.
    #   horizontal_drift: xy DISTANCE from spawn — the key one for "stepped
    #     forward and didn't come back". Speed² alone was ~-0.018 total (too weak
    #     vs ~6 of positive reward), so the robot drifted for free. Distance keeps
    #     costing until it returns, making staying put the low-cost behavior.
    # Kept MODERATE (5.0), not crushing: the forward step may partly be the policy
    # catching its balance on the rise — too harsh and it could get less stable or
    # fall. Raise to ~10 if it still drifts; lower if it gets twitchy/unstable.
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

    return cfg


MicroduckBowRlCfg = deepcopy(MicroduckRlCfg)
MicroduckBowRlCfg.experiment_name = "bow"
MicroduckBowRlCfg.run_name = "bow"
MicroduckBowRlCfg.max_iterations = 3000
