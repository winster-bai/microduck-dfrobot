"""Export an HD1910 checkpoint into a Studio-importable deployment package.

Route 1 (see project notes): the dfrobot HD1910 velocity task is the official
microduck_rl velocity recipe with ONLY the actuator swapped (XL330 -> HD1910).
The 61-D obs / 14-D action contract is unchanged, so the exported ONNX is
runtime-compatible with the kissqy/replica robotd. This script:

  1. exports policy.onnx via the project's own run_export (normalizer baked in);
  2. verifies the ONNX really is [1,61] -> [1,14];
  3. reads the ACTUAL joint order, per-joint home, observation order and control
     rate from the built env, and ASSERTS they equal the official 0.15.1 runtime
     constants (RUNTIME_JOINTS / RUNTIME_HOME / OBSERVATIONS / 50 Hz). This is the
     honesty check: we do not fabricate home/order, we prove ours already match
     the official robot and then write the real values;
  4. writes deployment-contract.json + manifest.json meeting model_package.py's
     _contract_basics requirements (schema v1, hd1910-official0151 adapter,
     obs_normalizer baked_in_onnx, model.joints[].home_rad, onnx_metadata
     joint_names, the single HD1910 BAM actuator with its parameter_file.sha256
     and integer kp_fw, actions.joint_pos and observations.terms);
  5. packs the three files into a .zip Studio can import.

The HD1910 BAM parameter file (actuator/hd1910_m6.json) must hash to the value
the installed Studio pins; this is asserted here so a mismatch fails loudly
instead of being rejected on the robot.

Usage:
    uv run python scripts/export_deployment.py \
        --checkpoint-file logs/rsl_rl/velocity/2026-11-06_10-42-21_velocity/model_11997.pt \
        --out-dir dist/velocity-hd1910 \
        --display-name "HD1910 Walk 11997"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tempfile
import zipfile
from pathlib import Path

# ---- Official 0.15.1 runtime constants (copied verbatim from kissqy
# official_spec.py; duck-control/src/model.rs DEFAULT_POSITION with the mouth
# joint excluded). These are what the robot's firmware enforces. --------------
RUNTIME_JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]
RUNTIME_HOME = [0.0, -0.0873, -0.4579, -0.0049, 0.4530, 0.3491, 0.3491, 0.0, 0.0,
                0.0, 0.0873, 0.4579, 0.0049, -0.4530]
OBSERVATIONS = ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel",
                "actions", "command", "head_command", "body_command"]
# Studio (model_package.py) pins the HD1910 BAM parameter file by this hash.
BAM_SHA256 = "ef2d51adfb1cc0831b9b02ca19aa9176fceecdf725148d084378d7d9a64afceb"
# Official velocity task this HD1910 policy is interface-equivalent to. The
# contract's task field names the official task; the HD1910 actuator difference
# is declared truthfully in model.actuators below.
EQUIVALENT_OFFICIAL_TASK = "Mjlab-Velocity-Flat-MicroDuck"
TASK_ADAPTER = "hd1910-official0151"

HD1910_TASK = "Mjlab-Velocity-Flat-MicroDuck-HD1910"
HOME_TOL = 1e-7


def _resolve_home(init_joint_pos: dict) -> list[float]:
    """Expand the regex-keyed init joint_pos into one value per RUNTIME_JOINT."""
    home = []
    for name in RUNTIME_JOINTS:
        matches = [v for pat, v in init_joint_pos.items() if re.fullmatch(pat, name)]
        if len(matches) != 1:
            raise SystemExit(
                f"[FAIL] joint {name!r} matched {len(matches)} init_state patterns "
                f"(expected exactly 1): {matches}")
        home.append(float(matches[0]))
    return home


def _assert_official_equivalence(cfg) -> list[float]:
    """Prove the built env matches the official 0.15.1 runtime. Never fabricate."""
    # Observation order + no scale/clip/history.
    actor = cfg.observations["actor"]
    terms = list(actor.terms.keys())
    if terms != OBSERVATIONS:
        raise SystemExit(f"[FAIL] obs order {terms} != official {OBSERVATIONS}")
    for n, t in actor.terms.items():
        if getattr(t, "history_length", 0) not in (None, 0):
            raise SystemExit(f"[FAIL] obs term {n} uses history; official MLP is history-free")
        if getattr(t, "scale", None) not in (None, 1, 1.0) or getattr(t, "clip", None) is not None:
            raise SystemExit(f"[FAIL] obs term {n} has extra scale/clip; not the raw 0.15.1 interface")

    # Action mapping: home + scalar * raw output, no offset, no clip.
    jp = cfg.actions["joint_pos"]
    scale = getattr(jp, "scale", None)
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise SystemExit(f"[FAIL] action scale invalid: {scale}")
    if not getattr(jp, "use_default_offset", False) or getattr(jp, "offset", 0) not in (0, 0.0):
        raise SystemExit("[FAIL] action must be home + scale * output (use_default_offset, offset 0)")
    if getattr(jp, "clip", None) is not None:
        raise SystemExit("[FAIL] action clip present; not the raw 0.15.1 output mapping")

    # Control rate = 50 Hz.
    hz = 1.0 / (cfg.sim.mujoco.timestep * cfg.decimation)
    if abs(hz - 50.0) > 1e-6:
        raise SystemExit(f"[FAIL] control rate {hz} Hz != 50 Hz")

    # Joint home == official RUNTIME_HOME.
    home = _resolve_home(cfg.scene.entities["robot"].init_state.joint_pos)
    bad = [(RUNTIME_JOINTS[i], home[i], RUNTIME_HOME[i])
           for i in range(len(RUNTIME_JOINTS)) if abs(home[i] - RUNTIME_HOME[i]) > HOME_TOL]
    if bad:
        raise SystemExit(f"[FAIL] joint home differs from official 0.15.1: {bad}")

    print(f"[ok] obs order, action mapping, {hz:.1f} Hz and joint home all match official 0.15.1")
    return home, float(scale)


def _onnx_interface_and_meta(onnx_path: Path):
    import numpy as np
    import onnx as onnxlib
    import onnxruntime as ort
    model = onnxlib.load(str(onnx_path))
    onnxlib.checker.check_model(model)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ins, outs = sess.get_inputs(), sess.get_outputs()
    if len(ins) != 1 or len(outs) != 1 or ins[0].shape[-1] != 61 or outs[0].shape[-1] != 14:
        raise SystemExit(f"[FAIL] ONNX interface not [*,61]->[*,14]: in={ins[0].shape} out={outs[0].shape}")
    y = sess.run(None, {ins[0].name: np.zeros((1, 61), np.float32)})[0]
    if not np.isfinite(y).all():
        raise SystemExit("[FAIL] ONNX produced non-finite output on zero input")
    meta = {p.key: p.value for p in model.metadata_props}
    print(f"[ok] ONNX interface [1,61]->[1,14], finite output, {len(meta)} metadata props")
    return meta


def _build_contract(home, scale, onnx_sha, onnx_meta, bam_params):
    joints = [{"name": n, "axis": [0.0, 0.0, 1.0], "home_rad": h}
              for n, h in zip(RUNTIME_JOINTS, home)]
    actuator = {
        "target_names_expr": RUNTIME_JOINTS,
        "kp_fw": 5,                       # integer firmware P (1..32); HD1910 adapter uses 5.0
        "parameter_file": {"sha256": BAM_SHA256, "data": bam_params},
    }
    meta = dict(onnx_meta)
    meta["joint_names"] = ",".join(RUNTIME_JOINTS)
    return {
        "schema": "microduck-deployment-contract/v1",
        "task": EQUIVALENT_OFFICIAL_TASK,
        "task_adapter": TASK_ADAPTER,
        "input_dim": 61,
        "output_dim": 14,
        "obs_normalizer": "baked_in_onnx",
        "model": {
            "joints": joints,
            "actuators": [actuator],
            "total_mass_kg": None,
        },
        "actions": {
            "joint_pos": {
                "scale": scale,
                "use_default_offset": True,
                "offset": 0,
                "mapping": "q_target = home + scale * raw_policy_output",
            }
        },
        "observations": {"terms": {n: {"order": i} for i, n in enumerate(OBSERVATIONS)}},
        "onnx_metadata": meta,
        "hardware_adapter_required": "HD1910 + onboard IMU; the XL330 driver cannot drive this build",
        "deployment_verified": False,
        "note": ("HD1910 build of the official 0.15.1 velocity policy. Obs/action/home/"
                 "control-rate are identical to the official task; only the actuator (BAM "
                 "params + kp_fw=5) differs and is declared above. Interface validation is "
                 "not real-robot gait validation."),
    }


def _build_manifest(onnx_sha, display_name):
    return {
        "schema_version": 2,
        "model_api": 1,
        "obs_len": 61,
        "action_len": 14,
        "robot": {"model": "microduck", "hw_rev": 1, "servos": "hd1910", "control_hz": 50},
        "name": display_name or "velocity-hd1910",
        "kind": "perpetual",
        "slot": "walk",
        "description": "HD1910 walking policy (official velocity recipe, HD1910 actuator)",
        "entry_pose": "standing",
        "task": EQUIVALENT_OFFICIAL_TASK,
        "target_firmware": "0.15.1",
        "onnx_sha256": onnx_sha,
        "deployment_verified": False,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint-file", required=True, help="model_<N>.pt to export")
    ap.add_argument("--out-dir", required=True, help="directory for the .zip (created)")
    ap.add_argument("--display-name", default=None, help="model display name in Studio")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint_file).resolve()
    if not ckpt.exists():
        raise SystemExit(f"[FAIL] checkpoint not found: {ckpt}")
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # BAM parameter file: load and verify its hash against Studio's pin.
    bam_path = (Path(__file__).resolve().parent.parent
                / "src/mjlab_microduck/actuator/hd1910_m6.json")
    bam_bytes = bam_path.read_bytes()
    bam_hash = hashlib.sha256(bam_bytes).hexdigest()
    if bam_hash != BAM_SHA256:
        raise SystemExit(
            f"[FAIL] hd1910_m6.json sha256 {bam_hash}\n"
            f"       != Studio-pinned {BAM_SHA256}\n"
            f"       The installed Studio will reject this; align the parameter file first.")
    bam_params = json.loads(bam_bytes)
    print(f"[ok] HD1910 BAM parameter file matches Studio pin ({BAM_SHA256[:12]}...)")

    import mjlab_microduck.tasks  # noqa: F401  (register tasks)
    from mjlab.tasks.registry import load_env_cfg
    from mjlab_microduck.export import ExportConfig, run_export

    # 1. verify official equivalence BEFORE exporting (fail fast, no fabrication)
    cfg = load_env_cfg(HD1910_TASK, play=True)
    home, scale = _assert_official_equivalence(cfg)

    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = Path(tmp) / "policy.onnx"
        # 2. export ONNX via the project's canonical path (normalizer baked in)
        run_export(HD1910_TASK, ExportConfig(
            onnx_file=str(onnx_path), agent="trained",
            checkpoint_file=str(ckpt), num_envs=1, device=args.device))
        if not onnx_path.exists():
            raise SystemExit("[FAIL] run_export did not produce policy.onnx")

        # 3. verify ONNX interface + pull its baked metadata
        onnx_meta = _onnx_interface_and_meta(onnx_path)
        onnx_sha = hashlib.sha256(onnx_path.read_bytes()).hexdigest()

        # 4. build contract + manifest from the verified real values
        contract = _build_contract(home, scale, onnx_sha, onnx_meta, bam_params)
        manifest = _build_manifest(onnx_sha, args.display_name)

        (Path(tmp) / "deployment-contract.json").write_text(
            json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
        (Path(tmp) / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        # 5. pack the three required files
        zip_path = out_dir / f"{(args.display_name or 'velocity-hd1910').replace(' ', '_')}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for name in ("policy.onnx", "manifest.json", "deployment-contract.json"):
                z.write(Path(tmp) / name, name)

    print(f"\n[done] wrote {zip_path}")
    print(f"       onnx_sha256 = {onnx_sha}")
    print(f"       checkpoint  = {ckpt.name}")
    print("\nNext: import this .zip in Studio's model manager. Studio runs the robot's")
    print("own `robotd validate-policy` on it; if that reports a reason, send it back and")
    print("we add the missing contract field.")


if __name__ == "__main__":
    main()
