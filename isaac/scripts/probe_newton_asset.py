#!/usr/bin/env python3
"""Import a URDF or USD in Newton and optionally step the unmodified model."""

import argparse
import json
import traceback
import warnings
from importlib.metadata import version
from pathlib import Path

import newton
import numpy as np
import warp as wp


def limit_violations(model, state):
    joint_type = model.joint_type.numpy()
    q = state.joint_q.numpy()
    q_start = model.joint_q_start.numpy()
    qd_start = model.joint_qd_start.numpy()
    lower = model.joint_limit_lower.numpy()
    upper = model.joint_limit_upper.numpy()
    violations = []
    for index, label in enumerate(model.joint_label):
        if joint_type[index] not in (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC):
            continue
        position = float(q[q_start[index]])
        low = float(lower[qd_start[index]])
        high = float(upper[qd_start[index]])
        if position < low - 1e-6 or position > high + 1e-6:
            violations.append({"joint": label, "position": position, "lower": low, "upper": high})
    return violations


def mimic_error(model, state):
    if model.constraint_mimic_count == 0:
        return None
    q = state.joint_q.numpy()
    starts = model.joint_q_start.numpy()
    follower = q[starts[model.constraint_mimic_joint0.numpy()]]
    leader = q[starts[model.constraint_mimic_joint1.numpy()]]
    expected = model.constraint_mimic_coef0.numpy() + model.constraint_mimic_coef1.numpy() * leader
    active = model.constraint_mimic_enabled.numpy().astype(bool)
    return float(np.max(np.abs(follower[active] - expected[active]))) if active.any() else None


def probe(args, report):
    wp.config.kernel_cache_dir = str(args.kernel_cache.resolve())
    wp.init()
    solver_type = newton.solvers.SolverMuJoCo
    builder = newton.ModelBuilder()
    solver_type.register_custom_attributes(builder)
    builder.begin_world()
    if args.asset.suffix.lower() == ".urdf":
        builder.add_urdf(str(args.asset.resolve()), floating=args.floating)
    else:
        builder.add_usd(str(args.asset.resolve()), floating=args.floating)
    builder.end_world()
    report["stage"] = "builder_imported"

    model = builder.finalize(device=args.device)
    state_in = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
    report["stage"] = "model_finalized"
    report["model"] = {
        "device": str(model.device),
        "bodies": model.body_count,
        "joints_with_root": model.joint_count,
        "velocity_coordinates": model.joint_dof_count,
        "position_coordinates": model.joint_coord_count,
        "shape_count": model.shape_count,
        "mimic_constraints": model.constraint_mimic_count,
        "mass_kg_after_import": float(model.body_mass.numpy().sum()),
        "initial_limit_violations": limit_violations(model, state_in),
    }
    if args.steps == 0:
        return

    solver = solver_type(model, use_mujoco_cpu=not model.device.is_cuda, nconmax=args.nconmax)
    report["stage"] = "solver_initialized"
    report["solver"] = type(solver).__name__
    report["solver_device"] = "mjwarp_cuda" if model.device.is_cuda else "mujoco_cpu"
    report["solver_equality_constraints"] = int(solver.mj_model.neq)
    state_out = model.state()
    control = model.control()
    initial_xyz = state_in.body_q.numpy()[:, :3].copy()
    report["initial_max_mimic_error_rad"] = mimic_error(model, state_in)
    for index in range(args.steps):
        state_in.clear_forces()
        solver.step(state_in, state_out, control, None, args.dt)
        state_in, state_out = state_out, state_in
        if not all(np.isfinite(array.numpy()).all() for array in (state_in.body_q, state_in.joint_q, state_in.joint_qd)):
            raise RuntimeError(f"Non-finite state at step {index + 1}")
        report["steps_completed"] = index + 1
    report["final_limit_violations"] = limit_violations(model, state_in)
    report["final_max_mimic_error_rad"] = mimic_error(model, state_in)
    motion = state_in.body_q.numpy()[:, :3] - initial_xyz
    report["maximum_body_translation_m"] = float(np.max(np.linalg.norm(motion, axis=1), initial=0.0))
    report["stage"] = "stepped"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--kernel-cache", type=Path, default=Path(".cache/warp"))
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--floating", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--dt", type=float, default=1 / 240)
    parser.add_argument("--nconmax", type=int, help="Override the solver's rigid contact capacity per world")
    args = parser.parse_args()
    if not args.asset.is_file() or args.asset.suffix.lower() not in (".urdf", ".usd", ".usda", ".usdc"):
        parser.error("asset must be a local URDF or USD file")
    if args.steps < 0 or not np.isfinite(args.dt) or args.dt <= 0:
        parser.error("steps must be nonnegative and dt must be finite and positive")
    if args.nconmax is not None and args.nconmax <= 0:
        parser.error("nconmax must be positive")

    report = {
        "asset": str(args.asset),
        "versions": {name: version(name) for name in ("newton", "warp-lang", "mujoco", "mujoco-warp")},
        "device_requested": args.device,
        "floating_override": args.floating,
        "steps_requested": args.steps,
        "steps_completed": 0,
        "dt_seconds": args.dt,
        "nconmax_requested": args.nconmax,
        "stage": "starting",
    }
    with args.report.open("x", encoding="utf-8") as output, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            probe(args, report)
        except Exception as error:
            report["status"] = "failed"
            report["error"] = f"{type(error).__name__}: {error}"
            traceback.print_exc()
        else:
            report["status"] = "completed"
        report["warnings"] = [str(warning.message) for warning in caught]
        json.dump(report, output, indent=2)
        output.write("\n")
    return int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
