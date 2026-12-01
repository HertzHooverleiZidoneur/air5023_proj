#!/usr/bin/env python3
"""Exercise a local USD through Isaac Lab with its Newton CUDA backend."""

import argparse
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path


def main():
    project_root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("WARP_CACHE_PATH", str(project_root / ".cache" / "warp"))
    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--kit-runtime", action="store_true", help="Also launch the Isaac Sim Kit runtime")
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.steps < 1 or not args.asset.is_file():
        parser.error("provide a local USD and a positive step count")
    if not args.device or not args.device.startswith("cuda"):
        parser.error("the Isaac Lab probe requires CUDA; use probe_newton_asset.py for Newton CPU")
    args.require_kit = args.kit_runtime

    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    physics = NewtonCfg(
        use_cuda_graph=False,
        solver_cfg=MJWarpSolverCfg(nconmax=1024),
    )

    with launch_simulation(physics, args) as resolved_physics:
        # Kit needs to load its own OpenUSD before any scene or manager imports.
        import numpy as np
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.sim import SimulationCfg, SimulationContext, UsdFileCfg
        from isaaclab.utils import instantiate
        from isaaclab_newton.physics import NewtonManager

        if not isinstance(resolved_physics, NewtonCfg) or resolved_physics.solver_cfg.nconmax != 1024:
            raise RuntimeError("Isaac Lab did not preserve the requested Newton MJWarp configuration")
        sim = SimulationContext(SimulationCfg(physics=resolved_physics, device=args.device, dt=1 / 240))
        scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=1.0)
        scene_cfg.robot = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=UsdFileCfg(usd_path=str(args.asset.resolve()), variants={"Physics": "mujoco"}),
        )
        scene = instantiate(scene_cfg)
        sim.reset()
        model = NewtonManager.get_model()
        if model is None or model.articulation_count == 0:
            raise RuntimeError("Isaac Lab did not initialize a Newton articulation")
        for step in range(args.steps):
            sim.step(render=bool(args.visualizer))
            state = NewtonManager.get_state_0()
            if not np.isfinite(state.joint_q.numpy()).all():
                raise RuntimeError(f"Non-finite Newton state at step {step + 1}")
        kit_api = sys.modules.get("omni.kit.app")
        kit_running = bool(kit_api and kit_api.get_app().is_running())
        if args.kit_runtime and not kit_running:
            raise RuntimeError("Isaac Sim Kit is not active in the requested Kit test")
        result = {
            "asset": str(args.asset),
            "isaaclab_distribution": version("isaaclab"),
            "newton_version": version("newton"),
            "isaacsim_distribution": version("isaacsim") if kit_running else None,
            "kit_running": kit_running,
            "visualizers": [type(visualizer).__name__ for visualizer in sim.visualizers],
            "physics": "newton_mjwarp",
            "physics_config": type(resolved_physics).__name__,
            "physics_manager": sim.physics_manager.__name__,
            "solver_config": type(resolved_physics.solver_cfg).__name__,
            "nconmax": resolved_physics.solver_cfg.nconmax,
            "device": str(model.device),
            "environments": scene.num_envs,
            "articulations": model.articulation_count,
            "bodies": model.body_count,
            "velocity_coordinates": model.joint_dof_count,
            "mimic_constraints": model.constraint_mimic_count,
            "steps_completed": args.steps,
        }
        with args.report.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2)
            output.write("\n")


if __name__ == "__main__":
    main()
