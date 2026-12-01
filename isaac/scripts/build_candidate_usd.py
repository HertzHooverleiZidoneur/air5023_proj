#!/usr/bin/env python3
"""Convert a vendor URDF with the Isaac Sim 6.2 standalone asset importer."""

import argparse
import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
from pxr import Usd, UsdGeom


def author_newton_stage(raw_usd, destination):
    raw = Usd.Stage.Open(str(raw_usd))
    source_prim = raw.GetDefaultPrim()
    if not source_prim or "mujoco" not in source_prim.GetVariantSet("Physics").GetVariantNames():
        raise RuntimeError("The converted USD has no Physics=mujoco variant")

    stage_path = destination / "newton.usda"
    stage = Usd.Stage.CreateNew(str(stage_path))
    root = stage.DefinePrim(source_prim.GetPath(), source_prim.GetTypeName())
    root.GetReferences().AddReference(f"./{raw_usd.relative_to(destination).as_posix()}")
    if not root.GetVariantSet("Physics").SetVariantSelection("mujoco"):
        raise RuntimeError("Could not select Physics=mujoco on the converted robot")
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(raw))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(raw))
    if raw.HasAuthoredMetadata("kilogramsPerUnit"):
        stage.SetMetadata("kilogramsPerUnit", raw.GetMetadata("kilogramsPerUnit"))
    errors = stage.GetCompositionErrors()
    if errors:
        raise RuntimeError(f"Could not compose the candidate: {errors}")
    stage.GetRootLayer().Save()
    return stage_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urdf", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--robot-type", choices=("Humanoid", "End Effector"), required=True)
    args = parser.parse_args()
    if not args.urdf.is_file() or args.urdf.suffix.lower() != ".urdf":
        parser.error("urdf must be a local URDF file")
    if args.destination.exists():
        parser.error("destination already exists; use a new directory")

    inputs = args.urdf.read_bytes()
    args.destination.mkdir(parents=True)
    config = URDFImporterConfig(
        urdf_path=str(args.urdf.resolve()),
        usd_path=str(args.destination.resolve()),
        robot_type=args.robot_type,
        fix_base=args.robot_type == "End Effector",
        merge_fixed_joints=False,
        collision_from_visuals=False,
        allow_self_collision=True,
        joint_target_type="none",
        override_joint_stiffness=0.0,
        override_joint_damping=0.0,
        run_asset_transformer=True,
        run_multi_physics_conversion=True,
    )
    result = Path(URDFImporter(config).import_urdf()).resolve()
    if not result.is_file():
        raise RuntimeError(f"Expected a local USD result, received {result}")
    stage = author_newton_stage(result, args.destination.resolve())
    report = {
        "input": str(args.urdf),
        "input_sha256": hashlib.sha256(inputs).hexdigest(),
        "converter_usd": str(result.relative_to(args.destination.resolve())),
        "newton_usd": stage.name,
        "physics_variant": "mujoco",
        "versions": {name: version(name) for name in ("isaacsim-asset-isolated", "urdf-usd-converter", "usd-exchange")},
        "importer_config": asdict(config),
    }
    with (args.destination / "conversion.json").open("x", encoding="utf-8") as metadata:
        json.dump(report, metadata, indent=2)
        metadata.write("\n")
    print(stage)


if __name__ == "__main__":
    main()
