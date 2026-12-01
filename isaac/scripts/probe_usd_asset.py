#!/usr/bin/env python3
"""Report USD composition, units, joint paths, variants and dependency resolution."""

import argparse
import json
import math
from pathlib import Path

from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils


def inspect(path):
    stage = Usd.Stage.Open(str(path))
    default_prim = stage.GetDefaultPrim()
    joints = []
    roots = []
    collider_count = 0
    rigid_bodies = 0
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            roots.append(str(prim.GetPath()))
        rigid_bodies += prim.HasAPI(UsdPhysics.RigidBodyAPI)
        collider_count += prim.HasAPI(UsdPhysics.CollisionAPI)
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            record = {
                "path": str(prim.GetPath()),
                "type": prim.GetTypeName(),
                "enabled": joint.GetJointEnabledAttr().Get(),
                "body0": [str(target) for target in joint.GetBody0Rel().GetTargets()],
                "body1": [str(target) for target in joint.GetBody1Rel().GetTargets()],
            }
            if prim.IsA(UsdPhysics.RevoluteJoint):
                revolute = UsdPhysics.RevoluteJoint(prim)
                limits = (revolute.GetLowerLimitAttr().Get(), revolute.GetUpperLimitAttr().Get())
                record["angle_limits_degrees"] = [
                    value if value is not None and math.isfinite(value) else None for value in limits
                ]
            mimic = prim.GetRelationship("newton:mimicJoint")
            if mimic:
                record["mimic_joint"] = [str(target) for target in mimic.GetTargets()]
            joints.append(record)

    physics_variants = default_prim.GetVariantSet("Physics") if default_prim else None
    root_path = path.resolve()

    def name_in_asset_tree(dependency):
        asset = Path(dependency)
        return str(asset.relative_to(root_path.parent)) if asset.is_relative_to(root_path.parent) else str(asset)

    layers, resolved, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(root_path)))
    return {
        "input": str(path),
        "usd_version": list(Usd.GetVersion()),
        "default_prim": str(default_prim.GetPath()) if default_prim else None,
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
        "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
        "articulation_roots": roots,
        "rigid_bodies": rigid_bodies,
        "collision_prims_including_instances": collider_count,
        "joints": joints,
        "physics_variants": physics_variants.GetVariantNames() if physics_variants else [],
        "selected_physics_variant": physics_variants.GetVariantSelection() if physics_variants else None,
        "layers": sorted(name_in_asset_tree(layer.realPath or layer.identifier) for layer in layers),
        "resolved_assets": sorted(name_in_asset_tree(asset) for asset in resolved),
        "unresolved_assets": sorted(unresolved),
        "composition_errors": [str(error) for error in stage.GetCompositionErrors()],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = inspect(args.asset)
    with args.report.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    return int(bool(result["composition_errors"]) or not result["default_prim"])


if __name__ == "__main__":
    raise SystemExit(main())
