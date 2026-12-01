#!/usr/bin/env python3
"""Express the locked tip transforms of the pinned G1/Revo2 URDF as fixed joints."""

import argparse
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from audit_assets import DEFAULT_ASSETS_ROOT, asset_path, load_lock, sha256


def normalize_tips(root):
    changes = []
    for joint in root.findall("joint[@type='revolute']"):
        limit = joint.find("limit")
        lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
        if lower != upper:
            continue
        name = joint.attrib["name"]
        if not name.endswith(("_tip", "_tip_joint")) or joint.find("mimic") is not None:
            raise ValueError(f"Unexpected zero-travel joint {name}")

        origin = joint.find("origin")
        axis = joint.find("axis")
        rpy = list(map(float, origin.attrib["rpy"].split()))
        new_rpy = rpy.copy()
        if lower != 0:
            direction = list(map(float, axis.attrib["xyz"].split()))
            if direction != [0.0, 1.0, 0.0] or rpy[0] != 0 or rpy[2] != 0:
                raise ValueError(f"Cannot fold a non-pitch rotation on {name}")
            new_rpy[1] += lower
            origin.set("rpy", " ".join(str(angle) for angle in new_rpy))

        joint.set("type", "fixed")
        joint.remove(axis)
        joint.remove(limit)
        changes.append({"joint": name, "locked_radians": lower, "old_rpy": rpy, "new_rpy": new_rpy})
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--assets-root", type=Path, default=DEFAULT_ASSETS_ROOT)
    args = parser.parse_args()

    lock = load_lock()
    model = lock["models"]["g1_revo2"]
    repository, relative = model["repository"], model["path"]
    source = asset_path(args.assets_root, f"{repository}/{relative}")
    digest = sha256(source)
    if digest != lock["sources"][repository]["files"][relative]:
        raise ValueError("Combined URDF differs from the audited source revision")

    tree = ET.parse(source, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    changes = normalize_tips(tree.getroot())
    if len(changes) != model["expected_joint_counts"]["zero_travel"]:
        raise ValueError("The source has a different number of locked tips")

    args.destination.mkdir(parents=True, exist_ok=False)
    (args.destination / "meshes").symlink_to(os.path.relpath(source.parent / "meshes", args.destination))
    urdf = args.destination / source.name
    tree.write(urdf, encoding="utf-8", xml_declaration=True)
    with (args.destination / "adaptation.json").open("x", encoding="utf-8") as output:
        json.dump({"source_sha256": digest, "derived_sha256": sha256(urdf), "joint_changes": changes}, output, indent=2)
        output.write("\n")
    print(urdf)


if __name__ == "__main__":
    main()
