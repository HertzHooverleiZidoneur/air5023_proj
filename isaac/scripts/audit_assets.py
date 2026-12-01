"""Verify pinned vendor models and report the URDF data used by the platform."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS_ROOT = PROJECT_ROOT / ".cache" / "assets"
LOCK_PATH = PROJECT_ROOT / "configs" / "assets.lock.json"
MOTION_JOINTS = {"revolute", "continuous", "prismatic"}


def load_lock():
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    if lock["schema_version"] != 1:
        raise ValueError(f"Unsupported asset lock schema in {LOCK_PATH}")
    return lock


def locked_files(lock):
    for repository, source in lock["sources"].items():
        for relative, digest in source["files"].items():
            yield repository, source["commit"], relative, digest


def asset_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Asset path escapes {root}: {relative}")
    return path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_files(root, lock):
    verified = {}
    errors = []
    for repository, _, relative, expected in locked_files(lock):
        label = f"{repository}/{relative}"
        try:
            path = asset_path(root, label)
            actual = sha256(path)
            if actual != expected:
                raise ValueError(f"SHA-256 {actual}, expected {expected}")
            verified[path] = actual
        except (OSError, ValueError) as exc:
            errors.append(f"{label}: {exc}")
    return verified, errors


def attributes(element, tag):
    child = element.find(tag)
    return child.attrib if child is not None else {}


def vector(text):
    result = [float(part) for part in text.split()]
    if len(result) != 3 or not all(math.isfinite(value) for value in result):
        raise ValueError(f"Invalid URDF vector {text!r}")
    return result


def origin(element):
    values = attributes(element, "origin")
    return {key: vector(values.get(key, "0 0 0")) for key in ("xyz", "rpy")}


def named_elements(root, tag):
    result = {}
    for element in root.findall(tag):
        name = element.attrib["name"]
        if not name or name in result:
            raise ValueError(f"Empty or repeated {tag} name {name!r}")
        result[name] = element
    return result


def joint_record(element):
    kind = element.attrib["type"]
    limits = {key: float(value) for key, value in attributes(element, "limit").items()}
    coupling = attributes(element, "mimic")
    angular_range = [limits[key] for key in ("lower", "upper") if key in limits]
    if kind in {"revolute", "prismatic"} and (len(angular_range) != 2 or angular_range[0] > angular_range[1]):
        raise ValueError(f"Invalid joint limit on {element.attrib['name']}")
    if kind == "fixed":
        category = "fixed"
    elif kind not in MOTION_JOINTS:
        category = "other"
    elif coupling:
        category = "mimic"
    elif len(angular_range) == 2 and angular_range[0] == angular_range[1]:
        category = "zero_travel"
    else:
        category = "driven"

    axis = vector(attributes(element, "axis").get("xyz", "1 0 0")) if kind in MOTION_JOINTS else None
    if axis is not None and not any(axis):
        raise ValueError(f"Zero joint axis on {element.attrib['name']}")
    if not all(math.isfinite(value) for value in limits.values()):
        raise ValueError(f"Non-finite joint limits on {element.attrib['name']}")
    return {
        "type": kind,
        "kind": category,
        "parent": attributes(element, "parent")["link"],
        "child": attributes(element, "child")["link"],
        "origin": origin(element),
        "axis": axis,
        "limits": limits,
        "mimic": {
            "joint": coupling["joint"],
            "multiplier": float(coupling.get("multiplier", 1)),
            "offset": float(coupling.get("offset", 0)),
        } if coupling else None,
    }


def validate_tree(links, joints):
    children = defaultdict(list)
    parents = {}
    for name, joint in joints.items():
        parent, child = joint["parent"], joint["child"]
        if parent not in links or child not in links or child in parents:
            raise ValueError(f"Invalid parent/child link on {name}")
        parents[child] = parent
        children[parent].append(child)

    roots = set(links) - parents.keys()
    if len(roots) != 1:
        raise ValueError(f"Expected one root in joint tree, found {sorted(roots)}")
    root = roots.pop()
    to_visit = [root]
    visited = set()
    while to_visit:
        link = to_visit.pop()
        if link in visited:
            raise ValueError(f"Joint graph revisits {link}")
        visited.add(link)
        to_visit.extend(children[link])
    if visited != set(links):
        raise ValueError(f"Disconnected links: {sorted(set(links) - visited)}")
    return root


def determinant(a, b, c, d, e, f):
    return a * (d * f - e * e) - b * (b * f - c * e) + c * (b * e - c * d)


def inertia_properties(tensor):
    scale = max(abs(value) for value in tensor.values())
    if not scale or not all(math.isfinite(value) for value in tensor.values()):
        return False, False
    a, b, c, d, e, f = (tensor[key] / scale for key in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"))
    positive_definite = a > 0 and a * d - b * b > 0 and determinant(a, b, c, d, e, f) > 0
    # Triangle inequalities for the principal moments correspond to PSD of tr(I)/2 * 1 - I.
    half_trace = (a + d + f) / 2
    x, y, z = half_trace - a, half_trace - d, half_trace - f
    minors = (x, y, z, x * y - b * b, x * z - c * c, y * z - e * e, determinant(x, -b, -c, y, -e, z))
    return positive_definite, min(minors) >= -1e-12


def link_record(element, path, root, verified):
    inertial = element.find("inertial")
    mass_properties = None
    if inertial is not None:
        mass = float(attributes(inertial, "mass")["value"])
        tensor = {key: float(value) for key, value in attributes(inertial, "inertia").items()}
        positive_definite, triangle_inequality = inertia_properties(tensor)
        if not (math.isfinite(mass) and mass > 0 and positive_definite and triangle_inequality):
            raise ValueError(f"Invalid mass or inertia on {element.attrib['name']}")
        mass_properties = {
            "mass_kg": mass,
            "origin": origin(inertial),
            "inertia_kg_m2": tensor,
            "positive_definite": positive_definite,
            "triangle_inequality": triangle_inequality,
        }

    result = {"inertial": mass_properties}
    for name in ("visual", "collision"):
        result[name] = []
        for shape in element.findall(name):
            geometry = shape.find("geometry")
            if geometry is None or len(geometry) != 1:
                raise ValueError(f"Expected one {name} geometry on {element.attrib['name']}")
            primitive = geometry[0]
            values = {"type": primitive.tag, "parameters": dict(primitive.attrib), "origin": origin(shape)}
            if primitive.tag == "mesh":
                referenced = asset_path(root, path.parent / primitive.attrib["filename"])
                if referenced not in verified:
                    raise ValueError(f"Missing or unlocked mesh: {referenced}")
                values.update(mesh_path=referenced.relative_to(root).as_posix(), mesh_sha256=verified[referenced])
            material = attributes(shape, "material").get("name")
            if material:
                values["material"] = material
            result[name].append(values)
    return result


def summarize_geometry(links):
    def geometry_meshes(kind):
        return {
            shape["mesh_path"]: shape["mesh_sha256"]
            for link in links.values() for shape in link[kind] if shape["type"] == "mesh"
        }

    visual, collision = geometry_meshes("visual"), geometry_meshes("collision")
    visual_digests = set(visual.values())
    return {
        "unique_mesh_paths": len(visual.keys() | collision.keys()),
        "visual_mesh_paths": len(visual),
        "collision_mesh_paths": len(collision),
        "collision_mesh_paths_reused_from_visual": sorted(visual.keys() & collision.keys()),
        "collision_mesh_paths_with_visual_bytes": sorted(
            path for path, digest in collision.items() if digest in visual_digests
        ),
        "links_without_collision": [name for name, link in links.items() if not link["collision"]],
        "links_without_inertia": [name for name, link in links.items() if link["inertial"] is None],
    }


def mimic_limit_issues(joints):
    issues = []
    for name, joint in joints.items():
        if joint["kind"] != "mimic":
            continue
        mimic = joint["mimic"]
        reference = joints.get(mimic["joint"])
        if not reference or reference["kind"] != "driven":
            raise ValueError(f"Invalid mimic source on {name}")
        if not all(math.isfinite(mimic[key]) for key in ("multiplier", "offset")):
            raise ValueError(f"Invalid mimic coefficients on {name}")
        calculated = sorted(
            reference["limits"][key] * mimic["multiplier"] + mimic["offset"] for key in ("lower", "upper")
        )
        lower, upper = joint["limits"]["lower"], joint["limits"]["upper"]
        if calculated[0] < lower - 1e-9 or calculated[1] > upper + 1e-9:
            issues.append({"joint": name, "source": mimic["joint"], "mimic_at_source_limits": calculated,
                           "declared_limits": [lower, upper]})
    return issues


def read_model(root, specification, verified):
    relative = f"{specification['repository']}/{specification['path']}"
    path = asset_path(root, relative)
    if path not in verified:
        raise ValueError(f"Missing or unlocked URDF: {relative}")
    robot = ET.parse(path).getroot()
    if robot.tag != "robot":
        raise ValueError(f"Missing URDF robot element in {relative}")
    links = {name: link_record(item, path, root, verified) for name, item in named_elements(robot, "link").items()}
    joints = {name: joint_record(item) for name, item in named_elements(robot, "joint").items()}
    root_link = validate_tree(links, joints)
    counts = dict(Counter(joint["kind"] for joint in joints.values()))
    expected = {key: value for key, value in specification["expected_joint_counts"].items() if value}
    if root_link != specification["root_link"] or counts != expected:
        raise ValueError(f"Unexpected source topology {relative}: root {root_link}, joint counts {counts}")

    return {
        "source_path": relative,
        "sha256": verified[path],
        "robot_name": robot.attrib["name"],
        "root_link": root_link,
        "link_count": len(links),
        "joint_type_counts": dict(Counter(joint["type"] for joint in joints.values())),
        "joint_counts": {**dict.fromkeys(specification["expected_joint_counts"], 0), **counts},
        "total_model_mass_kg": math.fsum(link["inertial"]["mass_kg"] for link in links.values() if link["inertial"]),
        "geometry": summarize_geometry(links),
        "mimic_limit_issues": mimic_limit_issues(joints),
        "links": links,
        "joints": joints,
    }


def body_differences(body, combined):
    body_joints, combined_joints = body["joints"], combined["joints"]
    body_drives = [name for name, joint in body_joints.items() if joint["kind"] == "driven"]
    common_links = body["links"].keys() & combined["links"].keys()
    return {
        "missing_body_joints": [name for name in body_drives if name not in combined_joints],
        "changed_body_joints": {
            name: {"body": body_joints[name], "combined": combined_joints[name]}
            for name in body_drives if name in combined_joints and body_joints[name] != combined_joints[name]
        },
        "changed_link_inertia": {
            name: {"body": body["links"][name]["inertial"], "combined": combined["links"][name]["inertial"]}
            for name in sorted(common_links) if body["links"][name]["inertial"] != combined["links"][name]["inertial"]
        },
        "total_mass_delta_kg": combined["total_model_mass_kg"] - body["total_model_mass_kg"],
    }


def hand_mapping(model, side, channels):
    joints = model["joints"]
    active = []
    for channel in channels:
        name = f"{side}_{channel['joint_suffix']}"
        source = joints[name]
        if source["kind"] != "driven":
            raise ValueError(f"Expected active hand joint {name}")
        lower, upper = source["limits"]["lower"], source["limits"]["upper"]
        speed = source["limits"]["velocity"]
        mimics = []
        for dependent, joint in joints.items():
            mimic = joint["mimic"]
            if not mimic or mimic["joint"] != name:
                continue
            ratio, offset = mimic["multiplier"], mimic["offset"]
            bounds = [joint["limits"][key] for key in ("lower", "upper")]
            if ratio == 0:
                if not bounds[0] <= offset <= bounds[1]:
                    raise ValueError(f"Impossible constant mimic on {dependent}")
            else:
                inverse = sorted((limit - offset) / ratio for limit in bounds)
                lower, upper = max(lower, inverse[0]), min(upper, inverse[1])
                speed = min(speed, joint["limits"]["velocity"] / abs(ratio))
            mimics.append({"joint": dependent, "multiplier": ratio, "offset_rad": offset,
                           "declared_range_rad": bounds})
        if lower > upper:
            raise ValueError(f"No feasible command range for {name}")
        active.append({
            "modbus_index": channel["index"],
            "name": channel["name"],
            "joint": name,
            "nominal_device_range_degrees": channel["nominal_range_degrees"],
            "urdf_limits": source["limits"],
            "model_command_range_rad": [lower, upper],
            "model_speed_limit_rad_s": speed,
            "mimic": mimics,
        })
    locked = {
        name: joint["limits"]["lower"] for name, joint in joints.items()
        if name.startswith(f"{side}_") and joint["kind"] == "zero_travel"
    }
    return {"channels": active, "locked_joint_positions_rad": locked}


def joint_mapping(models, lock):
    body, combined = models["g1_body"], models["g1_revo2"]
    body_names = [name for name, joint in body["joints"].items() if joint["kind"] == "driven"]
    channels = lock["revo2_modbus"]["channels"]
    sides = ("left", "right")
    model_sources = {
        key: {"path": model["source_path"], "sha256": model["sha256"],
              "commit": lock["sources"][lock["models"][key]["repository"]]["commit"]}
        for key, model in models.items()
    }
    combined_hands = {side: hand_mapping(combined, side, channels) for side in sides}
    names = body_names + [entry["joint"] for side in sides for entry in combined_hands[side]["channels"]]
    declared_drives = {name for name, joint in combined["joints"].items() if joint["kind"] == "driven"}
    if len(names) != len(declared_drives) or set(names) != declared_drives:
        raise ValueError("Body and hand maps do not cover the driven joint set")
    return {
        "schema_version": 1,
        "status": "derived_from_pinned_urdf_and_vendor_protocol",
        "dynamics_verified": False,
        "hardware_calibrated": False,
        "model_sources": model_sources,
        "hand_protocol_source": lock["revo2_modbus"]["documentation"],
        "hand_protocol_edition": lock["revo2_modbus"]["edition"],
        "body": {"order": "g1_body_urdf", "joint_names": body_names,
                 "combined_urdf_limits": {name: combined["joints"][name]["limits"] for name in body_names}},
        "combined_hands": combined_hands,
        "standalone_hands": {side: hand_mapping(models[f"revo2_{side}"], side, channels) for side in sides},
        "wrist_mounts": {
            side: {name: joint for name, joint in combined["joints"].items() if joint["parent"] == f"{side}_wrist_yaw_link"}
            for side in sides
        },
    }


def verify_reference_usd(root, lock, verified):
    spec = lock["g1_reference_usd"]
    files = []
    for relative in [spec["entrypoint"], *spec["layers"]]:
        path = asset_path(root, f"{spec['repository']}/{relative}")
        if path not in verified:
            raise ValueError(f"Missing or unlocked USD layer: {relative}")
        with path.open("rb") as stream:
            if stream.read(8) != b"PXR-USDC":
                raise ValueError(f"Unexpected USD header: {relative}")
        files.append({"path": relative, "sha256": verified[path], "bytes": path.stat().st_size})
    return {"repository": spec["repository"], "mode_machine": spec["mode_machine"],
            "status": "bytes_and_usdc_headers_verified", "stage_opened": False, "files": files}


def write_json(path, data):
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, default=DEFAULT_ASSETS_ROOT)
    parser.add_argument("--report", type=Path, help="write the static asset report as JSON")
    parser.add_argument("--joint-map", type=Path, help="write the derived control mapping as JSON")
    args = parser.parse_args()

    lock = load_lock()
    root = args.assets_root.resolve()
    verified, errors = verify_files(root, lock)
    report = {"schema_version": 1,
              "units": {"xyz": "m", "rpy": "rad", "mass": "kg", "revolute_position": "rad",
                        "revolute_velocity": "rad/s", "revolute_effort": "N m"},
              "verified_files": len(verified), "errors": errors, "simulation_run": False}
    if not errors:
        try:
            models = {key: read_model(root, item, verified) for key, item in lock["models"].items()}
            mesh_paths = {
                shape["mesh_path"]
                for model in models.values()
                for link in model["links"].values()
                for kind in ("visual", "collision")
                for shape in link[kind]
                if shape["type"] == "mesh"
            }
            report.update(models=models, body_comparison=body_differences(models["g1_body"], models["g1_revo2"]),
                          g1_reference_usd=verify_reference_usd(root, lock, verified), verified_mesh_paths=len(mesh_paths))
            mapping = joint_mapping(models, lock)
            report["wrist_mounts"] = mapping["wrist_mounts"]
            write_json(args.joint_map, mapping)
        except (KeyError, ValueError, OSError, ET.ParseError) as exc:
            errors.append(str(exc))
    report["status"] = "static_inspection_complete" if not errors else "static_inspection_failed"
    write_json(args.report, report)

    print(f"{report['status']}: {len(verified)} pinned files checked, {len(errors)} errors")
    if "verified_mesh_paths" in report:
        print(f"URDF mesh references: {report['verified_mesh_paths']} distinct pinned paths")
    for name, model in report.get("models", {}).items():
        counts = model["joint_counts"]
        print(f"{name}: {model['link_count']} links, {counts['driven']} driven, {counts['mimic']} mimic, "
              f"{counts['zero_travel']} zero-travel, {counts['fixed']} fixed, "
              f"{len(model['mimic_limit_issues'])} mimic limit issues")
    for error in errors:
        print(error)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
