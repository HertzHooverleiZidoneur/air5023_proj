#!/usr/bin/env python3
"""Record the devices and installed distributions visible to a process."""

import argparse
import csv
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PYTHON_PROBE = """
import importlib.metadata as metadata
import json
import sys

packages = {}
for name in ('isaacsim', 'isaacsim-asset-isolated', 'isaaclab', 'isaaclab-newton', 'isaaclab-mimic',
             'newton', 'newton-usd-schemas', 'warp-lang', 'mujoco', 'mujoco-warp', 'torch',
             'urdf-usd-converter', 'mujoco-usd-converter', 'usd-exchange', 'nvidia-curobo', 'curobo'):
    try:
        packages[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        packages[name] = None

print(json.dumps({'executable': sys.executable, 'version': sys.version.split()[0],
                  'prefix': sys.prefix, 'packages': packages}))
"""


def run_probe(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}
    return {
        "exit_code": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def inspect_gpu():
    result = run_probe([
        "nvidia-smi",
        "--query-gpu=index,name,driver_version,memory.total,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    gpus = []
    if result.get("exit_code") == 0:
        for index, name, driver, memory, capability in csv.reader(
            result["stdout"].splitlines(), skipinitialspace=True
        ):
            gpus.append({
                "index": int(index),
                "name": name,
                "driver": driver,
                "memory_mib": int(memory) if memory.isdigit() else None,
                "compute_capability": capability,
            })
    return {
        "query": result,
        "gpus": gpus,
        "nvidia_devices": sorted(str(path) for path in Path("/dev").glob("nvidia*")),
        "render_devices": sorted(str(path) for path in Path("/dev/dri").glob("renderD*")),
    }


def inspect_python(executable):
    result = run_probe([executable, "-I", "-B", "-c", PYTHON_PROBE])
    if result.get("exit_code") == 0:
        return {"requested": executable, **json.loads(result["stdout"])}
    return {"requested": executable, **result}


def inspect_source(root):
    version_path = root / "VERSION"
    return {
        "root": str(root.resolve()),
        "exists": root.is_dir(),
        "version_file": version_path.read_text(encoding="utf-8").strip() if version_path.is_file() else None,
    }


def inspect_dist_info(directory):
    packages = {}
    for metadata_path in sorted(directory.glob("*.dist-info/METADATA")):
        headers = {}
        with metadata_path.open(encoding="utf-8") as metadata_file:
            for line in metadata_file:
                if not line.strip():
                    break
                key, _, value = line.partition(":")
                if key in ("Name", "Version"):
                    headers[key] = value.strip()
        if "Name" in headers and "Version" in headers:
            packages[headers["Name"]] = headers["Version"]
    return {"path": str(directory.resolve()), "exists": directory.is_dir(), "packages": packages}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", action="append", default=[], help="Additional Python executable")
    parser.add_argument("--source", type=Path, action="append", default=[], help="An Isaac Sim or Lab directory")
    parser.add_argument("--dist-info-dir", type=Path, action="append", default=[], help="Bundled distribution metadata")
    args = parser.parse_args()
    result = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.freedesktop_os_release().get("PRETTY_NAME"),
        "architecture": platform.machine(),
        "kernel": platform.release(),
        "libc": platform.libc_ver(),
        "logical_cpus": os.cpu_count(),
        "ram_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        "free_disk_bytes": shutil.disk_usage(Path.cwd()).free,
        "tools": {name: shutil.which(name) for name in ("uv", "git", "nvcc", "nvidia-smi")},
        "gpu": inspect_gpu(),
        "python": [inspect_python(executable) for executable in [sys.executable, *args.python]],
        "source_installs": [inspect_source(root) for root in args.source],
        "bundled_distributions": [inspect_dist_info(root) for root in args.dist_info_dir],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
