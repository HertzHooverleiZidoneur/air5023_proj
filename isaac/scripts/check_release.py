#!/usr/bin/env python3
"""Check the versioned tree without external downloads or a simulator."""
import json
import os
from pathlib import Path
import re
import subprocess

root = Path(__file__).resolve().parents[1]
paths = [root / p for p in subprocess.check_output(
    ["git", "ls-files", "-z"], cwd=root, text=True).split("\0") if p]
assert paths, "No staged or tracked files"
for p in paths:
    assert not p.is_symlink() and p.stat().st_size < 10_000_000, p
    assert p.relative_to(root).parts[0] not in {"runtime", "out", ".cache"}, p
    if p.suffix == ".py":
        compile(p.read_bytes(), str(p), "exec")
    elif p.suffix == ".sh":
        subprocess.run(["bash", "-n", str(p)], check=True)
    elif p.suffix == ".json":
        json.loads(p.read_text())
    elif p.suffix == ".usda":
        for ref in re.findall(r"@([^@\n]+)@", p.read_text()):
            dest = Path(os.path.abspath(p.parent / ref))
            assert dest.is_relative_to(root), (p, ref)
            if not dest.is_relative_to(root / ".cache"):
                assert dest in paths, (p, ref)
a = json.loads((root / "results/fixed_scene_acceptance.json").read_text())
assert a["success"] is True and a["trial_count"] == 1
assert not a["left_external_contact_ticks"] and a["policy_inference_calls"] == 54
print(f"OK: {len(paths)} release files; syntax, USD references and reported result checked.")
