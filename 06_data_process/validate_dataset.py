"""Validate all raw TEAM-03 episodes in a directory and write a report.

Exit code is non-zero if any episode is invalid.  Errors are never skipped.
"""
import argparse
import json
from pathlib import Path

from dataset.io import discover_episodes, write_json
from dataset.validator import validate_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Directory of raw episodes")
    parser.add_argument("--output", type=Path, required=True, help="Validation JSON path")
    parser.add_argument("--no-verify-images", action="store_true")
    parser.add_argument("--hash-images", action="store_true")
    args = parser.parse_args()
    episodes = discover_episodes(args.input)
    reports = []
    for episode in episodes:
        report = validate_episode(
            episode,
            verify_images=not args.no_verify_images,
            hash_images=args.hash_images,
        )
        reports.append(report.to_dict())
        status = "OK" if report.valid else "INVALID"
        print(f"[{status}] {episode}: {len(report.errors)} errors, {len(report.warnings)} warnings")
        for error in report.errors:
            print(f"  error: {error}")
    payload = {
        "schema_version": "validation-summary-1.0",
        "input": str(args.input.resolve()),
        "episodes": len(reports),
        "valid": sum(item["valid"] for item in reports),
        "invalid": sum(not item["valid"] for item in reports),
        "reports": reports,
    }
    write_json(args.output, payload)
    print(json.dumps({"episodes": payload["episodes"], "valid": payload["valid"],
                      "invalid": payload["invalid"], "output": str(args.output)}))
    return 0 if payload["invalid"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
