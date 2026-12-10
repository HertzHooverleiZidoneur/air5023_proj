"""Batch-process raw TEAM-03 episodes with the TEAM-06 validator/processor."""
import argparse
import json
from pathlib import Path
import traceback

from dataset.contract import EpisodeValidationError
from dataset.io import discover_episodes, write_json
from dataset.processor import process_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Directory of raw episodes")
    parser.add_argument("--output", type=Path, required=True, help="New processed root directory")
    parser.add_argument("--copy-images", action="store_true")
    parser.add_argument("--no-verify-images", action="store_true")
    parser.add_argument("--hash-images", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output exists; choose a new directory: {args.output}")
    args.output.mkdir(parents=True)
    records = []
    failures = 0
    for episode in discover_episodes(args.input):
        destination = args.output / episode.name
        try:
            report = process_episode(
                episode, destination,
                verify_images=not args.no_verify_images,
                copy_images=args.copy_images,
                hash_images=args.hash_images,
            )
            records.append({
                "source": str(episode.resolve()),
                "output": str(destination.resolve()),
                "valid": True,
                "samples": report["samples"],
                "success": report["result"]["success"],
                "warnings": report["warnings"],
            })
            print(f"[OK] {episode.name}: {report['samples']} samples")
        except EpisodeValidationError as exc:
            failures += 1
            records.append({
                "source": str(episode.resolve()),
                "output": None,
                "valid": False,
                "errors": exc.errors,
            })
            print(f"[INVALID] {episode.name}: {len(exc.errors)} errors")
        except Exception as exc:  # keep processing other episodes for a complete report
            failures += 1
            records.append({
                "source": str(episode.resolve()),
                "output": None,
                "valid": False,
                "errors": [f"{type(exc).__name__}: {exc}"],
                "traceback": traceback.format_exc(),
            })
            print(f"[FAILED] {episode.name}: {exc}")
    write_json(args.output / "batch_report.json", {
        "schema_version": "batch-process-1.0",
        "input": str(args.input.resolve()),
        "episodes": len(records),
        "processed": sum(record["valid"] for record in records),
        "failed": failures,
        "records": records,
    })
    print(json.dumps({"episodes": len(records), "failed": failures,
                      "output": str(args.output)}))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
