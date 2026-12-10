"""TEAM-06: validate one raw episode and export non-privileged transitions.

Usage:
    python 06_data_process/process_episode.py \
        --input out/team03/episode_001 --output out/team06/episode_001 \
        --copy-images
"""
import argparse
import json
from pathlib import Path

from dataset.processor import process_episode  # re-exported for existing tests/imports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Raw episode directory")
    parser.add_argument("--output", type=Path, required=True, help="New processed directory")
    parser.add_argument("--copy-images", action="store_true",
                        help="Copy RGB frames into the processed directory instead of referencing the source")
    parser.add_argument("--no-verify-images", action="store_true",
                        help="Only check image existence, do not decode PNGs")
    parser.add_argument("--hash-images", action="store_true",
                        help="Include per-image SHA-256 values in the report (slower)")
    args = parser.parse_args()
    report = process_episode(
        args.input, args.output,
        verify_images=not args.no_verify_images,
        copy_images=args.copy_images,
        hash_images=args.hash_images,
    )
    print(json.dumps({
        "samples": report["samples"],
        "duration_seconds": report["duration_seconds"],
        "vla_training_dataset": report["vla_training_dataset"],
        "excluded_privileged_fields": report["excluded_privileged_fields"],
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
