"""Import TEAM-03 round-table delivery episodes into canonical 06 episodes.

Source layout (2026-11-28 delivery under ``scenes/episodes``):
    motion.npz + trajectory.jsonl + metrics.json + two MP4s

This CLI leaves the delivery untouched and writes ``episode-1.0`` directories
with extracted head/wrist PNG frames, ready for ``process_dataset.py``.
"""
import argparse
import json
from pathlib import Path

from dataset.delivery import import_delivery_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("scenes/episodes"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scene", type=Path,
                        default=Path("scenes/round_table/generated/kitchen_round_table.xml"))
    parser.add_argument("--manifest", type=Path, default=Path("scenes/manifest.json"))
    parser.add_argument("--verification", type=Path,
                        default=Path("scenes/delivery_verification.json"))
    parser.add_argument("--limit", type=int, default=None,
                        help="Import only the first N episodes (for a smoke test)")
    parser.add_argument("--no-frames", action="store_true",
                        help="Import motion/action only; do not extract MP4 frames")
    args = parser.parse_args()
    summary = import_delivery_root(
        args.input, args.output, scene=args.scene,
        extract_frames=not args.no_frames, limit=args.limit,
        manifest_path=args.manifest if args.manifest.exists() else None,
        verification_path=args.verification if args.verification.exists() else None,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
