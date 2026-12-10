"""Create a deterministic episode-level train/validation/test split."""
import argparse
import json
from pathlib import Path

from dataset.split import (
    assert_no_leakage, split_from_root, split_processed, write_split,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--processed", action="store_true",
                        help="Input contains processed episodes (report.json) instead of raw episodes")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    args = parser.parse_args()
    splitter = split_processed if args.processed else split_from_root
    split = splitter(args.input, seed=args.seed, train=args.train, val=args.val, test=args.test)
    assert_no_leakage(split)
    write_split(args.output, split)
    print(json.dumps({"seed": split["seed"], "counts": split["counts"],
                      "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
