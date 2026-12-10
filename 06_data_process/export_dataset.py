"""Export processed episodes to a model-agnostic, versioned dataset.

This is the TEAM-06.3 boundary.  The exporter requires semantic ``actions``;
it refuses to export ``actuator_ctrl`` as a model action.
"""
import argparse
import json
from pathlib import Path

from dataset.contract import load_model_contract
from dataset.export import MissingSemanticActions, export_from_root
from dataset.io import write_json
from dataset.split import (
    assert_no_leakage, load_split, split_processed, write_split,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True,
                        help="Processed episode root (report.json + transitions.npz)")
    parser.add_argument("--split", type=Path,
                        help="Existing split JSON; if omitted, a deterministic split is created")
    parser.add_argument("--contract", type=Path,
                        default=Path(__file__).resolve().parent / "configs/round_table_contract.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-copy-images", action="store_true")
    parser.add_argument("--link-images", action="store_true",
                        help="Hardlink source frames into the dataset when possible")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    args = parser.parse_args()

    contract = load_model_contract(args.contract)
    if args.split:
        split = load_split(args.split)
    else:
        split = split_processed(args.episodes, seed=args.seed,
                                train=args.train, val=args.val, test=args.test)
        write_split(args.output.parent / f"{args.output.name}_split.json", split)
    assert_no_leakage(split)
    try:
        dataset = export_from_root(
            args.episodes, args.output, contract, split,
            copy_images=not args.no_copy_images,
            link_images=args.link_images,
        )
    except MissingSemanticActions as exc:
        print(f"EXPORT BLOCKED: {exc}")
        return 1
    write_json(args.output / "export_summary.json", {
        "contract": contract.name,
        "episodes": len(dataset["episodes"]),
        "split_counts": dataset["split"]["counts"],
        "vla_training_dataset": dataset["vla_training_dataset"],
    })
    print(json.dumps({
        "output": str(args.output),
        "contract": contract.name,
        "episodes": len(dataset["episodes"]),
        "split_counts": dataset["split"]["counts"],
        "vla_training_dataset": dataset["vla_training_dataset"],
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
