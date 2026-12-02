"""Summarize processed episodes for dataset-level statistics/provenance."""
import argparse
import json
from pathlib import Path

from dataset.statistics import summarize_processed, write_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Processed episode directory")
    parser.add_argument("--output", type=Path, required=True, help="Summary JSON path")
    args = parser.parse_args()
    summary = summarize_processed(args.input)
    write_summary(args.output, summary)
    print(json.dumps({"totals": summary["totals"], "quality": summary["quality"],
                      "output": str(args.output)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
