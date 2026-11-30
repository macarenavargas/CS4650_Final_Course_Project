"""Run a pipeline stage without importing or loading a model until requested."""
import argparse
import os
import runpy
import sys

COMMANDS = {
    "prepare-data": "prepare_data", "embed": "embed", "embed-query": "embed_query",
    "analyze": "analyze", "sweep": "sweep", "analyze-sweep": "analyze_sweep",
    "followup": "followup", "intervene": "intervene", "analyze-followup": "analyze_followup",
    "analyze-paper": "paper_analysis", "analyze-geometry": "geometry", "report": "report",
}


def main():
    parser = argparse.ArgumentParser(description="Two-model modality-gap study. Analysis reads cached embeddings; prepare-data downloads data; embed/embed-query/sweep/followup load models.")
    parser.add_argument("command", choices=COMMANDS, nargs="?")
    parser.add_argument("--dataset", choices=["coco", "flickr"], default=os.environ.get("GAP_DATA", "coco"))
    args, rest = parser.parse_known_args()
    if args.command is None:
        parser.print_help()
        return
    os.environ["GAP_DATA"] = args.dataset
    sys.argv = [f"modality-gap {args.command}", *rest]
    runpy.run_module(f"modality_gap.{COMMANDS[args.command]}", run_name="__main__")


if __name__ == "__main__":
    main()
