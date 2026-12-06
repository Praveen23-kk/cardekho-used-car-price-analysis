"""Command line entry point for the CarDekho analysis."""
import argparse

from . import data, diagnostics, insights, model, plots, report

STAGES = {
    "data": data.main,
    "insights": insights.main,
    "model": model.main,
    "plots": lambda: (plots.main(), diagnostics.main()),
    "report": report.main,
}


def main():
    parser = argparse.ArgumentParser(prog="python -m cardekho")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run one stage or the full pipeline")
    run.add_argument("stage", nargs="?", choices=[*STAGES, "all"], default="all")
    args = parser.parse_args()
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    for stage in stages:
        print(f"==> {stage}", flush=True)
        STAGES[stage]()


if __name__ == "__main__":
    main()
