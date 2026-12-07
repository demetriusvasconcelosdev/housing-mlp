import argparse
from pathlib import Path
from analysis.workflow import evaluate
from analysis.datasets import load
from analysis.model import fit_and_predict
from analysis.report import write_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?")
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    evaluate(
        args.csv, args.output, load=load, train=fit_and_predict, report=write_report
    )
