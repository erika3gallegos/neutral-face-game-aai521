"""Train a model using the shared command-line entry point."""
import argparse
import importlib.util
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["baseline", "improved"])
    args, rest = parser.parse_known_args()
    if args.model == "baseline":
        from src.models.train_baseline import main as run
    else:
        if importlib.util.find_spec("src.models.train_improved") is None:
            sys.exit("CNN training code not included; see docs/cnn_handoff.md.")
        from src.models.train_improved import main as run
    run(rest)


if __name__ == "__main__":
    main()
