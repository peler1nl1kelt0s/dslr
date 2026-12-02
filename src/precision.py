import argparse

from config import TRAIN_DATA_PATH
from logistic_regression import accuracy


def main():
    parser = argparse.ArgumentParser(description="Measure classifier accuracy.")
    parser.add_argument("dataset", nargs="?", default=TRAIN_DATA_PATH)
    parser.add_argument("--model", default="weights.json")
    args = parser.parse_args()
    print(f"Accuracy on {args.dataset}: {accuracy(args.dataset, args.model):.2%}")


if __name__ == "__main__":
    main()
