import argparse

from config import TRAIN_DATA_PATH
from logistic_regression import train_model


def main():
    parser = argparse.ArgumentParser(description="Train the Hogwarts house classifier.")
    parser.add_argument("dataset", nargs="?", default=TRAIN_DATA_PATH)
    parser.add_argument("--model", default="weights.json")
    parser.add_argument("--epochs", type=int, default=3000)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train_model(args.dataset, args.model, epochs=args.epochs)
    print(f"Model saved to {args.model}")


if __name__ == "__main__":
    main()
