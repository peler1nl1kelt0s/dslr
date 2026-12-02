import argparse

from config import TEST_DATA_PATH
from logistic_regression import predict_file


def main():
    parser = argparse.ArgumentParser(description="Predict Hogwarts houses.")
    parser.add_argument("dataset", nargs="?", default=TEST_DATA_PATH)
    parser.add_argument("--model", default="weights.json")
    parser.add_argument("--output", default="houses.csv")
    args = parser.parse_args()
    predictions = predict_file(args.dataset, args.model, args.output)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
