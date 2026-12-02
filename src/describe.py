import argparse

import numpy as np

from utils import load_csv


def describe(path):
    header, rows = load_csv(path)
    print(f"Rows: {len(rows)}")
    for column, name in enumerate(header):
        values = []
        for row in rows:
            try:
                value = float(row[column])
            except ValueError:
                continue
            if np.isfinite(value):
                values.append(value)
        if values:
            values = np.asarray(values)
            print(
                f"{name}: count={len(values)}, mean={values.mean():.3f}, "
                f"std={values.std():.3f}, min={values.min():.3f}, "
                f"max={values.max():.3f}"
            )


def main():
    parser = argparse.ArgumentParser(description="Summarize a CSV dataset.")
    parser.add_argument("dataset")
    args = parser.parse_args()
    describe(args.dataset)


if __name__ == "__main__":
    main()
