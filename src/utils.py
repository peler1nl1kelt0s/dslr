import csv


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError(f"CSV file is empty: {path}") from None
        rows = [row for row in reader if row]

    if any(len(row) != len(header) for row in rows):
        raise ValueError(f"CSV rows do not match the header in {path}")
    return header, rows
