import sys
def load_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip().split(",") for line in f if line.strip()]
    return lines[0], lines[1:]
