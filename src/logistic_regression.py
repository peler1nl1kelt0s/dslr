import csv
import json
from pathlib import Path

import numpy as np

from utils import load_csv

LABEL_COLUMN = "Hogwarts House"


def _numeric_features(header, rows):
    excluded = {LABEL_COLUMN, "Index", "First Name", "Last Name", "Birthday", "Best Hand"}
    features = []
    for column, name in enumerate(header):
        if name in excluded:
            continue
        if any(_number(row[column]) is not None for row in rows):
            features.append((name, column))
    if not features:
        raise ValueError("No numeric features found in the dataset")
    return features


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _feature_matrix(header, rows, feature_names, means):
    positions = {name: index for index, name in enumerate(header)}
    missing = [name for name in feature_names if name not in positions]
    if missing:
        raise ValueError(f"Dataset is missing model features: {', '.join(missing)}")

    values = np.empty((len(rows), len(feature_names)), dtype=float)
    for row_index, row in enumerate(rows):
        for feature_index, name in enumerate(feature_names):
            number = _number(row[positions[name]])
            values[row_index, feature_index] = (
                means[feature_index] if number is None else number
            )
    return values


def train_model(dataset_path, model_path, epochs=3000, learning_rate=0.1):
    header, rows = load_csv(dataset_path)
    if LABEL_COLUMN not in header:
        raise ValueError(f"Dataset must contain a {LABEL_COLUMN!r} column")
    if not rows:
        raise ValueError("Dataset contains no observations")

    label_index = header.index(LABEL_COLUMN)
    classes = sorted({row[label_index] for row in rows if row[label_index]})
    if len(classes) < 2:
        raise ValueError("Training requires at least two labeled classes")
    if any(not row[label_index] for row in rows):
        raise ValueError("Training dataset contains unlabeled observations")

    features = _numeric_features(header, rows)
    feature_names = [name for name, _ in features]
    raw_values = np.empty((len(rows), len(features)), dtype=float)
    for row_index, row in enumerate(rows):
        for feature_index, (_, column) in enumerate(features):
            number = _number(row[column])
            raw_values[row_index, feature_index] = np.nan if number is None else number

    means = np.nanmean(raw_values, axis=0)
    if not np.all(np.isfinite(means)):
        raise ValueError("A numeric feature contains no usable values")
    raw_values = np.where(np.isnan(raw_values), means, raw_values)
    scales = raw_values.std(axis=0)
    scales[scales == 0] = 1.0
    values = (raw_values - means) / scales
    values = np.column_stack((np.ones(len(values)), values))

    class_indexes = {label: index for index, label in enumerate(classes)}
    targets = np.zeros((len(rows), len(classes)), dtype=float)
    for row_index, row in enumerate(rows):
        targets[row_index, class_indexes[row[label_index]]] = 1.0

    weights = np.zeros((values.shape[1], len(classes)), dtype=float)
    for _ in range(epochs):
        scores = values @ weights
        scores -= scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        gradient = values.T @ (probabilities - targets) / len(values)
        gradient[1:] += 0.001 * weights[1:]
        weights -= learning_rate * gradient

    model = {
        "classes": classes,
        "features": feature_names,
        "means": means.tolist(),
        "scales": scales.tolist(),
        "weights": weights.tolist(),
    }
    Path(model_path).write_text(json.dumps(model), encoding="utf-8")
    return model


def predict_rows(header, rows, model):
    values = _feature_matrix(header, rows, model["features"], model["means"])
    values = (values - np.asarray(model["means"])) / np.asarray(model["scales"])
    values = np.column_stack((np.ones(len(values)), values))
    weights = np.asarray(model["weights"])
    scores = values @ weights
    return [model["classes"][index] for index in scores.argmax(axis=1)]


def predict_file(dataset_path, model_path, output_path):
    header, rows = load_csv(dataset_path)
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    predictions = predict_rows(header, rows, model)

    index_column = header.index("Index") if "Index" in header else None
    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Index", LABEL_COLUMN])
        for row, prediction in zip(rows, predictions):
            writer.writerow(
                [row[index_column] if index_column is not None else "", prediction]
            )
    return predictions


def accuracy(dataset_path, model_path):
    header, rows = load_csv(dataset_path)
    if LABEL_COLUMN not in header:
        raise ValueError(f"Dataset must contain a {LABEL_COLUMN!r} column")
    label_index = header.index(LABEL_COLUMN)
    labeled_rows = [row for row in rows if row[label_index]]
    if not labeled_rows:
        raise ValueError("Dataset contains no labeled observations")
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    predictions = predict_rows(header, labeled_rows, model)
    correct = sum(
        prediction == row[label_index]
        for prediction, row in zip(predictions, labeled_rows)
    )
    return correct / len(labeled_rows)
