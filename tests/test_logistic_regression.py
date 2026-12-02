import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from logistic_regression import accuracy, predict_file, train_model
from utils import load_csv


class LogisticRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)
        self.training_path = self.directory / "training.csv"
        self.test_path = self.directory / "test.csv"
        self.model_path = self.directory / "weights.json"
        self.output_path = self.directory / "houses.csv"

        with self.training_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                ["Index", "Hogwarts House", "First Name", "Arithmancy", "Astronomy"]
            )
            writer.writerows(
                [
                    [0, "Gryffindor", "A, B", 0, 1],
                    [1, "Gryffindor", "C", 1, 2],
                    [2, "Slytherin", "D", 9, 8],
                    [3, "Slytherin", "E", 10, 9],
                ]
            )
        with self.test_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                ["Index", "Hogwarts House", "First Name", "Arithmancy", "Astronomy"]
            )
            writer.writerows([[4, "", "F", "", 1], [5, "", "G", 10, ""]])

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_load_csv_handles_quoted_commas(self):
        header, rows = load_csv(self.training_path)
        self.assertEqual(header[2], "First Name")
        self.assertEqual(rows[0][2], "A, B")

    def test_train_predict_and_accuracy(self):
        train_model(self.training_path, self.model_path, epochs=1000)
        predictions = predict_file(
            self.test_path, self.model_path, self.output_path
        )

        self.assertEqual(predictions, ["Gryffindor", "Slytherin"])
        self.assertEqual(accuracy(self.training_path, self.model_path), 1.0)
        with self.output_path.open(newline="", encoding="utf-8") as file:
            output = list(csv.reader(file))
        self.assertEqual(output[0], ["Index", "Hogwarts House"])
        self.assertEqual(output[1], ["4", "Gryffindor"])


if __name__ == "__main__":
    unittest.main()
