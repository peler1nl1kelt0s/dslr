# DSLR — Logistic Regression

Train a multiclass logistic-regression classifier to predict Hogwarts houses
from the numeric course scores in the supplied datasets.

## Setup and usage

```sh
make setup
make describe
make train
make predict
make precision
```

`make train` saves the model to `weights.json`. `make predict` reads
`datasets/dataset_test.csv` and writes `houses.csv` with `Index` and
`Hogwarts House` columns. The prediction and training scripts accept an
optional input dataset; use `--model` to choose a model file and, for
predictions, `--output` to choose the result file. The precision command
reports accuracy for a labeled dataset (the training set by default, so the
default result is in-sample accuracy rather than a held-out evaluation).

Missing numeric scores are imputed using the training-set mean, and each
feature is standardized using training-set statistics before fitting.
