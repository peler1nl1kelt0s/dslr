
PYTHON = python3
VENV = env
VENV_PYTHON = $(VENV)/bin/python
REQUIREMENTS = requirements.txt

.PHONY: setup install describe train predict precision clean fclean help

setup:
	@if [ ! -d "$(VENV)" ]; then \
		echo ">>> Creating virtual environment..."; \
		$(PYTHON) -m venv $(VENV); \
	fi
	@echo ">>> Installing dependencies..."
	@$(VENV_PYTHON) -m pip install -r $(REQUIREMENTS)
	@echo ">>> Environment ready!"

install: setup

describe: 
	$(VENV_PYTHON) src/describe.py datasets/dataset_train.csv

train:
	$(VENV_PYTHON) src/logreg_train.py

predict:
	$(VENV_PYTHON) src/logreg_predict.py

precision:
	$(VENV_PYTHON) src/precision.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

fclean: clean
	rm -rf env

help:
	@echo "make setup     - Setup environment"
	@echo "make describe  - Summarize the training dataset"
	@echo "make train     - Train the logistic regression model"
	@echo "make predict   - Predict houses for the test dataset"
	@echo "make precision - Measure accuracy on labeled data"
	@echo "make clean     - Clean Python cache files"
	@echo "make fclean    - Remove cache files and virtual environment"