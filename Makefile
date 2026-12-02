
PYTHON = python3
VENV = env
VENV_PYTHON = $(VENV)/bin/python
REQUIREMENTS = requirements.txt

.PHONY: setup install train predict precision clean help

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
	@echo ">>> Training model..."
	cd src && ../$(VENV_PYTHON) describe.py


clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

fclean: clean
	rm -rf env

help:
	@echo "make setup     - Setup environment"
	@echo "make clean     - Clean cache"
	@echo "make fclean     - Clean all cache"