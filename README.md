<<<<<<< HEAD
# DL-LAB1

This project organizes the code from the supplied `AIMLlab3(1).ipynb` Colab
notebook into reusable Python modules.

## What the original notebook does

- Loads the Titanic dataset from the supplied CSV URL.
- Explores rows, shape, columns, data types, and descriptive statistics.
- Identifies missing values and duplicate rows.
- Demonstrates mean, median, and mode imputation.
- Demonstrates one-hot encoding and label encoding.
- Demonstrates Min-Max scaling and StandardScaler.

## Project structure

```text
DL-LAB1/
├── configs/
│   └── lab1.yaml
├── models/
│   ├── .gitkeep
│   └── metadata.json
├── notebooks/
│   └── lab1_exploration.ipynb
├── results/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── activations.py
│   ├── data.py
│   ├── evaluate.py
│   ├── model.py
│   ├── train.py
│   └── utils.py
├── tests/
│   └── .gitkeep
├── venv/                 # Create locally; do not commit
├── .gitignore
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Setup

### Windows

```bash
python -m venv venv
venv\\Scripts\\activate
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run

From the `DL-LAB1` project root:

```bash
python -m src.train
```

The script downloads the Titanic CSV from the URL used in the notebook and
runs the exploration and preprocessing demonstrations.

## Important scope note

The supplied notebook is a data-preprocessing practical. It does not contain
neural-network activation functions, a model architecture, or model training.
Therefore, `activations.py` and `model.py` are included as empty documented
placeholders to match the requested directory structure. `train.py` runs the
existing preprocessing workflow; it does not pretend to train a model.
=======
# DL-lab
>>>>>>> e524cea8bc00392d775271119fe51d2cf0b10bc0
