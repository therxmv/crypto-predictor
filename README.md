# Crypto Predictor with Kohonen SOM

This system predicts future price movements by:
1. Breaking historical data into 21-day (3-week) fragments
2. Normalizing each fragment

## Usage

```bash
python3 -m venv path/to/venv
source path/to/venv/bin/activate
pip install -r requirements.txt
python prepare_data.py
```

## Data Format

Prepare a CSV file named `data.csv` with the following required columns:
- `date`: Date column (any format)
- `close`: Closing price (numeric)

Example:
```csv
date,close
2023-01-01,45000.50
2023-01-02,45250.75
2023-01-03,44800.25
```