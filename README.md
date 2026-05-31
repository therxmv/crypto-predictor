# Crypto Predictor with Kohonen SOM

This system predicts future price movements by:
1. Breaking historical data into 21-day (3-week) fragments
2. Normalizing each fragment
3. Training a Kohonen SOM (10x9 grid = 30 clusters)
4. Matching the last 14 days to find similar patterns
5. Using the cluster's continuation to predict the next 7 days

## Usage

```bash
python3 -m venv path/to/venv
source path/to/venv/bin/activate
pip install -r requirements.txt
python main.py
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

## Configuration

You can modify parameters in `main.py`:

```python
FRAGMENT_SIZE = 21  # Days per fragment (3 weeks)
SHIFT_SIZE = 7      # Overlap shift (1 week)
SOM_X = 10          # SOM grid width
SOM_Y = 9           # SOM grid height (10x9 = 90 neurons)
PREFIX_DAYS = 14    # Days used for pattern matching
```

## Output

### Console Output
SOM matrix output:
```
SOM Cluster Matrix (fragment counts per neuron):
============================================================
       C 0  C 1  C 2  C 3  C 4  C 5  C 6  C 7  C 8
     ------------------------------------------------------
R 0 |    8    3    6    9   11    9    6    3    5
R 1 |    4    2    6   12    7    7    7    7    6
R 2 |    4    4    4    7    6    8    5    5    3
R 3 |    6    4    2    5    6    5    9    4    7
R 4 |    4    4    4    5    5    4    5    4    2
R 5 |    4    4    4    4    4    4    3    6    4
R 6 |    3    1    3    5    4    5    6    6    4
R 7 |    6    6    4    6    4    5    6    3    7
R 8 |    5    4    5    7    3    6    6    5    6
R 9 |    6    6    6    6    9    8    6    6    9
============================================================

SOM Cluster Statistics:
  Total fragments: 479
  Active neurons: 90/90
  Empty neurons: 0

Fragments per cluster:
  Max: 12
  Min: 1
  Avg: 5.32
```

### Prediction Results
Compares predicted vs actual prices:

![Prediction Results](results/prediction_result.png)
`results/prediction_result.png`