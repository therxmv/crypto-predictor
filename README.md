# Time Series Forecasting with Kohonen SOM

A minimal implementation of time series forecasting using 3-week pattern clustering with Kohonen Self-Organizing Maps.

## Overview

This system predicts future price movements by:
1. Breaking historical data into 21-day (3-week) fragments
2. Normalizing each fragment
3. Training a Kohonen SOM (6x5 grid = 30 clusters)
4. Matching the last 14 days to find similar patterns
5. Using the cluster's continuation to predict the next 7 days

## Requirements

- Python 3.8+
- Dependencies listed in `requirements.txt`

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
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
...
```

**Recommended data size:** At least 500-700 days (1-2 years) for good pattern recognition.

## Usage

```bash
python main.py
```

The program will:
1. Load data from `data.csv`
2. Create and normalize 21-day fragments (shifted by 7 days)
3. Train the Kohonen SOM
4. Display SOM cluster matrix (text visualization)
5. Generate prediction for the last 7 days
6. Display evaluation metrics (RMSE, MAE)
7. Save prediction visualization to `results/prediction_result.png`

## Configuration

You can modify parameters in `main.py`:

```python
FRAGMENT_SIZE = 21  # Days per fragment (3 weeks)
SHIFT_SIZE = 7      # Overlap shift (1 week)
SOM_X = 6           # SOM grid width
SOM_Y = 5           # SOM grid height (6x5 = 30 neurons)
PREFIX_DAYS = 14    # Days used for pattern matching
```

## Output

### Console Output
- Data loading statistics
- Fragment creation summary
- SOM training progress
- **SOM Cluster Matrix** - Text visualization showing how fragments are distributed across neurons
- Prediction metrics (RMSE, MAE)

Example SOM matrix output:
```
SOM Cluster Matrix (fragment counts per neuron):
============================================================
       C 0  C 1  C 2  C 3  C 4
     ------------------------------
R 0 |   12   8    5    3    .
R 1 |    7   15   10   6    2
R 2 |    4   11   13   9    1
R 3 |    .    3    8   14   11
R 4 |    2    .    4    7   16
R 5 |    5    1    .    2   18
============================================================

SOM Cluster Statistics:
  Total fragments: 210
  Active neurons: 28/30
  Empty neurons: 2

Fragments per cluster:
  Max: 18
  Min: 1
  Avg: 7.50
```

### Generated Files
- `results/prediction_result.png` - Compares prediction with actual values

### Example Output

#### Prediction Results
Compares predicted vs actual prices:

![Prediction Results](results/prediction_result.png)

## How It Works

### 1. Data Preparation
- Loads CSV with price data
- Creates overlapping 21-day windows, shifted by 7 days
- Normalizes each fragment: `x_norm = (x - min) / (max - min)`

### 2. Clustering
- Trains a 6x5 Kohonen SOM on normalized fragments
- Each neuron learns a typical 21-day pattern
- Similar patterns cluster together

### 3. Prediction
- Takes the last 21 days as experimental pattern
- Uses first 14 days (prefix) to find the best matching cluster
- Extracts the cluster's last 7 days (postfix) as prediction
- Denormalizes back to original price scale

### 4. Evaluation
- Compares predicted 7 days with actual values
- Calculates RMSE and MAE
- Visualizes results

## Example Data Sources

You can use financial data from:
- **Cryptocurrencies**: Bitcoin, Ethereum (from coinmarketcap.com, cryptocompare.com)
- **Stocks**: Any stock ticker (from Yahoo Finance, Alpha Vantage)
- **Commodities**: Gold, oil, etc.
- **Forex**: Currency pairs

Example download (using yfinance):
```python
import yfinance as yf
data = yf.download('BTC-USD', start='2023-01-01', end='2024-12-31')
data.reset_index()[['Date', 'Close']].rename(columns={'Date': 'date', 'Close': 'close'}).to_csv('data.csv', index=False)
```

## Limitations

- Fixed parameters (no hyperparameter tuning)
- Simple Euclidean distance for matching
- No validation set (uses last fragment for testing)
- Best for datasets with recurring patterns

## Troubleshooting

**Error: "data.csv not found"**
- Create a `data.csv` file in the same directory as `main.py`
- Ensure it has the required columns: `date` and `close`

**Error: "CSV must have 'close' column"**
- Check your CSV format
- Ensure the closing price column is named `close` (case-sensitive)

**Poor prediction accuracy**
- Try adjusting `SOM_X` and `SOM_Y` (more neurons = more clusters)
- Increase training iterations in `train_som()`
- Ensure you have enough data (500+ days recommended)
- Try different `PREFIX_DAYS` values (10-16 days)

## Project Structure

```
.
├── main.py                      # Main implementation
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── data.csv                     # Your input data (not included)
└── results/                     # Generated outputs
    └── prediction_result.png
```

## License

This is an educational project for learning purposes.
