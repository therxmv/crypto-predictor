# Crypto Predictor with Kohonen SOM

This system predicts future price movements by:
1. Breaking historical data into 21-day fragments (14-day prefix + 7-day postfix)
2. Normalizing each fragment
3. Training a Self-Organizing Map (SOM) to cluster similar patterns
4. Predicting the next 7 days based on the closest matching cluster

## Usage

```bash
python3 -m venv path/to/venv
source path/to/venv/bin/activate
pip install -r requirements.txt

# Step 1: Prepare and visualize data
python prepare_data.py

# Step 2: Train model and make predictions
python predict_data.py
```

## Data Format

Your CSV file must have the following columns:
- `date`: Date column (any format that pandas can parse)
- `close`: Closing price (numeric)

Example:
```csv
date,close
2023-01-01,45000.50
2023-01-02,45250.75
2023-01-03,44800.25
```

## Model Parameters

Default SOM parameters (can be changed in `predict_data.py`):
- SOM size: 8x7 neurons (56 total)
- Training iterations: 10,000
- Sigma: 1.5 (neighborhood radius)
- Learning rate: 0.5

## Output

The system generates three visualizations in `results/`:
1. `data_preparation.png`: Shows the original data, fragments, and normalized fragments
2. `prediction.png`: Displays the 14-day prefix, actual 7-day postfix, and predicted 7-day values
3. `fragment_comparison.png`: Compares the experimental fragment with the weight vector from the best matching cluster

## Metrics

- **Середня похибка**: Average absolute error in dollars
- **Середня відсоткова похибка**: Average percentage error relative to actual price