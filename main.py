import pandas as pd
import numpy as np
from minisom import MiniSom
import matplotlib.pyplot as plt
from pathlib import Path

class TimeSeriesForecaster:
    def __init__(self, csv_path, fragment_size=21, shift_size=7, som_x=6, som_y=5):
        self.csv_path = csv_path
        self.fragment_size = fragment_size
        self.shift_size = shift_size
        self.som_x = som_x
        self.som_y = som_y

        self.data = None
        self.fragments = []
        self.normalized_fragments = []
        self.fragment_params = []  # Store (min, max) for each fragment
        self.som = None

    def load_data(self):
        print(f"Loading data from {self.csv_path}...")
        self.data = pd.read_csv(self.csv_path)

        close_col = None
        for col in self.data.columns:
            if col.lower() == 'close':
                close_col = col
                break

        if close_col is None:
            raise ValueError(f"CSV must have 'close' column. Found columns: {list(self.data.columns)}")

        self.prices = self.data[close_col].values
        print(f"Loaded {len(self.prices)} price points")

    def create_fragments(self):
        print(f"Creating {self.fragment_size}-day fragments with {self.shift_size}-day shift...")

        self.fragments = []
        num_prices = len(self.prices)

        for i in range(0, num_prices - self.fragment_size + 1, self.shift_size):
            fragment = self.prices[i:i + self.fragment_size]
            self.fragments.append(fragment)

        print(f"Created {len(self.fragments)} fragments")

    def normalize_fragments(self):
        print("Normalizing fragments...")

        self.normalized_fragments = []
        self.fragment_params = []

        for fragment in self.fragments:
            x_min = fragment.min()
            x_max = fragment.max()

            if x_max - x_min == 0:
                normalized = np.zeros_like(fragment)
            else:
                normalized = (fragment - x_min) / (x_max - x_min)

            self.normalized_fragments.append(normalized)
            self.fragment_params.append((x_min, x_max))

        self.normalized_fragments = np.array(self.normalized_fragments)
        print(f"Normalized {len(self.normalized_fragments)} fragments")

    def visualize_fragments(self, num_samples=4):
        print(f"Visualizing {num_samples} sample fragments...")

        fig, axes = plt.subplots(2, num_samples, figsize=(15, 6))
        fig.suptitle('Original vs Normalized Fragments', fontsize=16)

        # Select random fragments to visualize
        indices = np.random.choice(len(self.fragments), num_samples, replace=False)

        for idx, fragment_idx in enumerate(indices):
            # Original fragment
            axes[0, idx].plot(self.fragments[fragment_idx])
            axes[0, idx].set_title(f'Original #{fragment_idx}')
            axes[0, idx].set_xlabel('Day')
            axes[0, idx].set_ylabel('Price')
            axes[0, idx].grid(True, alpha=0.3)

            # Normalized fragment
            axes[1, idx].plot(self.normalized_fragments[fragment_idx])
            axes[1, idx].set_title(f'Normalized #{fragment_idx}')
            axes[1, idx].set_xlabel('Day')
            axes[1, idx].set_ylabel('Normalized Value')
            axes[1, idx].set_ylim(-0.1, 1.1)
            axes[1, idx].grid(True, alpha=0.3)

        plt.tight_layout()

        # Create results directory if it doesn't exist
        results_dir = Path('results')
        results_dir.mkdir(exist_ok=True)

        output_path = results_dir / 'fragments_visualization.png'
        plt.savefig(output_path, dpi=150)
        print(f"Saved {output_path}")
        plt.show()

    def train_som(self, iterations=10000, learning_rate=0.5):
        print(f"Training SOM ({self.som_x}x{self.som_y} grid) for {iterations} iterations...")

        self.som = MiniSom(
            x=self.som_x,
            y=self.som_y,
            input_len=self.fragment_size,
            sigma=1.5,
            learning_rate=learning_rate,
            neighborhood_function='gaussian'
        )

        self.som.random_weights_init(self.normalized_fragments)

        self.som.train_random(self.normalized_fragments, iterations)

        print("SOM training completed")

        self._show_cluster_distribution()

    def _show_cluster_distribution(self):
        cluster_counts = {}

        for fragment in self.normalized_fragments:
            winner = self.som.winner(fragment)
            cluster_counts[winner] = cluster_counts.get(winner, 0) + 1

        print(f"\nCluster distribution:")
        print(f"  Active clusters: {len(cluster_counts)} / {self.som_x * self.som_y}")
        print(f"  Avg fragments per active cluster: {len(self.normalized_fragments) / len(cluster_counts):.1f}")

    def predict(self, prefix_days=14):
        postfix_days = self.fragment_size - prefix_days
        print(f"\nGenerating prediction using {prefix_days}-day prefix...")

        experimental_fragment = self.fragments[-1]
        experimental_normalized = self.normalized_fragments[-1]
        experimental_params = self.fragment_params[-1]

        exp_prefix = experimental_normalized[:prefix_days]
        exp_postfix_actual = experimental_normalized[prefix_days:]

        weights = np.array([self.som.get_weights()[i, j]
                           for i in range(self.som_x)
                           for j in range(self.som_y)])

        weight_prefixes = weights[:, :prefix_days]
        distances = np.linalg.norm(weight_prefixes - exp_prefix, axis=1)

        best_match_idx = np.argmin(distances)
        best_weight = weights[best_match_idx]

        print(f"  Best matching cluster: #{best_match_idx}")
        print(f"  Distance: {distances[best_match_idx]:.4f}")

        prediction_normalized = best_weight[prefix_days:]

        x_min, x_max = experimental_params
        prediction = prediction_normalized * (x_max - x_min) + x_min

        actual = exp_postfix_actual * (x_max - x_min) + x_min

        return prediction, actual, experimental_fragment

    def evaluate_and_visualize(self, prediction, actual, experimental_pattern):
        prefix_days = self.fragment_size - len(prediction)

        rmse = np.sqrt(np.mean((prediction - actual) ** 2))
        mae = np.mean(np.abs(prediction - actual))

        print(f"\nPrediction Results:")
        print(f"  RMSE (Середньоквадратична похибка): {rmse:.4f}")
        print(f"  MAE (Середня абсолютна похибка): {mae:.4f}")

        fig, ax = plt.subplots(figsize=(12, 6))

        days = np.arange(self.fragment_size)
        prefix_days_range = np.arange(prefix_days)
        postfix_days_range = np.arange(prefix_days, self.fragment_size)

        ax.plot(prefix_days_range, experimental_pattern[:prefix_days],
                'b-', linewidth=2, label='Prefix (Known)', marker='o')

        ax.plot(postfix_days_range, experimental_pattern[prefix_days:],
                'g-', linewidth=2, label='Actual (Ground Truth)', marker='s')

        ax.plot(postfix_days_range, prediction,
                'r--', linewidth=2, label='Prediction', marker='^')

        ax.axvline(x=prefix_days - 0.5, color='gray', linestyle=':', linewidth=1.5)

        ax.set_xlabel('Day', fontsize=12)
        ax.set_ylabel('Price', fontsize=12)
        ax.set_title(f'Time Series Prediction\nRMSE (Середньоквадратична похибка): {rmse:.4f}, MAE (Середня абсолютна похибка): {mae:.4f}',
                    fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        # Create results directory if it doesn't exist
        results_dir = Path('results')
        results_dir.mkdir(exist_ok=True)

        output_path = results_dir / 'prediction_result.png'
        plt.savefig(output_path, dpi=150)
        print(f"\nSaved {output_path}")
        plt.show()

        return rmse, mae


def main():
    print("=" * 60)
    print("Time Series Forecasting with Kohonen SOM")
    print("=" * 60)

    CSV_PATH = 'data.csv'
    FRAGMENT_SIZE = 21  # 3 weeks
    SHIFT_SIZE = 7      # 1 week
    SOM_X = 6           # Grid width
    SOM_Y = 5           # Grid height
    PREFIX_DAYS = 14    # Days for matching

    if not Path(CSV_PATH).exists():
        print(f"\nERROR: {CSV_PATH} not found!")
        print("Please provide a CSV file with columns: date, close")
        print("Example format:")
        print("  date,close")
        print("  2023-01-01,100.50")
        print("  2023-01-02,101.25")
        return

    forecaster = TimeSeriesForecaster(
        csv_path=CSV_PATH,
        fragment_size=FRAGMENT_SIZE,
        shift_size=SHIFT_SIZE,
        som_x=SOM_X,
        som_y=SOM_Y
    )

    print("\n" + "=" * 60)
    print("Part 1: Data Preparation & Normalization")
    print("=" * 60)

    forecaster.load_data()
    forecaster.create_fragments()
    forecaster.normalize_fragments()
    forecaster.visualize_fragments(num_samples=4)

    print("\n" + "=" * 60)
    print("Part 2: Clustering & Forecasting")
    print("=" * 60)

    forecaster.train_som(iterations=10000)
    prediction, actual, experimental_pattern = forecaster.predict(prefix_days=PREFIX_DAYS)
    rmse, mae = forecaster.evaluate_and_visualize(prediction, actual, experimental_pattern)

    print("\n" + "=" * 60)
    print("Forecasting Complete!")
    print("=" * 60)
    print(f"Final RMSE (Середньоквадратична похибка): {rmse:.4f}")
    print(f"Final MAE (Середня абсолютна похибка): {mae:.4f}")


if __name__ == "__main__":
    main()
