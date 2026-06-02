import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from minisom import MiniSom
from prepare_data import DataPreparator


class DataPredictor:
    def __init__(self, preparator, som_x=6, som_y=5, prefix_days=14, postfix_days=7):
        self.preparator = preparator
        self.som_x = som_x
        self.som_y = som_y
        self.prefix_days = prefix_days
        self.postfix_days = postfix_days

        self.som = None
        self.training_fragments = None
        self.experimental_pattern = None
        self.experimental_params = None
        self.prediction = None
        self.actual = None

    def prepare_training_data(self):
        self.training_fragments = self.preparator.normalized_fragments[:-1]

        self.experimental_pattern = self.preparator.normalized_fragments[-1]
        self.experimental_params = self.preparator.fragment_params[-1]

    def train_model(self, iterations=50000):
        print(f"\nTraining SOM ({self.som_x}x{self.som_y} = {self.som_x * self.som_y} neurons) for {iterations} iterations...")

        input_len = self.preparator.fragment_size

        self.som = MiniSom(
            x=self.som_x,
            y=self.som_y,
            input_len=input_len,
            sigma=1.5,
            learning_rate=0.5,
            random_seed=42
        )

        self.som.random_weights_init(self.training_fragments)

        self.som.train_random(self.training_fragments, iterations)

    def print_cluster_matrix(self):
        print("\nSOM Cluster Matrix:")
        print("=" * 90)

        cluster_counts = np.zeros((self.som_x, self.som_y), dtype=int)

        for fragment in self.training_fragments:
            winner = self.som.winner(fragment)
            cluster_counts[winner] += 1

        header = "    " + "".join([f"    {i}" for i in range(self.som_y)])
        print(header)
        print("  " + "-" * 80)

        for i in range(self.som_x):
            row = f"{i} |"
            for j in range(self.som_y):
                row += f"  {cluster_counts[i, j]:3d}"
            print(row)

        print("=" * 90)

        total_fragments = len(self.training_fragments)
        active_neurons = np.count_nonzero(cluster_counts)
        empty_neurons = (self.som_x * self.som_y) - active_neurons
        max_fragments = cluster_counts.max()
        min_fragments = cluster_counts[cluster_counts > 0].min() if active_neurons > 0 else 0
        avg_fragments = cluster_counts[cluster_counts > 0].mean() if active_neurons > 0 else 0

        print("\nSOM Cluster Statistics:")
        print(f"  Total fragments: {total_fragments}")
        print(f"  Active neurons: {active_neurons}/{self.som_x * self.som_y}")
        print(f"  Empty neurons: {empty_neurons}")
        print(f"\nFragments per cluster:")
        print(f"  Max: {max_fragments}")
        print(f"  Min: {min_fragments}")
        print(f"  Avg: {avg_fragments:.2f}")

        return cluster_counts

    def find_match(self):
        exp_prefix = self.experimental_pattern[:self.prefix_days]
        exp_postfix = self.experimental_pattern[self.prefix_days:]

        best_distance = float('inf')
        best_cluster = None
        best_position = None

        for i in range(self.som_x):
            for j in range(self.som_y):
                weight_vector = self.som.get_weights()[i, j]
                weight_prefix = weight_vector[:self.prefix_days]

                distance = np.linalg.norm(exp_prefix - weight_prefix)

                if distance < best_distance:
                    best_distance = distance
                    best_cluster = weight_vector
                    best_position = (i, j)

        print(f"\nClosest cluster found at position {best_position[0]} {best_position[1]}")
        print(f"Distance: {best_distance:.4f}")

        predicted_normalized = best_cluster[self.prefix_days:]

        return exp_prefix, exp_postfix, predicted_normalized, best_cluster, best_position

    def denormalize_prediction(self, predicted_normalized):
        x_min, x_max = self.experimental_params

        prediction = predicted_normalized * (x_max - x_min) + x_min

        return prediction

    def calculate_metrics(self, prediction, actual):
        rmse = np.sqrt(np.mean((prediction - actual) ** 2))

        mae = np.mean(np.abs(prediction - actual))

        mape = np.mean(np.abs((actual - prediction) / actual)) * 100

        print(f"\nRMSE: {rmse:.2f}")
        print(f"MAE: {mae:.2f}")
        print(f"MAPE: {mape:.2f}%")

        return rmse, mae, mape

    def plot_results(self, exp_prefix, exp_postfix, prediction, best_cluster, rmse, mae, mape):
        x_min, x_max = self.experimental_params
        exp_prefix_denorm = exp_prefix * (x_max - x_min) + x_min
        exp_postfix_denorm = exp_postfix * (x_max - x_min) + x_min
        best_cluster_denorm = best_cluster * (x_max - x_min) + x_min

        all_days = np.arange(self.prefix_days + self.postfix_days)
        prefix_days = np.arange(self.prefix_days)
        postfix_days = np.arange(self.prefix_days, self.prefix_days + self.postfix_days)

        results_dir = Path('results')
        results_dir.mkdir(exist_ok=True)

        fig1 = plt.figure(figsize=(14, 6))
        ax1 = fig1.add_subplot(111)

        ax1.plot(prefix_days, exp_prefix_denorm, 'black', linewidth=2, label='Префікс')
        ax1.plot(postfix_days, exp_postfix_denorm, 'blue', linewidth=2, label='Постфікс', alpha=0.7)
        ax1.plot(postfix_days, prediction, 'red', linestyle='dashed', linewidth=3, label='Прогноз')

        ax1.axvline(x=self.prefix_days - 0.5, color='gray', linestyle=':', linewidth=1.5, alpha=0.7)

        title = f'Prediction\nRMSE (Середньоквадратична похибка): {rmse:.4f}\nMAE (Середня абсолютна похибка): {mae:.4f}\nMAPE (Середня абсолютна відсоткова похибка): {mape:.2f}%'
        ax1.set_title(title, fontsize=12, fontweight='bold')
        ax1.set_xlabel('Day', fontsize=10)
        ax1.set_ylabel('Price', fontsize=10)
        ax1.legend(fontsize=10, loc='best')
        ax1.grid(True, alpha=0.4)
        ax1.set_xticks(np.arange(0, self.prefix_days + self.postfix_days, 1))

        plt.tight_layout()

        output_path1 = results_dir / 'prediction.png'
        plt.savefig(output_path1, dpi=150, bbox_inches='tight')
        print(f"\nSaved visualization: {output_path1}")

        fig2 = plt.figure(figsize=(14, 6))
        ax2 = fig2.add_subplot(111)

        exp_full = np.concatenate([exp_prefix_denorm, exp_postfix_denorm])

        ax2.plot(all_days, best_cluster_denorm, 'orange', linewidth=2, label='Closest Cluster')
        ax2.plot(all_days, exp_full, 'blue', linewidth=2.5, label='Last Fragment')

        ax2.set_title('Last Fragment vs Closest Cluster', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Day', fontsize=10)
        ax2.set_ylabel('Price', fontsize=10)
        ax2.legend(fontsize=10, loc='best')
        ax2.grid(True, alpha=0.4)
        ax2.set_xticks(np.arange(0, self.prefix_days + self.postfix_days, 1))

        plt.tight_layout()

        output_path2 = results_dir / 'fragment_comparison.png'
        plt.savefig(output_path2, dpi=150, bbox_inches='tight')
        print(f"Saved visualization: {output_path2}")

        plt.show()

    def predict(self):
        self.prepare_training_data()
        self.train_model()

        self.print_cluster_matrix()

        exp_prefix, exp_postfix, predicted_normalized, best_cluster, best_position = self.find_match()

        prediction = self.denormalize_prediction(predicted_normalized)

        x_min, x_max = self.experimental_params
        actual = exp_postfix * (x_max - x_min) + x_min

        rmse, mae, mape = self.calculate_metrics(prediction, actual)
        self.plot_results(exp_prefix, exp_postfix, prediction, best_cluster, rmse, mae, mape)

        return prediction, actual


def main():
    CSV_PATH = 'BTC-USD-14-23.csv'
    FRAGMENT_SIZE = 21
    SHIFT_SIZE = 7

    print("\n" + "─" * 70)
    print("Step 1: Data Preparation")
    print("─" * 70)

    preparator = DataPreparator(
        csv_path=CSV_PATH,
        fragment_size=FRAGMENT_SIZE,
        shift_size=SHIFT_SIZE
    )

    preparator.load_data()
    preparator.check_and_fill_gaps()
    preparator.create_fragments()
    preparator.normalize_fragments()
    preparator.visualize_all()

    print("\n" + "─" * 70)
    print("Step 2: Prediction")
    print("─" * 70)

    predictor = DataPredictor(
        preparator=preparator,
        som_x=6,
        som_y=5,
        prefix_days=14,
        postfix_days=7
    )

    predictor.predict()


if __name__ == "__main__":
    main()
