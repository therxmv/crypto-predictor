import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path


class DataPreparator:
    def __init__(self, csv_path, fragment_size=21, shift_size=7):
        self.csv_path = csv_path
        self.fragment_size = fragment_size
        self.shift_size = shift_size

        self.prices = None
        self.dates = None
        self.fragments = []
        self.normalized_fragments = []
        self.fragment_params = []

    def load_data(self):
        print(f"Loading data from {self.csv_path}...")
        data = pd.read_csv(self.csv_path)

        close_col = None
        for col in data.columns:
            if col.lower() == 'close':
                close_col = col
                break

        if close_col is None:
            raise ValueError(f"CSV must have 'close' column. Found columns: {list(data.columns)}")

        date_col = None
        for col in data.columns:
            if col.lower() in ['date', 'datetime', 'timestamp']:
                date_col = col
                break

        if date_col is None:
            raise ValueError(f"CSV must have 'date' column. Found columns: {list(data.columns)}")

        data[date_col] = pd.to_datetime(data[date_col])
        data = data[data[close_col].notna()]
        data = data.sort_values(by=date_col).reset_index(drop=True)

        self.prices = data[close_col].values
        self.dates = data[date_col].values

        print(f"Loaded {len(self.prices)} rows")
        print(f"Date range: {self.dates[0]} to {self.dates[-1]}")

    def check_and_fill_gaps(self):
        print("\nChecking for missing dates...")

        df = pd.DataFrame({
            'date': self.dates,
            'close': self.prices
        })
        date_range = pd.date_range(start=df['date'].min(), end=df['date'].max(), freq='D')

        existing_dates = set(df['date'].dt.date)
        complete_dates = set(date_range.date)
        missing_dates = sorted(complete_dates - existing_dates)

        if missing_dates:
            print(f"Found {len(missing_dates)} missing dates")

            complete_df = pd.DataFrame({'date': date_range})
            complete_df = complete_df.merge(df, on='date', how='left')

            complete_df['close'] = complete_df['close'].interpolate(method='linear')
            complete_df['close'] = complete_df['close'].bfill().ffill()

            self.dates = complete_df['date'].values
            self.prices = complete_df['close'].values

            print(f"Filled {len(missing_dates)} gaps with average values")
        else:
            print("No missing dates found - data is complete!")

    def create_fragments(self):
        print(f"\nCreating {self.fragment_size}-day fragments with {self.shift_size}-day shift...")
        self.fragments = []
        num_prices = len(self.prices)

        remaining = (num_prices - self.fragment_size) % self.shift_size

        skip_days = remaining
        start_offset = skip_days

        print(f"Skipping first {skip_days} days to align fragments")

        last_valid_index = num_prices - self.fragment_size + 1
        for start_index in range(start_offset, last_valid_index, self.shift_size):
            fragment = self.prices[start_index:start_index + self.fragment_size]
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

    def visualize_all(self):
        print("\nCreating visualizations...")

        fig = plt.figure(figsize=(20, 8))

        # Full time
        ax1 = plt.subplot(2, 2, 1)
        ax1.plot(self.dates, self.prices, 'b-', linewidth=1, alpha=0.7)
        file_name = Path(self.csv_path).stem
        ax1.set_title(f'All Data: {file_name}', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Year', fontsize=11)
        ax1.set_ylabel('Price', fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax1.xaxis.set_major_locator(mdates.YearLocator())
        fig.autofmt_xdate()

        # Fragments
        ax2 = plt.subplot(2, 2, 2)
        num_samples = 5
        total_fragments = len(self.fragments)
        sample_indices = [int(i * (total_fragments - 1) / (num_samples - 1)) for i in range(num_samples)]
        for idx in sample_indices:
            x = np.arange(self.fragment_size)
            ax2.plot(x, self.fragments[idx], label=f'Fragment {idx}', linewidth=1.5, alpha=0.7)
        ax2.set_title('Fragments', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Day in Fragment', fontsize=11)
        ax2.set_ylabel('Price', fontsize=11)
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)
        ax2.set_xticks(range(0, self.fragment_size, 1))

        # Normalized fragments
        ax3 = plt.subplot(2, 2, 3)
        for idx in sample_indices:
            x = np.arange(self.fragment_size)
            ax3.plot(x, self.normalized_fragments[idx], label=f'Fragment {idx}', linewidth=1.5, alpha=0.7)
        ax3.set_title('Normalized Fragments', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Day in Fragment', fontsize=11)
        ax3.set_ylabel('Normalized Value [0-1]', fontsize=11)
        ax3.legend(fontsize=9)
        ax3.grid(True, alpha=0.3)
        ax3.set_xticks(range(0, self.fragment_size, 1))

        plt.tight_layout()

        results_dir = Path('results')
        results_dir.mkdir(exist_ok=True)

        output_path = results_dir / 'data_preparation.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization: {output_path}")

        plt.show()


def main():
    CSV_PATH = 'BTC-USD-14-23.csv'
    FRAGMENT_SIZE = 21
    SHIFT_SIZE = 7

    if not Path(CSV_PATH).exists():
        print(f"\nERROR: {CSV_PATH} not found!")
        print("Please provide a CSV file with columns: date, close")
        print("Example format:")
        print("  date,close")
        print("  2023-01-01,100.50")
        print("  2023-01-02,101.25")
        return

    preparator = DataPreparator(
        csv_path=CSV_PATH,
        fragment_size=FRAGMENT_SIZE,
        shift_size=SHIFT_SIZE
    )

    print("\n" + "─" * 70)
    print("Step 1: Loading Data")
    print("─" * 70)
    preparator.load_data()

    print("\n" + "─" * 70)
    print("Step 2: Checking Data Completeness")
    print("─" * 70)
    preparator.check_and_fill_gaps()

    print("\n" + "─" * 70)
    print("Step 3: Creating Fragments")
    print("─" * 70)
    preparator.create_fragments()

    print("\n" + "─" * 70)
    print("Step 4: Normalizing Fragments")
    print("─" * 70)
    preparator.normalize_fragments()

    print("\n" + "─" * 70)
    print("Step 5: Visualizing Results")
    print("─" * 70)
    preparator.visualize_all()


if __name__ == "__main__":
    main()
