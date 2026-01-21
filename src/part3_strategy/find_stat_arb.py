import csv
import numpy as np
import pandas as pd
import itertools
from statsmodels.tsa.stattools import adfuller
from statsmodels.api import OLS, add_constant
from typing import List, Tuple
import matplotlib.pyplot as plt

# --- Core Cointegration Function ---


def check_cointegration(
    series_a: pd.Series, series_b: pd.Series, confidence_level: float = 0.05
) -> Tuple[bool, float]:
    """
    Performs the Engle-Granger two-step cointegration test.

    1. Regress series_a on series_b to find the hedge ratio (beta) and the spread (residuals).
    2. Perform the Augmented Dickey-Fuller (ADF) test on the spread.

    Returns: (is_cointegrated, p_value)
    """
    # Step 1: Linear Regression to find the spread (residuals)

    # Add a constant (intercept) to the independent variable (series_b)
    X = add_constant(series_b, prepend=False)

    # Fit the Ordinary Least Squares (OLS) model
    model = OLS(series_a, X).fit()

    # The spread is the residual of the regression
    spread = model.resid

    # Step 2: ADF Test on the spread
    # Null Hypothesis (H0): The spread is NOT stationary (i.e., has a unit root, is non-mean-reverting).
    # Alternative Hypothesis (H1): The spread IS stationary (i.e., is mean-reverting/cointegrated).
    adf_result = adfuller(spread)

    p_value = adf_result[1]

    # If p-value < confidence_level, we reject H0 and conclude the spread is stationary.
    is_cointegrated = p_value < confidence_level

    return is_cointegrated, p_value


def find_cointegrated_pairs(
    prices_wide: pd.DataFrame, p_value_threshold: float = 0.05
) -> List[Tuple[str, str, float]]:
    """
    Scans a DataFrame of asset prices for cointegrated pairs.

    Args:
        prices_wide: A pandas DataFrame where columns are asset tickers and
                     the index is the time series (dates).
        p_value_threshold: The significance level (alpha) for the ADF test.
                           A lower value means a stricter requirement for cointegration.

    Returns:
        A list of tuples: (asset_a_ticker, asset_b_ticker, cointegration_p_value)
    """
    n_assets = prices_wide.shape[1]
    asset_tickers = prices_wide.columns
    cointegrated_pairs = []

    # Use itertools.combinations to generate all unique pairs (avoiding A,B and B,A)
    all_pairs = list(itertools.combinations(asset_tickers, 2))
    print(f"Checking {len(all_pairs)} unique pairs...")
    counter = 0
    for ticker_a, ticker_b in all_pairs:
        print("pair " + str(counter))
        counter += 1
        # We perform the test using the log prices as is standard practice
        # Log prices help stabilize the variance.
        series_a = np.log(prices_wide[ticker_a])
        series_b = np.log(prices_wide[ticker_b])

        is_cointegrated, p_value = check_cointegration(
            series_a, series_b, p_value_threshold
        )

        if is_cointegrated:
            cointegrated_pairs.append((ticker_a, ticker_b, p_value))
            print(
                f"-> Found Pair: ({ticker_a}, {ticker_b}) with p-value: {p_value:.4f}"
            )

    print(f"\nScan complete. Found {len(cointegrated_pairs)} cointegrated pairs.")
    return cointegrated_pairs


# --- Example Usage ---

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from src.part3_strategy.task7_backtest import *

    ## helper

    def _extract_close_prices(data: pd.DataFrame) -> pd.DataFrame:
        """
        Extract a wide DataFrame of close prices `[time x symbols]` from
        a MultiIndex K-bar DataFrame `(symbol, field)`.

        Args:
            data (pd.DataFrame): MultiIndex columns: (symbol, field)

        Returns:
            pd.DataFrame: Close price matrix with symbols as columns
        """
        if isinstance(data.columns, pd.MultiIndex):
            symbols = data.columns.get_level_values(0).unique()
            close = {}
            for s in symbols:
                if (s, "close_px") in data.columns:
                    close[s] = data[(s, "close_px")]
            if not close:
                raise KeyError("No close_px field found in provided data.")
            return pd.DataFrame(close)
        # Already wide-format
        return data.copy()

    # Run backtest for 30000 bars
    from src.data_loader import DataLoader

    loader = DataLoader()
    data_5m = loader.load_5min_data()
    prices_wide = _extract_close_prices(data_5m).iloc[:30000, :]

    print("--- Starting Cointegration Pair Scan on Mock Data ---")

    # 2. Run the pair finder
    # Use a strict threshold (e.g., p < 0.01) for strong confidence
    found_pairs = find_cointegrated_pairs(prices_wide, p_value_threshold=0.01)

    print("\n--- Summary of Best Pairs ---")
    # Sort the results by p-value (lowest p-value means strongest evidence of cointegration)
    found_pairs.sort(key=lambda x: x[2])

    uniq = set()
    pairs = []
    for a, b, p in found_pairs:
        if (a not in uniq) and (b not in uniq):
            pairs.append((a, b, p))
            uniq.add(a)
            uniq.add(b)

    with open("arbPairs/output.csv", "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerows(pairs)
    # 3. Example of how to retrieve and plot a found pair's spread

    for best_pair_a, best_pair_b, _ in pairs:

        # Calculate the spread for the best pair found
        series_a = np.log(prices_wide[best_pair_a])
        series_b = np.log(prices_wide[best_pair_b])

        # Recalculate OLS to get the specific hedge ratio and spread for plotting
        X = add_constant(series_b, prepend=False)
        model = OLS(series_a, X).fit()
        hedge_ratio = model.params[series_b.name]

        # The mean-reverting spread
        spread = series_a - (series_b * hedge_ratio + model.params["const"])

        # Plot the spread for visual inspection
        plt.figure(figsize=(12, 6))
        spread.plot(
            title=f"Stationary Spread (Log Prices) for Pair: ({best_pair_a}, {best_pair_b})",
            linewidth=1.5,
        )
        plt.axhline(spread.mean(), color="red", linestyle="--", label="Mean Spread")
        plt.fill_between(
            spread.index,
            spread.mean() - spread.std(),
            spread.mean() + spread.std(),
            color="gray",
            alpha=0.2,
            label="1 Std Dev",
        )
        plt.legend()
        plt.grid(True)
        plt.savefig(f"arbPairs/{best_pair_a},{best_pair_b}")
