"""
Task 1: Target Engineering & Return Calculation

This module implements functions for calculating forward returns and analyzing return distributions
for the quantitative strategy development project.

"""

from matplotlib.pylab import norm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Optional, Dict, Any
from scipy import stats
import warnings

warnings.filterwarnings("ignore")


def calculate_forward_returns(
    data: pd.DataFrame, forward_periods: int = 12, price_column: str = "close_px"
) -> pd.DataFrame:
    """
    Calculate forward returns for each stock at every 5-minute interval.

    This function computes the forward return over a specified number of periods
    (default 12 periods = 1 hour for 5-minute data) for each stock in the dataset.
    The forward return is calculated as (future_price / current_price - 1).

    Args:
        data (pd.DataFrame): Multi-level DataFrame with stock data
                           Expected structure: MultiIndex columns (stock_symbol, data_fields)
                           Index should be timestamp
        forward_periods (int): Number of periods to look forward (default 12 for 1-hour)
        price_column (str): Column name for price data (default 'close_px')

    Returns:
        pd.DataFrame: DataFrame with forward returns for each stock
                     Columns: stock symbols
                     Index: timestamps

    Example:
        >>> data = load_5min_data()  # Load your 5-minute data
        >>> forward_returns = calculate_forward_returns(data, forward_periods=12)
        >>> print(forward_returns.head())

    Notes:
        - The last 'forward_periods' rows will contain NaN values
        - Returns are calculated as simple returns (not log returns)
        - Data should be properly sorted by timestamp before calling this function
    """
    #
    # Implementation:
    # 1. Check if input data has MultiIndex format
    # 2. Extract all stock symbols: data.columns.get_level_values(0).unique()
    # 3. For each stock:
    #    - Get current prices: data[(stock, price_column)]
    #    - Get future prices: current_prices.shift(-forward_periods)
    #    - Calculate forward returns: (future_price / current_price) - 1
    # 4. Combine all stock returns into DataFrame
    # 5. Handle KeyError and missing value situations
    #
    # Expected output: DataFrame with time as rows, stock symbols as columns, forward returns as values

    if not isinstance(data.columns, pd.MultiIndex):
        raise RuntimeError("Data is not in pandas.MultiIndex format.")

    symbols = data.columns.get_level_values(0).unique()

    fwd_returns = pd.DataFrame(index=data.index)

    for symbol in symbols:
        curr_prices = data[(symbol, price_column)]
        future_prices = curr_prices.shift(-forward_periods)
        fwd_returns[symbol] = (future_prices / curr_prices) - 1

    return fwd_returns


def calculate_weekly_returns(
    daily_data: pd.DataFrame, price_column: str = "close_px"
) -> pd.DataFrame:
    """
    Calculate weekly returns for each stock using daily K-bar data.

    This function computes weekly returns by resampling daily data to weekly frequency
    and calculating the return from Monday's open to Friday's close.

    Args:
        daily_data (pd.DataFrame): Multi-level DataFrame with daily stock data
                                 Expected structure: MultiIndex columns (stock_symbol, data_fields)
                                 Index should be date
        price_column (str): Column name for price data (default 'close_px')

    Returns:
        pd.DataFrame: DataFrame with weekly returns for each stock
                     Columns: stock symbols
                     Index: week ending dates

    Example:
        >>> daily_data = load_daily_data()  # Load your daily data
        >>> weekly_returns = calculate_weekly_returns(daily_data)
        >>> print(weekly_returns.head())

    Notes:
        - Weekly returns are calculated as (week_end_price / week_start_price) - 1
        - Weeks are defined as Monday to Friday
        - Missing data is handled by forward-filling within the week
    """
    #
    # Implementation:
    # 1. Check if input data has MultiIndex format
    # 2. Extract all stock symbols
    # 3. For each stock:
    #    - Get daily price data: daily_data[(stock, price_column)]
    #    - Resample to weekly frequency using resample('W')
    #    - Get last trading day price of each week: .last()
    #    - Calculate weekly returns: .pct_change()
    # 4. Handle missing data and exceptional situations
    # 5. Combine results into DataFrame
    #
    # Expected output: DataFrame with week end dates as rows, stock symbols as columns, weekly returns as values

    if not isinstance(daily_data.columns, pd.MultiIndex):
        raise RuntimeError("Data is not in pandas.MultiIndex format.")

    symbols = daily_data.columns.get_level_values(0).unique()
    weekly = pd.DataFrame(index=daily_data.resample("W").last().index)

    for symbol in symbols:
        daily_close = daily_data[(symbol, price_column)]
        weekly_sampled_close = daily_close.resample("W")
        last_trading_date_of_week = weekly_sampled_close.last()
        pct_change = last_trading_date_of_week.pct_change().ffill()

        # get the first week change with first trading day's open price.
        pct_change.iloc[0] = (
            daily_data[(symbol, "open_px")].resample("W").first().iloc[0]
            / daily_close.iloc[0]
        ) - 1
        weekly[symbol] = pct_change

    weekly = weekly.ffill()
    return weekly


def plot_return_distribution(
    returns_data: pd.DataFrame,
    sample_stocks: List[str],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (15, 10),
) -> Dict[str, Dict[str, float]]:
    """
    Visualize and analyze the distribution of returns for sample stocks.

    This function creates distribution plots and calculates statistical properties
    (mean, std, skewness, kurtosis) for the return distributions. It also performs
    normality tests to assess if returns follow a normal distribution.

    Args:
        returns_data (pd.DataFrame): DataFrame with returns for each stock
        sample_stocks (List[str]): List of stock symbols to analyze
        save_path (Optional[str]): Path to save the plot (optional)
        figsize (Tuple[int, int]): Figure size for the plot

    Returns:
        Dict[str, Dict[str, float]]: Dictionary containing statistical properties
                                   for each stock including:
                                   - mean: Average return
                                   - std: Standard deviation
                                   - skewness: Measure of asymmetry
                                   - kurtosis: Measure of tail heaviness
                                   - jarque_bera_pvalue: P-value for normality test

    Example:
        >>> forward_returns = calculate_forward_returns(data)
        >>> sample_stocks = ['STOCK_1', 'STOCK_2', 'STOCK_3']
        >>> stats = plot_return_distribution(forward_returns, sample_stocks)
        >>> print(stats['STOCK_1'])

    Notes:
        - Jarque-Bera test is used to test for normality
        - P-value < 0.05 suggests non-normal distribution
        - Skewness > 0 indicates right tail, < 0 indicates left tail
        - Kurtosis > 3 indicates heavy tails compared to normal distribution
    """
    #
    # Implementation:
    # 1. Verify sample stocks exist in the data
    # 2. Create 2×n_stocks subplot layout:
    #    - First row: histogram + normal distribution overlay
    #    - Second row: Q-Q plots
    # 3. Calculate statistics for each stock:
    #    - Basic statistics: mean(), std()
    #    - Distribution characteristics: skew(), kurtosis()
    #    - Normality test: stats.jarque_bera()
    # 4. Create visualizations:
    #    - plt.hist() for histogram
    #    - stats.norm.pdf() for normal distribution overlay
    #    - stats.probplot() for Q-Q plots
    # 5. Add chart labels, legends, statistical info text boxes
    # 6. Save plots (if path specified)
    #
    # Expected output: Dict[stock_symbol, Dict[statistic_name, value]]

    # Verify sample stocks exist in the data
    symbols = set(returns_data.columns.get_level_values(0).unique())
    ret = dict()

    if not all(stock in symbols for stock in sample_stocks):
        raise ValueError("Sample stocks does not exists i the returns data")

    # Create 2xn subplot layout of histogram, normal distribution overlay, second row QQ plot
    n = len(sample_stocks)
    fig, axes = plt.subplots(2, n, figsize=figsize)

    for i, symbol in enumerate(sample_stocks):
        returns = returns_data[symbol] * 100
        ret[symbol] = dict()

        # Calculate key statistical metrics
        mean_ret = returns.mean()
        std_ret = returns.std()
        skew_ret = stats.skew(returns)
        kurt_ret = stats.kurtosis(returns)
        _, jb_pvalue = stats.jarque_bera(returns)

        # store to dict
        ret[symbol]["mean"] = mean_ret
        ret[symbol]["std"] = std_ret
        ret[symbol]["skewness"] = skew_ret
        ret[symbol]["kurtosis"] = kurt_ret
        ret[symbol]["jarque_bera_pvalue"] = jb_pvalue
        ret[symbol]["count"] = len(returns)

        # plot
        axes[0, i].hist(returns, bins=50, density=True, alpha=0.7, edgecolor="black")
        x_range = np.linspace(returns.min(), returns.max(), 100)
        normal_dist = stats.norm.pdf(x_range, mean_ret, std_ret)
        axes[0, i].plot(
            x_range, normal_dist, "r-", linewidth=2, label="Normal Distribution"
        )
        stats.probplot(returns, plot=axes[1, i])
        axes[0, i].set_xlabel("Percentage Return")
        axes[0, i].set_title("Returns")
        axes[0, i].set_ylabel("")
        axes[1, i].set_ylabel("")
        axes[1, i].set_title("Normal Q-Q")

    axes[0, 0].set_ylabel("Frequency")
    axes[1, 0].set_ylabel("Sample quantiles")

    if save_path:
        plt.savefig(save_path)

    return ret


def analyze_return_properties(returns_data: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze statistical properties of returns for all stocks.

    This function calculates comprehensive statistics for return distributions
    across all stocks in the dataset.

    Args:
        returns_data (pd.DataFrame): DataFrame with returns for each stock

    Returns:
        pd.DataFrame: Summary statistics for all stocks

    Example:
        >>> returns = calculate_forward_returns(data)
        >>> summary = analyze_return_properties(returns)
        >>> print(summary.head())
    """
    #
    # Implementation:
    # 1. Calculate statistics for each stock's return series:
    #    - Basic statistics: count, mean, std, min, max
    #    - Quantiles: q25, q50 (median), q75
    #    - Distribution shape: skewness, kurtosis
    # 2. Perform normality test (when sample size >= 8):
    #    - Use stats.jarque_bera()
    #    - Determine normality based on p-value (>0.05 for normal)
    # 3. Organize results into DataFrame with stock symbols as index
    # 4. Handle edge cases with empty data
    #
    # Expected output: DataFrame with stocks as rows, statistical indicators as columns
    symbols = set(returns_data.columns.get_level_values(0).unique())
    res = dict()

    for symbol in symbols:
        returns = returns_data[symbol].fillna(0)
        res[symbol] = dict()

        # Calculate key statistical metrics
        mean_ret = returns.mean()
        std_ret = returns.std()
        skew_ret = stats.skew(returns)
        kurt_ret = stats.kurtosis(returns)
        _, jb_pvalue = stats.jarque_bera(returns)

        # store to dict
        res[symbol]["mean"] = mean_ret
        res[symbol]["min"] = min(returns)
        res[symbol]["max"] = max(returns)
        res[symbol]["std"] = std_ret
        res[symbol]["skewness"] = skew_ret
        res[symbol]["kurtosis"] = kurt_ret
        res[symbol]["jarque_bera_pvalue"] = jb_pvalue
        res[symbol]["count"] = len(returns)
        res[symbol]["is_normal"] = jb_pvalue > 0.05
        res[symbol]["q25"] = returns.quantile(0.25)
        res[symbol]["q50"] = returns.quantile(0.5)
        res[symbol]["q75"] = returns.quantile(0.75)

    return pd.DataFrame(res).transpose()


# Example usage and testing functions
def main():
    """
    Main function to demonstrate the usage of return calculation functions.

    This function provides examples of how to use the implemented functions
    and can be used for testing purposes.
    """
    print("Task 1: Target Engineering & Return Calculation")
    print("=" * 50)

    # Note: This is a template - actual data loading will depend on your data structure
    print("To use these functions:")
    print("1. Load your 5-minute data using the data loader")
    print("2. Calculate forward returns using calculate_forward_returns()")
    print("3. Load daily data and calculate weekly returns")
    print("4. Analyze return distributions for sample stocks")

    print("\nExample code:")
    print(
        """
    # Load data (implement based on your data structure)
    # data_5min = load_5min_data()
    # data_daily = load_daily_data()
    
    # Calculate forward returns
    # forward_returns = calculate_forward_returns(data_5min, forward_periods=12)
    
    # Calculate weekly returns
    # weekly_returns = calculate_weekly_returns(data_daily)
    
    # Analyze distributions
    # sample_stocks = ['STOCK_1', 'STOCK_2', 'STOCK_3']
    # stats = plot_return_distribution(forward_returns, sample_stocks)
    """
    )


if __name__ == "__main__":
    main()
