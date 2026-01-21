# Task 1.1: Return Calculation
# File: src/part1_data_analysis/task1_returns.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List, Dict, Any
from scipy import stats
import seaborn as sns


def calculate_forward_returns(data: pd.DataFrame, forward_periods: int = 12, price_column: str = 'close_px') -> pd.DataFrame:
    """
    Calculate forward returns for each stock at every 5-minute interval.
    
    Forward returns represent the return from current time t to future time t+k.
    This is crucial for supervised learning in quantitative trading, where we use
    current features to predict future returns.
    
    Implementation Points:
    1. Extract stock symbols and price data from MultiIndex DataFrame
    2. Use shift(-forward_periods) to get future prices
    3. Calculate returns: (future_price / current_price) - 1
    4. Handle missing values and boundary cases
    
    Args:
        data: MultiIndex DataFrame with (timestamp, symbol) index
        forward_periods: Number of periods to look forward (default 12 for 1 hour)
        price_column: Name of the price column to use
        
    Returns:
        DataFrame with forward returns, same structure as input
    """
    # Create a copy to avoid modifying original data
    # This is good practice to prevent side effects
    result = data.copy()
    
    # Initialize forward returns column with NaN values
    # Using float dtype to handle missing values properly
    forward_returns = pd.Series(index=data.index, dtype=float)
    
    # Check if we have a MultiIndex DataFrame (multiple stocks)
    # MultiIndex structure: (timestamp, symbol)
    if isinstance(data.index, pd.MultiIndex):
        # Get all unique stock symbols from level 1 of the index
        symbols = data.index.get_level_values(1).unique()
        
        # Calculate forward returns for each stock separately
        # This is necessary because shift() should not cross stock boundaries
        for symbol in symbols:
            # Extract data for this specific symbol using cross-section (xs)
            # This gives us a single-indexed DataFrame for one stock
            symbol_data = data.xs(symbol, level=1)
            
            # Get current prices at time t
            current_prices = symbol_data[price_column]
            
            # Get future prices at time t+k using negative shift
            # shift(-12) moves data UP by 12 rows, so we get future values
            future_prices = current_prices.shift(-forward_periods)
            
            # Calculate forward returns using the formula:
            # return = (P_future / P_current) - 1
            # This gives percentage change from current to future price
            symbol_returns = (future_prices / current_prices) - 1
            
            # Assign calculated returns back to the MultiIndex result
            # We need to use the MultiIndex tuple (timestamp, symbol)
            for timestamp in symbol_data.index:
                forward_returns.loc[(timestamp, symbol)] = symbol_returns.loc[timestamp]
    else:
        # Single stock case - simpler processing without symbol dimension
        current_prices = data[price_column]
        future_prices = current_prices.shift(-forward_periods)
        forward_returns = (future_prices / current_prices) - 1
    
    # Add the calculated forward returns as a new column
    # Column name includes the forward period for clarity
    result[f'forward_return_{forward_periods}'] = forward_returns
    
    # Note: Last 'forward_periods' rows will have NaN because there's no future data
    # This is expected behavior for forward-looking calculations
    return result


def calculate_weekly_returns(daily_data: pd.DataFrame, price_column: str = 'close_px') -> pd.DataFrame:
    """
    Calculate weekly returns based on daily data.
    
    Weekly returns are useful for:
    - Reducing noise in high-frequency data
    - Analyzing medium-term trends
    - Comparing with weekly market benchmarks
    
    Implementation Points:
    1. Use resample('W') to resample to weekly frequency
    2. Calculate weekly price change rates
    3. Handle missing data and edge cases
    4. Return properly formatted DataFrame
    
    Args:
        daily_data: DataFrame with daily price data
        price_column: Name of the price column to use
        
    Returns:
        DataFrame with weekly returns
    """
    # List to store weekly returns for each stock
    weekly_returns_list = []
    
    # Check for MultiIndex (multiple stocks)
    if isinstance(daily_data.index, pd.MultiIndex):
        # Multi-stock case: process each stock separately
        symbols = daily_data.index.get_level_values(1).unique()
        
        for symbol in symbols:
            # Extract data for this symbol
            symbol_data = daily_data.xs(symbol, level=1)
            
            # Ensure the index is datetime type for resampling
            # Resampling requires a proper DatetimeIndex
            if not isinstance(symbol_data.index, pd.DatetimeIndex):
                symbol_data.index = pd.to_datetime(symbol_data.index)
            
            # Resample to weekly frequency ('W' = week ending on Sunday)
            # .last() takes the last observation in each week (Friday's close)
            # This represents the end-of-week price
            weekly_prices = symbol_data[price_column].resample('W').last()
            
            # Calculate weekly returns as percentage change
            # pct_change() = (price_t - price_t-1) / price_t-1
            weekly_ret = weekly_prices.pct_change()
            
            # Create DataFrame with symbol identifier
            # This maintains the multi-stock structure
            weekly_df = pd.DataFrame({
                'symbol': symbol,
                'weekly_return': weekly_ret
            }, index=weekly_ret.index)
            
            weekly_returns_list.append(weekly_df)
        
        # Combine all stocks into a single DataFrame
        result = pd.concat(weekly_returns_list)
        
        # Recreate MultiIndex structure: (symbol, timestamp)
        result = result.set_index(['symbol'], append=True)
        # Swap levels to get (timestamp, symbol) ordering
        result = result.swaplevel(0, 1)
        
    else:
        # Single stock case
        if not isinstance(daily_data.index, pd.DatetimeIndex):
            daily_data.index = pd.to_datetime(daily_data.index)
        
        # Resample to weekly frequency
        weekly_prices = daily_data[price_column].resample('W').last()
        
        # Calculate weekly returns
        weekly_ret = weekly_prices.pct_change()
        
        result = pd.DataFrame({
            'weekly_return': weekly_ret
        })
    
    # Drop NaN values from the first week
    # The first week has no previous week to compare to
    result = result.dropna()
    
    return result


def plot_return_distribution(returns_data: pd.DataFrame, sample_stocks: Optional[List[str]] = None, save_path: Optional[str] = None) -> None:
    """
    Visualize and analyze return distribution characteristics.
    
    This function is crucial for understanding:
    - Whether returns follow normal distribution (important for many models)
    - Presence of fat tails (extreme events)
    - Skewness (asymmetry in returns)
    - Kurtosis (tail heaviness)
    
    Implementation Points:
    1. Select sample stocks for analysis
    2. Create histogram and Q-Q plots
    3. Calculate statistical metrics (mean, std, skew, kurtosis)
    4. Perform normality tests
    5. Save plots and display results
    
    Args:
        returns_data: DataFrame with return data
        sample_stocks: List of stock symbols to analyze (default: first 3)
        save_path: Path to save the plot
    """
    # Find column containing return data
    # We search for any column with 'return' in its name
    return_cols = [col for col in returns_data.columns if 'return' in col.lower()]
    if not return_cols:
        print("No return columns found in data")
        return
    return_col = return_cols[0]
    
    # Select sample stocks for visualization
    # We don't want to plot all stocks if there are hundreds
    if isinstance(returns_data.index, pd.MultiIndex):
        symbols = returns_data.index.get_level_values(1).unique()
        if sample_stocks is None:
            # Default: take first 3 stocks
            sample_stocks = symbols[:3].tolist()
        else:
            # Filter to only include stocks that exist in data
            sample_stocks = [s for s in sample_stocks if s in symbols]
    else:
        # Single stock case
        sample_stocks = ['Single Stock']
    
    # Create figure with subplots
    # Each stock gets 2 plots: histogram and Q-Q plot
    n_stocks = len(sample_stocks)
    fig, axes = plt.subplots(n_stocks, 2, figsize=(14, 5*n_stocks))
    if n_stocks == 1:
        # Ensure axes is 2D array even for single stock
        axes = axes.reshape(1, -1)
    
    fig.suptitle('Return Distribution Analysis', fontsize=16, y=1.0)
    
    # Process each selected stock
    for idx, symbol in enumerate(sample_stocks):
        # Extract returns for this stock
        if isinstance(returns_data.index, pd.MultiIndex):
            stock_returns = returns_data.xs(symbol, level=1)[return_col].dropna()
        else:
            stock_returns = returns_data[return_col].dropna()
        
        # Calculate key statistical metrics
        mean_ret = stock_returns.mean()  # Average return
        std_ret = stock_returns.std()    # Volatility (standard deviation)
        
        # Skewness: measures asymmetry of distribution
        # Positive skew = more extreme positive returns
        # Negative skew = more extreme negative returns (common in stocks)
        skew_ret = stats.skew(stock_returns)
        
        # Kurtosis: measures tail heaviness
        # Positive excess kurtosis = fatter tails than normal distribution
        # This indicates higher probability of extreme events
        kurt_ret = stats.kurtosis(stock_returns)
        
        # Perform Jarque-Bera test for normality
        # Null hypothesis: data comes from normal distribution
        # Low p-value (< 0.05) = reject normality assumption
        jb_stat, jb_pvalue = stats.jarque_bera(stock_returns)
        
        # ==== Plot 1: Histogram with Normal Distribution Overlay ====
        ax1 = axes[idx, 0]
        
        # Create histogram with density normalization
        # density=True makes the histogram a probability density (area = 1)
        ax1.hist(stock_returns, bins=50, density=True, alpha=0.7, edgecolor='black')
        
        # Overlay theoretical normal distribution for comparison
        x_range = np.linspace(stock_returns.min(), stock_returns.max(), 100)
        normal_dist = stats.norm.pdf(x_range, mean_ret, std_ret)
        ax1.plot(x_range, normal_dist, 'r-', linewidth=2, label='Normal Distribution')
        
        ax1.set_xlabel('Returns')
        ax1.set_ylabel('Density')
        ax1.set_title(f'{symbol} - Return Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add statistics text box
        # This provides quantitative assessment alongside visual inspection
        stats_text = f'Mean: {mean_ret:.6f}\nStd: {std_ret:.6f}\nSkew: {skew_ret:.3f}\nKurt: {kurt_ret:.3f}\nJB p-value: {jb_pvalue:.4f}'
        ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                fontsize=9)
        
        # ==== Plot 2: Q-Q Plot (Quantile-Quantile Plot) ====
        ax2 = axes[idx, 1]
        
        # Q-Q plot compares quantiles of data vs theoretical normal distribution
        # If data is normal, points should fall on the red diagonal line
        # Deviations indicate non-normality:
        # - S-shaped curve = fat tails
        # - Points above/below line at extremes = skewness
        stats.probplot(stock_returns, dist="norm", plot=ax2)
        ax2.set_title(f'{symbol} - Q-Q Plot')
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def analyze_return_properties(returns_data: pd.DataFrame) -> Dict[str, Any]:
    """
    Perform comprehensive analysis of return characteristics.
    
    This function provides a systematic assessment of return properties
    across all stocks, which is essential for:
    - Model selection (e.g., whether to use normal distribution assumptions)
    - Risk management (understanding tail risks)
    - Portfolio construction (identifying diversification opportunities)
    
    Implementation Points:
    1. Calculate basic statistics for all stocks
    2. Test for normality and other distribution properties
    3. Identify outliers and extreme values
    4. Generate summary statistics and insights
    
    Args:
        returns_data: DataFrame with return data
        
    Returns:
        Dictionary containing comprehensive analysis results
    """
    # Find return column
    return_cols = [col for col in returns_data.columns if 'return' in col.lower()]
    if not return_cols:
        return {"error": "No return columns found in data"}
    return_col = return_cols[0]
    
    # Initialize results dictionary with nested structure
    results = {
        'summary_statistics': {},      # Per-stock statistics
        'normality_tests': {},          # Normality test results
        'outlier_analysis': {},         # Extreme value analysis
        'cross_sectional_stats': {}     # Aggregate statistics across stocks
    }
    
    # MultiIndex case: analyze each stock individually
    if isinstance(returns_data.index, pd.MultiIndex):
        symbols = returns_data.index.get_level_values(1).unique()
        
        # List to collect statistics for all stocks
        stock_stats = []
        
        for symbol in symbols:
            # Extract returns for this stock
            stock_returns = returns_data.xs(symbol, level=1)[return_col].dropna()
            
            if len(stock_returns) > 0:
                # ==== Basic Statistics ====
                stats_dict = {
                    'symbol': symbol,
                    'count': len(stock_returns),          # Number of observations
                    'mean': stock_returns.mean(),         # Average return (expected value)
                    'std': stock_returns.std(),           # Volatility
                    'min': stock_returns.min(),           # Worst return
                    'max': stock_returns.max(),           # Best return
                    'skewness': stats.skew(stock_returns),     # Asymmetry measure
                    'kurtosis': stats.kurtosis(stock_returns)  # Tail heaviness (excess)
                }
                
                # ==== Normality Test ====
                # Jarque-Bera test requires at least 8 observations
                if len(stock_returns) > 8:
                    jb_stat, jb_pvalue = stats.jarque_bera(stock_returns)
                    stats_dict['jb_statistic'] = jb_stat
                    stats_dict['jb_pvalue'] = jb_pvalue
                    # Flag as normal if p-value > 0.05 (fail to reject null)
                    stats_dict['is_normal'] = jb_pvalue > 0.05
                
                # ==== Outlier Detection using 3-sigma rule ====
                # In normal distribution, 99.7% of data falls within 3 std deviations
                # Values beyond ±3σ are considered statistical outliers
                mean = stock_returns.mean()
                std = stock_returns.std()
                outliers = stock_returns[(stock_returns < mean - 3*std) | (stock_returns > mean + 3*std)]
                stats_dict['n_outliers'] = len(outliers)
                stats_dict['outlier_pct'] = len(outliers) / len(stock_returns) * 100
                
                stock_stats.append(stats_dict)
        
        # Create summary DataFrame for easy analysis
        summary_df = pd.DataFrame(stock_stats)
        results['summary_statistics'] = summary_df
        
        # ==== Cross-Sectional Statistics ====
        # These metrics describe the average behavior across all stocks
        results['cross_sectional_stats'] = {
            'avg_mean_return': summary_df['mean'].mean(),      # Average expected return
            'avg_volatility': summary_df['std'].mean(),        # Average volatility
            'avg_skewness': summary_df['skewness'].mean(),     # Average asymmetry
            'avg_kurtosis': summary_df['kurtosis'].mean(),     # Average tail heaviness
            # Percentage of stocks with normal distributions
            'pct_normal_distributions': (summary_df['is_normal'].sum() / len(summary_df) * 100) if 'is_normal' in summary_df.columns else None
        }
        
    else:
        # ==== Single stock case ====
        stock_returns = returns_data[return_col].dropna()
        
        results['summary_statistics'] = {
            'count': len(stock_returns),
            'mean': stock_returns.mean(),
            'std': stock_returns.std(),
            'min': stock_returns.min(),
            'max': stock_returns.max(),
            'skewness': stats.skew(stock_returns),
            'kurtosis': stats.kurtosis(stock_returns)
        }
        
        # Normality test
        if len(stock_returns) > 8:
            jb_stat, jb_pvalue = stats.jarque_bera(stock_returns)
            results['normality_tests'] = {
                'jb_statistic': jb_stat,
                'jb_pvalue': jb_pvalue,
                'is_normal': jb_pvalue > 0.05
            }
        
        # Outlier detection
        mean = stock_returns.mean()
        std = stock_returns.std()
        outliers = stock_returns[(stock_returns < mean - 3*std) | (stock_returns > mean + 3*std)]
        results['outlier_analysis'] = {
            'n_outliers': len(outliers),
            'outlier_pct': len(outliers) / len(stock_returns) * 100
        }
    
    return results
