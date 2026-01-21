"""
Task 3: Cross-Sectional Analysis

This module implements functions for correlation analysis and cross-sectional
relationship analysis for the quantitative strategy development project.

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Optional, Dict, Any
import warnings

warnings.filterwarnings("ignore")


def calculate_correlation_matrix(
    daily_returns: pd.DataFrame, method: str = "pearson"
) -> pd.DataFrame:
    """
    Calculate correlation matrix of daily returns for all stocks.

    This function computes the pairwise correlation between all stocks
    in the dataset over the entire period. The correlation matrix shows
    how stock returns move together.

    Args:
        daily_returns (pd.DataFrame): DataFrame with daily returns for each stock
                                    Columns: stock symbols
                                    Index: dates
        method (str): Correlation method ('pearson', 'spearman', 'kendall')

    Returns:
        pd.DataFrame: Correlation matrix with stocks as both rows and columns
                     Values range from -1 (perfect negative correlation) to
                     +1 (perfect positive correlation)

    Example:
        >>> daily_returns = calculate_daily_returns(data)
        >>> corr_matrix = calculate_correlation_matrix(daily_returns)
        >>> print(f"Average correlation: {corr_matrix.mean().mean():.4f}")

    Notes:
        - Diagonal elements are always 1.0 (perfect self-correlation)
        - Matrix is symmetric
        - Missing data is handled by pairwise deletion
    """
    #
    # Implementation:
    # 1. Use pandas corr() function to calculate correlation matrix:
    #    - daily_returns.corr(method=method)
    # 2. method parameter supports: 'pearson', 'spearman', 'kendall'
    # 3. Function automatically handles missing values (pairwise deletion)
    # 4. Returned matrix should be symmetric with diagonal = 1.0
    #
    # Expected output: DataFrame with stock codes as rows and columns, values as correlation coefficients
    if not isinstance(daily_returns, pd.DataFrame):
        raise TypeError("daily_returns must be a pandas DataFrame")

    allowed = {"pearson", "spearman", "kendall"}
    m = method.lower()
    if m not in allowed:
        raise ValueError(f"method must be one of {sorted(allowed)}, got {method!r}")

    # pandas computes pairwise correlations, excluding NA/null values
    corr_matrix = daily_returns.corr(method=m)

    return corr_matrix


def calculate_rolling_correlation(
    stock1_returns: pd.Series,
    stock2_returns: pd.Series,
    window: int = 60,
    min_periods: Optional[int] = None,
) -> pd.Series:
    """
    Calculate rolling correlation between two specific stocks.

    This function computes the correlation between two stocks over a rolling
    window to analyze how their relationship changes over time.

    Args:
        stock1_returns (pd.Series): Returns for first stock
        stock2_returns (pd.Series): Returns for second stock
        window (int): Rolling window size in days (default 60 for ~3 months)
        min_periods (Optional[int]): Minimum periods required for calculation

    Returns:
        pd.Series: Rolling correlation time series
                  Index: dates
                  Values: correlation coefficients

    Example:
        >>> stock1 = daily_returns['STOCK_1']
        >>> stock2 = daily_returns['STOCK_2']
        >>> rolling_corr = calculate_rolling_correlation(stock1, stock2, window=60)
        >>> print(f"Average rolling correlation: {rolling_corr.mean():.4f}")

    Notes:
        - The first (window-1) observations will be NaN
        - Correlation can vary significantly over time
        - Values range from -1 to +1
    """
    #
    # Implementation:
    # 1. Align two return series:
    #    - Create DataFrame with two columns
    #    - Use dropna() to remove missing values
    # 2. Calculate rolling correlation:
    #    - Use stock1.rolling(window).corr(stock2)
    #    - Set appropriate min_periods parameter
    # 3. Handle parameters:
    #    - If min_periods is None, set to window
    # 4. Return time series
    #
    # Expected output: Series with time index and rolling correlation coefficients as values

    # Set default min_periods
    # Using window//2 allows earlier estimates with partial windows
    # Must be at least 10 to get meaningful correlation
    if not isinstance(stock1_returns, pd.Series) or not isinstance(
        stock2_returns, pd.Series
    ):
        raise TypeError("stock1_returns and stock2_returns must be pandas Series")

    # Align on the index to ensure pointwise comparison over the same dates
    s1, s2 = stock1_returns.align(stock2_returns, join="inner")

    # If min_periods not provided, default to window (typical for integer windows)
    if min_periods is None:
        min_periods = window

    # Rolling correlation; uses pairwise complete observations within each window
    rolling_corr = s1.rolling(window=window, min_periods=min_periods).corr(s2)

    return rolling_corr


def plot_correlation_heatmap(
    correlation_matrix: pd.DataFrame,
    title: str = "Stock Returns Correlation Matrix",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 10),
    cmap: str = "coolwarm",
) -> None:
    """
    Create a heatmap visualization of the correlation matrix.

    This function generates a color-coded heatmap to visualize the correlation
    structure between all stocks in the dataset.

    Args:
        correlation_matrix (pd.DataFrame): Correlation matrix to visualize
        title (str): Plot title
        save_path (Optional[str]): Path to save the plot
        figsize (Tuple[int, int]): Figure size
        cmap (str): Colormap for the heatmap

    Example:
        >>> corr_matrix = calculate_correlation_matrix(daily_returns)
        >>> plot_correlation_heatmap(corr_matrix)

    Notes:
        - Red colors indicate positive correlation
        - Blue colors indicate negative correlation
        - Diagonal is always dark red (correlation = 1)
    """
    #
    # Implementation:
    # 1. Create figure: plt.figure(figsize=figsize)
    # 2. Optional: create upper-triangular mask to avoid duplicate display
    #    - mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    # 3. Plot heatmap with seaborn:
    #    - sns.heatmap(correlation_matrix, mask=mask, cmap=cmap, ...)
    #    - set center=0 for neutral zero
    #    - set square=True for square cells
    # 4. Add title and labels:
    #    - plt.title(), plt.xlabel(), plt.ylabel()
    #    - rotate x-axis labels for readability
    # 5. Save and show figure
    #
    # No return value; show heatmap directly

    # ==== Adjust figure size for large matrices ====
    # More stocks = larger figure needed for readability
    if not isinstance(correlation_matrix, pd.DataFrame):
        raise TypeError("correlation_matrix must be a pandas DataFrame")

    # Basic shape and squareness checks
    n_rows, n_cols = correlation_matrix.shape
    if n_rows != n_cols:
        raise ValueError("correlation_matrix must be square")

    # Adaptive figure size for large universes
    n_stocks = n_rows
    if n_stocks > 20:
        figsize = (
            max(figsize[0], int(n_stocks * 0.5)),
            max(figsize[1], int(n_stocks * 0.4)),
        )

    # Build figure/axes
    fig, ax = plt.subplots(figsize=figsize)

    # Whether to annotate depends on size (avoid clutter)
    annot_on = n_stocks <= 10

    # Draw heatmap
    sns.heatmap(
        correlation_matrix,
        annot=annot_on,
        fmt=".2f",
        cmap=cmap,
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Correlation Coefficient"},
        ax=ax,
    )

    # Titles and labels
    ax.set_title(title, fontsize=14, fontweight="bold", pad=20)

    ax.set_xlabel("Stock Symbol", fontsize=11)

    ax.set_ylabel("Stock Symbol", fontsize=11)

    # Rotate x-labels for readability
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    # Summary statistics from the upper triangle excluding diagonal
    corr_values = correlation_matrix.values
    tri_i, tri_j = np.triu_indices_from(corr_values, k=1)

    off_diag = corr_values[tri_i, tri_j]
    stats_text = (
        f"Average Correlation: {off_diag.mean():.3f}\n"
        f"Median Correlation: {np.median(off_diag):.3f}\n"
        f"Max Correlation: {off_diag.max():.3f}\n"
        f"Min Correlation: {off_diag.min():.3f}"
    )

    # Stats text box to the right of the heatmap
    plt.text(
        1.15,
        0.5,
        stats_text,
        transform=ax.transAxes,
        va="center",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        fontsize=10,
    )

    # Layout and save/show
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    plt.show()


def plot_rolling_correlation_analysis(
    daily_returns: pd.DataFrame,
    stock_pairs: List[Tuple[str, str]],
    window: int = 60,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (15, 10),
) -> Dict[Tuple[str, str], pd.Series]:
    """
    Analyze and visualize rolling correlations for multiple stock pairs.

    This function calculates and plots rolling correlations for specified
    stock pairs to show how relationships change over time.

    Args:
        daily_returns (pd.DataFrame): DataFrame with daily returns
        stock_pairs (List[Tuple[str, str]]): List of stock pairs to analyze
        window (int): Rolling window size
        save_path (Optional[str]): Path to save the plot
        figsize (Tuple[int, int]): Figure size

    Returns:
        Dict[Tuple[str, str], pd.Series]: Dictionary of rolling correlation series

    Example:
        >>> stock_pairs = [('STOCK_1', 'STOCK_2'), ('STOCK_3', 'STOCK_4')]
        >>> rolling_corrs = plot_rolling_correlation_analysis(daily_returns, stock_pairs)
    """
    #
    # Implementation:
    # 1. Validate stock pairs exist in data
    # 2. Compute rolling correlation for each pair:
    #    - Use implemented calculate_rolling_correlation()
    # 3. Create subplot layout:
    #    - Determine n_rows, n_cols
    #    - Use plt.subplots() to create subplots
    # 4. Plot each pair's rolling correlation:
    #    - ax.plot() time series
    #    - Add zero line and mean line as references
    #    - Set y-limits to (-1.1, 1.1)
    # 5. Add titles, labels, legend, grid
    # 6. Hide extra subplots
    # 7. Save and show figure
    #
    # Expected output: Dict[Tuple[pair], Series[rolling_correlation]]

    # Validate inputs
    if not isinstance(daily_returns, pd.DataFrame):
        raise TypeError("daily_returns must be a pandas DataFrame")

    # Validate columns exist
    missing_cols = {c for pair in stock_pairs for c in pair} - set(
        daily_returns.columns
    )
    if missing_cols:
        raise ValueError(f"Missing columns in daily_returns: {sorted(missing_cols)}")

    # Compute rolling correlations
    rolling_corrs: Dict[Tuple[str, str], pd.Series] = {}
    for a, b in stock_pairs:
        # Prefer an existing helper if present; otherwise, use pandas Rolling.corr

        try:
            series = calculate_rolling_correlation(
                daily_returns[a], daily_returns[b], window=window
            )  # type: ignore

        except NameError:
            series = (
                daily_returns[a].rolling(window=window).corr(daily_returns[b])
            )  # pandas Rolling.corr
        rolling_corrs[(a, b)] = series

    # Determine subplot grid
    n = len(stock_pairs)
    if n == 0:
        # Nothing to plot; return early

        return rolling_corrs

    n_cols = 3 if n >= 3 else n
    n_rows = int(np.ceil(n / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    axes_flat = axes.ravel()

    # Plot each pair
    for idx, ((a, b), series) in enumerate(rolling_corrs.items()):
        ax = axes_flat[idx]
        ax.plot(
            series.index, series.values, label="Rolling corr", color="tab:blue", lw=1.5
        )
        ax.axhline(0.0, color="gray", lw=1.0, ls="--", label="Zero")
        mean_val = float(series.mean(skipna=True)) if len(series) else 0.0
        ax.axhline(
            mean_val, color="tab:red", lw=1.0, ls=":", label=f"Mean={mean_val:.3f}"
        )

        ax.set_ylim(-1.1, 1.1)
        ax.set_title(f"{a} vs {b} (window={window})", fontsize=11)

        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")

    # Hide extra subplots if any
    for j in range(idx + 1, n_rows * n_cols):
        axes_flat[j].set_visible(False)

    fig.suptitle("Rolling Correlation Analysis", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    plt.show()

    return rolling_corrs


def analyze_correlation_structure(
    correlation_matrix: pd.DataFrame, threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Analyze the correlation structure of the stock universe.

    This function provides insights into the correlation patterns
    among stocks, including clustering and distribution analysis.

    Args:
        correlation_matrix (pd.DataFrame): Correlation matrix to analyze
        threshold (float): Correlation threshold for high correlation pairs

    Returns:
        Dict[str, Any]: Dictionary containing correlation analysis results

    Example:
        >>> corr_matrix = calculate_correlation_matrix(daily_returns)
        >>> analysis = analyze_correlation_structure(corr_matrix)
        >>> print(f"Average correlation: {analysis['avg_correlation']:.4f}")
    """
    #
    # Implementation:
    # 1. Extract off-diagonal correlation values:
    #    - Use np.eye() to create diagonal mask
    #    - Extract off-diagonal elements
    # 2. Compute basic statistics:
    #    - mean, median, std, min, max
    # 3. Identify high-correlation pairs:
    #    - Iterate upper triangle
    #    - Find pairs with abs(corr) >= threshold
    # 4. Distribution characteristics:
    #    - Positive vs negative proportions
    #    - Count and ratio of high-corr pairs
    # 5. Quantiles
    # 6. Return result dictionary
    #
    # Expected output: Dict with correlation structure metrics
    if not isinstance(correlation_matrix, pd.DataFrame):
        raise TypeError("correlation_matrix must be a pandas DataFrame")
    vals = correlation_matrix.values
    n = vals.shape[0]
    if n != vals.shape[1]:
        raise ValueError("correlation_matrix must be square")
    labels = list(correlation_matrix.index)
    if list(correlation_matrix.columns) != labels:
        raise ValueError(
            "correlation_matrix must have identical index and columns in the same order"
        )

    # Off-diagonal values via identity mask (exclude diagonal 1.0s)
    diag_mask = np.eye(n, dtype=bool)
    off_diag = vals[~diag_mask]

    # Basic statistics
    avg = float(off_diag.mean()) if off_diag.size else float("nan")
    med = float(np.median(off_diag)) if off_diag.size else float("nan")
    std = float(off_diag.std(ddof=0)) if off_diag.size else float("nan")
    vmin = float(off_diag.min()) if off_diag.size else float("nan")
    vmax = float(off_diag.max()) if off_diag.size else float("nan")

    # Unique pairs from upper triangle (exclude diagonal)
    tri_i, tri_j = np.triu_indices_from(vals, k=1)
    high_pairs_dicts = []
    for i, j in zip(tri_i, tri_j):
        cij = float(vals[i, j])
        if abs(cij) >= threshold:
            high_pairs_dicts.append(
                {"stock1": labels[i], "stock2": labels[j], "correlation": cij}
            )
    # Sort by absolute correlation descending
    high_pairs_dicts.sort(key=lambda d: abs(d["correlation"]), reverse=True)

    # Distribution: force 100% by assigning zeros to the nonnegative group
    total_pairs = off_diag.size
    pos_prop = float((off_diag >= 0).sum()) / total_pairs if total_pairs else 0.0
    neg_prop = float((off_diag < 0).sum()) / total_pairs if total_pairs else 0.0
    pct_positive_corr = pos_prop * 100.0
    pct_negative_corr = neg_prop * 100.0

    # High-corr counts and percentage over unique pairs
    unique_pairs_total = n * (n - 1) / 2
    n_high_corr_pairs = len(high_pairs_dicts)
    pct_high_corr = (
        (n_high_corr_pairs / unique_pairs_total * 100.0)
        if unique_pairs_total > 0
        else 0.0
    )

    # Quantiles
    quantiles = {}
    if off_diag.size:
        for q in (0.10, 0.25, 0.50, 0.75, 0.90):
            quantiles[f"q{int(q * 100)}"] = float(np.quantile(off_diag, q))
    else:
        quantiles = {
            "q10": float("nan"),
            "q25": float("nan"),
            "q50": float("nan"),
            "q75": float("nan"),
            "q90": float("nan"),
        }

    return {
        "n_stocks": n,
        "n_pairs": int(total_pairs),
        "avg_correlation": avg,
        "median_correlation": med,
        "std_correlation": std,
        "min_correlation": vmin,
        "max_correlation": vmax,
        "threshold": threshold,
        "high_corr_pairs": high_pairs_dicts,
        "n_high_corr_pairs": n_high_corr_pairs,
        "pct_high_corr": pct_high_corr,
        "positive_proportion": pos_prop,
        "negative_proportion": neg_prop,
        "pct_positive_corr": pct_positive_corr,
        "pct_negative_corr": pct_negative_corr,
        **quantiles,
    }


def plot_correlation_distribution(
    correlation_matrix: pd.DataFrame,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8),
) -> None:
    """
    Plot the distribution of pairwise correlations.

    Args:
        correlation_matrix (pd.DataFrame): Correlation matrix to analyze
        save_path (Optional[str]): Path to save the plot
        figsize (Tuple[int, int]): Figure size
    """
    #
    # Implementation:
    # 1. Extract off-diagonal correlation values:
    #    - Use diagonal mask to drop diagonal entries
    # 2. Create 1x2 subplot layout:
    #    - Left: histogram of correlation distribution
    #    - Right: boxplot summary
    # 3. Plot histogram:
    #    - plt.hist()
    #    - Add mean/median reference lines
    #    - Add legend and labels
    # 4. Plot boxplot:
    #    - plt.boxplot()
    # 5. Add stats textbox: count, mean, std, min, max
    # 6. Save and show
    #
    # No return value; show the distribution plots

    if not isinstance(correlation_matrix, pd.DataFrame):
        raise TypeError("correlation_matrix must be a pandas DataFrame")

    vals = correlation_matrix.values
    n = vals.shape[0]
    if vals.shape[0] != vals.shape[1]:
        raise ValueError("correlation_matrix must be square")

    # Off-diagonal extraction
    mask = ~np.eye(n, dtype=bool)
    off_diag = vals[mask]

    mean_val = float(off_diag.mean())
    median_val = float(np.median(off_diag))
    std_val = float(off_diag.std(ddof=0))
    vmin = float(off_diag.min())
    vmax = float(off_diag.max())
    count = off_diag.size

    fig, (ax_hist, ax_box) = plt.subplots(1, 2, figsize=figsize)

    # Histogram
    ax_hist.hist(off_diag, bins=30, color="tab:blue", alpha=0.7, edgecolor="white")
    ax_hist.axvline(
        mean_val, color="tab:red", ls="--", lw=1.5, label=f"Mean={mean_val:.3f}"
    )
    ax_hist.axvline(
        median_val, color="tab:green", ls="-.", lw=1.5, label=f"Median={median_val:.3f}"
    )
    ax_hist.set_title("Correlation Distribution", fontsize=12)
    ax_hist.set_xlabel("Correlation")
    ax_hist.set_ylabel("Frequency")
    ax_hist.grid(True, alpha=0.3)
    ax_hist.legend(fontsize=9)

    # Boxplot
    ax_box.boxplot(
        off_diag,
        vert=True,
        labels=["Corr"],
        patch_artist=True,
        boxprops=dict(facecolor="wheat", alpha=0.7),
    )
    ax_box.set_title("Correlation Boxplot", fontsize=12)
    ax_box.grid(True, axis="y", alpha=0.3)

    # Stats textbox on the right subplot
    stats_text = (
        f"Count: {count}\n"
        f"Mean: {mean_val:.3f}\n"
        f"Median: {median_val:.3f}\n"
        f"Std: {std_val:.3f}\n"
        f"Min: {vmin:.3f}\n"
        f"Max: {vmax:.3f}"
    )

    ax_box.text(
        1.05,
        0.5,
        stats_text,
        transform=ax_box.transAxes,
        va="center",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    fig.suptitle("Pairwise Correlation Distribution", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    plt.show()


# Example usage and testing functions
def main():
    """
    Main function to demonstrate the usage of correlation analysis functions.

    This function provides examples of how to use the implemented functions
    and can be used for testing purposes.
    """
    print("Task 3: Cross-Sectional Analysis")
    print("=" * 50)

    print("Functions implemented:")
    print("1. calculate_correlation_matrix() - Calculate correlation matrix")
    print("2. calculate_rolling_correlation() - Rolling correlation for stock pairs")
    print("3. plot_correlation_heatmap() - Visualize correlation matrix")
    print("4. plot_rolling_correlation_analysis() - Rolling correlation analysis")
    print("5. analyze_correlation_structure() - Correlation structure analysis")
    print("6. plot_correlation_distribution() - Correlation distribution plots")

    print("\nExample usage:")
    print("""
    # Calculate daily returns first
    # daily_returns = daily_data.pct_change().dropna()
    
    # Calculate correlation matrix
    # corr_matrix = calculate_correlation_matrix(daily_returns)
    
    # Visualize correlation matrix
    # plot_correlation_heatmap(corr_matrix)
    
    # Analyze rolling correlations
    # stock_pairs = [('STOCK_1', 'STOCK_2'), ('STOCK_3', 'STOCK_4')]
    # rolling_corrs = plot_rolling_correlation_analysis(daily_returns, stock_pairs)
    
    # Analyze correlation structure
    # analysis = analyze_correlation_structure(corr_matrix)
    # plot_correlation_distribution(corr_matrix)
    """)


if __name__ == "__main__":
    main()
