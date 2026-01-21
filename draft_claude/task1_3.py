# Task 1.3: Correlation Analysis
# File: src/part1_data_analysis/task3_correlation.py


def calculate_correlation_matrix(daily_returns: pd.DataFrame, method: str = 'pearson') -> pd.DataFrame:
    """
    Calculate pairwise correlation matrix of stock returns.
    
    Correlation analysis is fundamental for:
    - Portfolio diversification (seek low/negative correlations)
    - Risk management (correlated positions increase risk)
    - Pairs trading strategies (find highly correlated pairs)
    - Understanding market structure and sector relationships
    
    Implementation Points:
    1. Use pandas corr() function with specified method
    2. Handle missing data appropriately (pairwise deletion)
    3. Ensure symmetric matrix with diagonal = 1.0
    4. Support different correlation methods (pearson, spearman, kendall)
    
    Args:
        daily_returns: DataFrame with daily returns
        method: Correlation method ('pearson', 'spearman', 'kendall')
                - Pearson: measures linear relationships (most common)
                - Spearman: measures monotonic relationships (rank-based)
                - Kendall: measures ordinal association (robust to outliers)
        
    Returns:
        DataFrame containing correlation matrix
    """
    # Validate correlation method
    valid_methods = ['pearson', 'spearman', 'kendall']
    if method not in valid_methods:
        raise ValueError(f"Method must be one of {valid_methods}")
    
    # Find return column
    return_cols = [col for col in daily_returns.columns if 'return' in col.lower()]
    if not return_cols:
        raise ValueError("No return columns found in data")
    return_col = return_cols[0]
    
    if isinstance(daily_returns.index, pd.MultiIndex):
        # ==== Reshape data for correlation calculation ====
        # Unstack converts MultiIndex to wide format:
        # Before: (timestamp, symbol) -> return
        # After: timestamp as index, symbols as columns
        returns_wide = daily_returns[return_col].unstack(level=1)
        
        # Calculate pairwise correlation matrix
        # min_periods=30 requires at least 30 overlapping observations
        # This prevents unreliable correlations from too few data points
        # Pairwise deletion: uses all available data for each pair
        correlation_matrix = returns_wide.corr(method=method, min_periods=30)
        
    else:
        # Single stock case - correlation with itself is 1.0
        correlation_matrix = pd.DataFrame([[1.0]], 
                                         columns=['Single Stock'], 
                                         index=['Single Stock'])
    
    # Note: Correlation matrix properties:
    # - Symmetric: corr(A,B) = corr(B,A)
    # - Diagonal = 1.0: corr(A,A) = 1.0
    # - Values in range [-1, 1]
    
    return correlation_matrix


def calculate_rolling_correlation(stock1_returns: pd.Series, stock2_returns: pd.Series, window: int = 60, min_periods: Optional[int] = None) -> pd.Series:
    """
    Calculate rolling correlation between two stocks.
    
    Rolling correlation reveals:
    - How stock relationships change over time
    - Market regime changes (correlations increase during crises)
    - Effectiveness of diversification strategies
    - Opportunities for pairs trading (when correlation breaks down)
    
    Implementation Points:
    1. Align two return series by index
    2. Use pandas rolling correlation function
    3. Set appropriate min_periods parameter
    4. Return time series of correlation coefficients
    
    Args:
        stock1_returns: Return series for first stock
        stock2_returns: Return series for second stock
        window: Rolling window size (e.g., 60 days)
        min_periods: Minimum number of observations required (default: window//2)
        
    Returns:
        Series with rolling correlation values
    """
    # Set default min_periods
    # Using window//2 allows earlier estimates with partial windows
    # Must be at least 10 to get meaningful correlation
    if min_periods is None:
        min_periods = max(window // 2, 10)
    
    # ==== Align the two series by index ====
    # This ensures we're comparing returns from the same time periods
    # Missing values in either series will be handled by rolling.corr()
    aligned_data = pd.DataFrame({
        'stock1': stock1_returns,
        'stock2': stock2_returns
    })
    
    # ==== Calculate rolling correlation ====
    # This computes correlation over a sliding window
    # At each time t: correlation of returns from t-window+1 to t
    # Formula: ρ(X,Y) = Cov(X,Y) / (σ_X × σ_Y)
    rolling_corr = aligned_data['stock1'].rolling(window=window, min_periods=min_periods).corr(aligned_data['stock2'])
    
    # Name the series for clarity
    rolling_corr.name = f'rolling_correlation_{window}'
    
    # Note: Correlation interpretation:
    # ρ = 1.0: Perfect positive correlation (move together)
    # ρ = 0.0: No linear relationship
    # ρ = -1.0: Perfect negative correlation (move opposite)
    # |ρ| > 0.7: Strong correlation
    # |ρ| < 0.3: Weak correlation
    
    return rolling_corr


def plot_correlation_heatmap(correlation_matrix: pd.DataFrame, title: str = "Stock Returns Correlation Matrix", cmap: str = 'RdBu_r', figsize: tuple = (12, 10), save_path: Optional[str] = None) -> None:
    """
    Create correlation matrix heatmap visualization.
    
    Heatmap visualization makes it easy to:
    - Identify clusters of highly correlated stocks (sectors)
    - Spot diversification opportunities (blue regions)
    - Detect anomalous correlations
    - Understand market structure
    
    Implementation Points:
    1. Use seaborn heatmap function
    2. Apply appropriate color scheme and formatting
    3. Add title and axis labels
    4. Handle large matrices with proper scaling
    
    Args:
        correlation_matrix: DataFrame containing correlation values
        title: Plot title
        cmap: Colormap name ('RdBu_r' = red-white-blue reversed)
              - Red = negative correlation
              - White = zero correlation
              - Blue = positive correlation
        figsize: Figure size (width, height)
        save_path: Path to save the plot
    """
    # ==== Adjust figure size for large matrices ====
    # More stocks = larger figure needed for readability
    n_stocks = len(correlation_matrix)
    if n_stocks > 20:
        figsize = (max(12, n_stocks * 0.5), max(10, n_stocks * 0.4))
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # ==== Create heatmap ====
    # seaborn heatmap provides rich visualization options
    sns.heatmap(correlation_matrix, 
                annot=n_stocks <= 10,  # Only show numbers if not too crowded
                fmt='.2f',              # Format: 2 decimal places
                cmap=cmap,              # Color scheme
                center=0,               # White color at zero correlation
                vmin=-1,                # Minimum correlation value
                vmax=1,                 # Maximum correlation value
                square=True,            # Make cells square-shaped
                linewidths=0.5,         # Grid lines between cells
                cbar_kws={"shrink": 0.8, "label": "Correlation Coefficient"},
                ax=ax)
    
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Stock Symbol', fontsize=11)
    ax.set_ylabel('Stock Symbol', fontsize=11)
    
    # Rotate labels for better readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # ==== Calculate and display summary statistics ====
    # Extract correlation values from upper triangle (excluding diagonal)
    # np.triu_indices_from gets indices of upper triangle
    # k=1 excludes the diagonal (which is always 1.0)
    corr_values = correlation_matrix.values
    off_diagonal = corr_values[np.triu_indices_from(corr_values, k=1)]
    
    # Summary statistics help understand overall correlation structure
    stats_text = f'Average Correlation: {off_diagonal.mean():.3f}\n'
    stats_text += f'Median Correlation: {np.median(off_diagonal):.3f}\n'
    stats_text += f'Max Correlation: {off_diagonal.max():.3f}\n'
    stats_text += f'Min Correlation: {off_diagonal.min():.3f}'
    
    # Add text box with statistics
    # transform=ax.transAxes uses relative coordinates (0-1)
    plt.text(1.15, 0.5, stats_text, transform=ax.transAxes,
            verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            fontsize=10)
    
    # Interpretation guide:
    # - High average correlation: stocks move together (low diversification)
    # - Low average correlation: more diversification potential
    # - Market stress increases correlations (all stocks fall together)
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()
