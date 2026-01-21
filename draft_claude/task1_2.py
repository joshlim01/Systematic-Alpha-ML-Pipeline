# Task 1.2: Volatility Analysis
# File: src/part1_data_analysis/task2_volatility.py


def calculate_rolling_volatility(returns_data: pd.DataFrame, window: int = 60, annualize: bool = True) -> pd.DataFrame:
    """
    Calculate rolling volatility for each stock.
    
    Volatility is a key risk metric in finance. Rolling volatility captures
    how volatility changes over time, which is important because:
    - Volatility is not constant (violates Black-Scholes assumption)
    - High volatility periods indicate higher risk
    - Volatility clustering occurs (high vol follows high vol)
    
    Implementation Points:
    1. Use rolling window to calculate standard deviation
    2. Annualize volatility if requested (multiply by sqrt(periods))
    3. Handle missing values appropriately
    4. Return DataFrame with same structure as input
    
    Args:
        returns_data: DataFrame with return data
        window: Rolling window size (default 60 periods)
        annualize: Whether to annualize volatility
        
    Returns:
        DataFrame with rolling volatility values
    """
    # Find return column
    return_cols = [col for col in returns_data.columns if 'return' in col.lower()]
    if not return_cols:
        raise ValueError("No return columns found in data")
    return_col = return_cols[0]
    
    # ==== Determine annualization factor ====
    # Volatility scales with square root of time
    # Annual vol = Period vol × sqrt(# periods per year)
    if annualize:
        # Estimate data frequency from timestamp differences
        if isinstance(returns_data.index, pd.MultiIndex):
            # Get sample data from first stock
            sample_data = returns_data.xs(returns_data.index.get_level_values(1)[0], level=1)
            time_diff = sample_data.index[1] - sample_data.index[0]
        else:
            time_diff = returns_data.index[1] - returns_data.index[0]
        
        # Determine periods per year based on frequency
        if time_diff < pd.Timedelta(hours=1):
            # Intraday data (e.g., 5-minute bars)
            # 78 five-minute periods per day (6.5 hour trading day)
            # 252 trading days per year
            periods_per_year = 78 * 252
        else:
            # Daily data
            # 252 trading days per year (US market convention)
            periods_per_year = 252
        
        # Volatility annualization: σ_annual = σ_period × sqrt(N)
        annualization_factor = np.sqrt(periods_per_year)
    else:
        annualization_factor = 1.0
    
    # Initialize result DataFrame
    volatility = pd.DataFrame(index=returns_data.index)
    
    # ==== Calculate rolling volatility ====
    if isinstance(returns_data.index, pd.MultiIndex):
        symbols = returns_data.index.get_level_values(1).unique()
        
        # Initialize series to store volatility values
        vol_series = pd.Series(index=returns_data.index, dtype=float)
        
        # Process each stock separately to avoid cross-contamination
        for symbol in symbols:
            stock_returns = returns_data.xs(symbol, level=1)[return_col]
            
            # Calculate rolling standard deviation
            # min_periods=window//2 allows calculation with partial windows
            # This provides earlier estimates but with higher uncertainty
            rolling_std = stock_returns.rolling(window=window, min_periods=window//2).std()
            
            # Annualize if requested
            rolling_vol = rolling_std * annualization_factor
            
            # Assign to MultiIndex result
            for timestamp in rolling_vol.index:
                vol_series.loc[(timestamp, symbol)] = rolling_vol.loc[timestamp]
        
        volatility['rolling_volatility'] = vol_series
        
    else:
        # Single stock case
        stock_returns = returns_data[return_col]
        rolling_std = stock_returns.rolling(window=window, min_periods=window//2).std()
        volatility['rolling_volatility'] = rolling_std * annualization_factor
    
    return volatility


def build_equal_weight_index(returns_data: pd.DataFrame) -> pd.Series:
    """
    Construct equal-weight market index from stock returns.
    
    An equal-weight index gives each stock the same importance, unlike
    market-cap weighted indices (e.g., S&P 500). Benefits:
    - Reduces concentration risk from large-cap stocks
    - Provides better diversification
    - Serves as a neutral market benchmark
    
    Implementation Points:
    1. Calculate equal weights for all stocks (1/N)
    2. Compute weighted average returns across stocks
    3. Handle missing data by adjusting weights
    4. Return time series of index returns
    
    Args:
        returns_data: DataFrame with return data for multiple stocks
        
    Returns:
        Series with equal-weight index returns
    """
    # Find return column
    return_cols = [col for col in returns_data.columns if 'return' in col.lower()]
    if not return_cols:
        raise ValueError("No return columns found in data")
    return_col = return_cols[0]
    
    if isinstance(returns_data.index, pd.MultiIndex):
        # Unstack to get returns in wide format: rows=time, columns=stocks
        # This makes it easy to calculate cross-sectional averages
        returns_wide = returns_data[return_col].unstack(level=1)
        
        # Calculate equal-weight index returns
        # Each stock gets weight = 1/N where N = number of stocks
        # .mean(axis=1) averages across stocks (axis=1 is columns)
        # skipna=True handles missing data by reweighting remaining stocks
        # If stock A is missing, remaining stocks get 1/(N-1) weight
        index_returns = returns_wide.mean(axis=1, skipna=True)
        
    else:
        # Single stock case - the stock IS the index
        index_returns = returns_data[return_col]
    
    # Name the series for clarity
    index_returns.name = 'equal_weight_index_return'
    
    return index_returns


def plot_volatility_analysis(daily_returns: pd.DataFrame, equal_weight_index: pd.Series, sample_stocks: Optional[List[str]] = None, save_path: Optional[str] = None) -> None:
    """
    Create comprehensive volatility analysis plots.
    
    This visualization helps understand:
    - Volatility dynamics over time (clustering, regime changes)
    - Diversification benefits (index vol < average stock vol)
    - Risk characteristics of individual stocks vs market
    
    Implementation Points:
    1. Plot rolling volatility time series
    2. Compare individual stock vs index volatility
    3. Create volatility distribution histograms
    4. Add statistical annotations and insights
    
    Args:
        daily_returns: DataFrame with daily returns
        equal_weight_index: Series with equal-weight index returns
        sample_stocks: List of stock symbols to analyze
        save_path: Path to save the plot
    """
    # ==== Calculate volatilities ====
    # Calculate rolling volatility for individual stocks
    stock_volatility = calculate_rolling_volatility(daily_returns, window=60, annualize=True)
    
    # Calculate index volatility using same methodology
    # sqrt(252) annualizes daily volatility to annual
    index_vol = equal_weight_index.rolling(window=60, min_periods=30).std() * np.sqrt(252)
    
    # ==== Select sample stocks ====
    if isinstance(daily_returns.index, pd.MultiIndex):
        symbols = daily_returns.index.get_level_values(1).unique()
        if sample_stocks is None:
            # Default: select first 5 stocks for visualization
            sample_stocks = symbols[:5].tolist()
        else:
            # Filter to valid stocks only
            sample_stocks = [s for s in sample_stocks if s in symbols]
    else:
        sample_stocks = ['Single Stock']
    
    # ==== Create multi-panel figure ====
    # GridSpec allows flexible subplot sizing
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # ==== Plot 1: Rolling Volatility Time Series ====
    # This shows how volatility evolves over time
    ax1 = fig.add_subplot(gs[0, :])  # Spans both columns
    
    # Plot each stock's volatility
    for symbol in sample_stocks:
        if isinstance(daily_returns.index, pd.MultiIndex):
            stock_vol = stock_volatility.xs(symbol, level=1)['rolling_volatility']
            ax1.plot(stock_vol.index, stock_vol.values, label=symbol, alpha=0.7)
        else:
            ax1.plot(stock_volatility.index, stock_volatility['rolling_volatility'], label=symbol, alpha=0.7)
    
    # Plot index volatility for comparison
    # Index vol should be lower due to diversification
    ax1.plot(index_vol.index, index_vol.values, label='Equal-Weight Index', color='black', linewidth=2, linestyle='--')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Annualized Volatility')
    ax1.set_title('Rolling Volatility (60-day window)', fontsize=14, fontweight='bold')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    
    # ==== Plot 2: Average Volatility Comparison ====
    # Bar chart comparing average volatility levels
    ax2 = fig.add_subplot(gs[1, 0])
    
    avg_vols = []
    labels = []
    
    # Calculate average volatility for each stock
    for symbol in sample_stocks:
        if isinstance(daily_returns.index, pd.MultiIndex):
            stock_vol = stock_volatility.xs(symbol, level=1)['rolling_volatility']
            avg_vols.append(stock_vol.mean())
            labels.append(symbol)
        else:
            avg_vols.append(stock_volatility['rolling_volatility'].mean())
            labels.append(symbol)
    
    # Add index average
    avg_vols.append(index_vol.mean())
    labels.append('Index')
    
    # Color stocks differently from index
    colors = ['steelblue'] * len(sample_stocks) + ['darkred']
    ax2.barh(labels, avg_vols, color=colors, alpha=0.7, edgecolor='black')
    ax2.set_xlabel('Average Annualized Volatility')
    ax2.set_title('Average Volatility Comparison', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='x')
    
    # ==== Plot 3: Volatility Distribution ====
    # Histogram showing distribution of volatility values
    ax3 = fig.add_subplot(gs[1, 1])
    
    # Collect all stock volatility values
    all_stock_vols = []
    for symbol in sample_stocks:
        if isinstance(daily_returns.index, pd.MultiIndex):
            stock_vol = stock_volatility.xs(symbol, level=1)['rolling_volatility'].dropna()
            all_stock_vols.extend(stock_vol.values)
        else:
            all_stock_vols.extend(stock_volatility['rolling_volatility'].dropna().values)
    
    # Plot overlapping histograms
    ax3.hist(all_stock_vols, bins=50, alpha=0.7, color='steelblue', edgecolor='black', label='Individual Stocks')
    ax3.hist(index_vol.dropna().values, bins=30, alpha=0.7, color='darkred', edgecolor='black', label='Index')
    ax3.set_xlabel('Annualized Volatility')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Volatility Distribution', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # ==== Plot 4: Volatility Statistics Table ====
    # Summary statistics in tabular format
    ax4 = fig.add_subplot(gs[2, :])
    ax4.axis('off')  # Turn off axis for table
    
    # Prepare statistics data
    stats_data = []
    for symbol in sample_stocks:
        if isinstance(daily_returns.index, pd.MultiIndex):
            stock_vol = stock_volatility.xs(symbol, level=1)['rolling_volatility'].dropna()
        else:
            stock_vol = stock_volatility['rolling_volatility'].dropna()
        
        # Format as percentages for readability
        stats_data.append([
            symbol,
            f"{stock_vol.mean():.2%}",      # Mean volatility
            f"{stock_vol.std():.2%}",       # Volatility of volatility
            f"{stock_vol.min():.2%}",       # Minimum volatility
            f"{stock_vol.max():.2%}"        # Maximum volatility
        ])
    
    # Add index statistics
    index_vol_clean = index_vol.dropna()
    stats_data.append([
        'Index',
        f"{index_vol_clean.mean():.2%}",
        f"{index_vol_clean.std():.2%}",
        f"{index_vol_clean.min():.2%}",
        f"{index_vol_clean.max():.2%}"
    ])
    
    # Create table
    table = ax4.table(cellText=stats_data,
                     colLabels=['Symbol', 'Mean Vol', 'Std Vol', 'Min Vol', 'Max Vol'],
                     cellLoc='center',
                     loc='center',
                     bbox=[0.1, 0.2, 0.8, 0.6])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style the header row
    for i in range(5):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax4.set_title('Volatility Statistics Summary', fontsize=12, fontweight='bold', pad=20)
    
    plt.suptitle('Comprehensive Volatility Analysis', fontsize=16, fontweight='bold', y=0.995)
    
    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()
