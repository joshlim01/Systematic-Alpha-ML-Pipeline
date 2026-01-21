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


def _pct_change_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Convert close prices into simple returns by period.

    Args:
        prices (pd.DataFrame): Prices `[time x symbols]`

    Returns:
        pd.DataFrame: Returns `[time x symbols]`
    """
    ret = prices.pct_change().fillna(0.0)
    return ret


from src.data_loader import DataLoader

loader = DataLoader()
data_5m = loader.load_5min_data()
prices_wide = _extract_close_prices(data_5m)
prices_wide = prices_wide.iloc[:30000, :100]
rets = _pct_change_returns(prices_wide)


############## Market Conditions and Prices
initial_prices = prices_wide.iloc[0]

# Divide every row by the initial prices. This performs element-wise
normalized_prices = prices_wide.div(initial_prices)
# 2. Calculate the Equally-Weighted Average Index
avg_index = normalized_prices.mean(axis=1)

# 3. Plot the results
plt.figure(figsize=(15, 8))

# Plot all individual normalized series
normalized_prices.plot(
    ax=plt.gca(),
    legend=False,  # Turn off the legend for all individual assets
    linewidth=1.0,
    alpha=0.2,  # High transparency to avoid visual clutter
    color="gray",  # Set color to gray for background
)

# Plot the calculated Average Index prominently
avg_index.plot(
    ax=plt.gca(),
    label="Equally-Weighted Average Index",
    linewidth=3.0,
    color="red",  # Use a distinct, strong color
)

# --- Customization ---
plt.title("Normalized Asset Prices vs. Mean Index for Stat-Arb")
plt.xlabel("Date")
plt.ylabel("Normalized Value (Starts at 1.0)")
plt.axhline(y=1.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend("", frameon=False)
plt.savefig("normalized_prices_with_mean.png")
plt.show()

################ Example 1: MACD signal-based strategy (no external predictions)
strat_sig = LongShortStrategy(
    long_quantile=0.2,
    short_quantile=0.2,
    rebalance_periods=12,
    transaction_cost=0.0005,
    max_gross_leverage=1.0,
    signal_type="bollinger",
    signal_params=dict(),
)
res_sig = strat_sig.backtest(returns=rets, prices=prices_wide, predictions=None)

nav = res_sig["nav"] - res_sig["transaction_costs"]
returns = res_sig["returns"]
turnover = res_sig["turnover"]
weight_hist = res_sig["weights"]

# NAV CURVE
plt.figure(figsize=(12, 6))
nav.plot(label="Strategy NAV", linewidth=2)
plt.axhline(y=1.0, color="gray", linestyle="--", label="Initial Value")
plt.title("Strategy Net Asset Value Over Time")
plt.xlabel("Date")
plt.ylabel("NAV")
plt.legend()
plt.grid(True)
plt.show()

# Draw Down
cumulative = nav
running_max = cumulative.expanding().max()
drawdown = (cumulative - running_max) / running_max

plt.figure(figsize=(12, 6))
drawdown.plot(color="red", linewidth=2)

plt.fill_between(drawdown.index, drawdown, 0, alpha=0.3, color="red")
plt.title("Strategy Drawdown Over Time")
plt.xlabel("Date")
plt.ylabel("Drawdown")
plt.grid(True)
plt.show()

# Returns
plt.figure(figsize=(10, 6))
returns.hist(bins=50, edgecolor="black")
plt.axvline(x=0, color="red", linestyle="--", linewidth=2)
plt.title("Distribution of Portfolio Returns")
plt.xlabel("Return")
plt.ylabel("Frequency")
plt.grid(True)
plt.show()

# Rolling Sharpe Ratio
window = 252  # 1 year rolling window
rolling_returns = returns.rolling(window).mean() * 252
rolling_vol = returns.rolling(window).std() * np.sqrt(252)
rolling_sharpe = rolling_returns / rolling_vol

plt.figure(figsize=(12, 6))
rolling_sharpe.plot(linewidth=2)
plt.axhline(y=1.0, color="green", linestyle="--", label="Sharpe = 1.0")
plt.axhline(y=0.0, color="red", linestyle="--", label="Sharpe = 0.0")
plt.title(f"Rolling {window}-Day Sharpe Ratio")
plt.xlabel("Date")
plt.ylabel("Sharpe Ratio")
plt.legend()
plt.grid(True)
plt.show()

# Turnover
plt.figure(figsize=(12, 6))
turnover.plot(linewidth=1, alpha=0.7)
plt.axhline(
    y=turnover.mean(),
    color="red",
    linestyle="--",
    label=f"Mean Turnover: {turnover.mean():.4f}",
)
plt.title("Portfolio Turnover Over Time")
plt.xlabel("Date")
plt.ylabel("Turnover")
plt.legend()
plt.grid(True)
plt.show()


# Example 2: Statistical Arb strategy
PAIRS_TO_TRADE = [
    ("STOCK_1", "STOCK_56"),
    ("STOCK_2", "STOCK_46"),
    ("STOCK_3", "STOCK_100"),
    ("STOCK_4", "STOCK_77"),
    ("STOCK_5", "STOCK_98"),
    ("STOCK_6", "STOCK_89"),
    ("STOCK_7", "STOCK_27"),
    ("STOCK_8", "STOCK_11"),
    ("STOCK_9", "STOCK_93"),
    ("STOCK_10", "STOCK_26"),
    ("STOCK_13", "STOCK_67"),
    ("STOCK_14", "STOCK_94"),
    ("STOCK_17", "STOCK_35"),
    ("STOCK_18", "STOCK_57"),
    ("STOCK_19", "STOCK_28"),
    ("STOCK_20", "STOCK_69"),
    ("STOCK_22", "STOCK_39"),
    ("STOCK_29", "STOCK_70"),
    ("STOCK_32", "STOCK_66"),
    ("STOCK_33", "STOCK_34"),
    ("STOCK_37", "STOCK_54"),
    ("STOCK_40", "STOCK_51"),
    ("STOCK_41", "STOCK_78"),
    ("STOCK_42", "STOCK_43"),
    ("STOCK_47", "STOCK_68"),
    ("STOCK_49", "STOCK_82"),
    ("STOCK_50", "STOCK_59"),
    ("STOCK_52", "STOCK_72"),
    ("STOCK_53", "STOCK_80"),
    ("STOCK_55", "STOCK_88"),
    ("STOCK_58", "STOCK_65"),
    ("STOCK_63", "STOCK_64"),
    ("STOCK_71", "STOCK_76"),
    ("STOCK_73", "STOCK_83"),
    ("STOCK_75", "STOCK_83"),
    ("STOCK_79", "STOCK_81"),
    ("STOCK_84", "STOCK_99"),
    ("STOCK_85", "STOCK_90"),
    ("STOCK_86", "STOCK_91"),
]


backtester = MultiPairStatArbBacktester(
    prices_wide=prices_wide,
    pairs_list=PAIRS_TO_TRADE,
    window=90,  # Longer lookback for stability
    entry_z=1.8,  # Slightly stricter entry threshold
    exit_z=0.7,  # Wider exit threshold
    max_pair_exposure=0.4,  # Max 40% capital allocated per side of a pair (80% gross exposure max)
)

# 2. Run the Backtest
res_sig = backtester.backtest(initial_nav=1.0)  # Start NAV at 1.0

nav = res_sig["nav"] - res_sig["transaction_costs"]
returns = res_sig["returns"]
turnover = res_sig["turnover"]
weight_hist = res_sig["weights"]


############### Example 2: Statistical arbitrage strategy
# NAV CURVE
plt.figure(figsize=(12, 6))
nav.plot(label="Strategy NAV", linewidth=2)
plt.axhline(y=1.0, color="gray", linestyle="--", label="Initial Value")
plt.title("Strategy Net Asset Value Over Time")
plt.xlabel("Date")
plt.ylabel("NAV")
plt.legend()
plt.grid(True)
plt.show()

# Draw Down
cumulative = nav
running_max = cumulative.expanding().max()
drawdown = (cumulative - running_max) / running_max

plt.figure(figsize=(12, 6))
drawdown.plot(color="red", linewidth=2)

plt.fill_between(drawdown.index, drawdown, 0, alpha=0.3, color="red")
plt.title("Strategy Drawdown Over Time")
plt.xlabel("Date")
plt.ylabel("Drawdown")
plt.grid(True)
plt.show()

# Returns
plt.figure(figsize=(10, 6))
returns.hist(bins=50, edgecolor="black")
plt.axvline(x=0, color="red", linestyle="--", linewidth=2)
plt.title("Distribution of Portfolio Returns")
plt.xlabel("Return")
plt.ylabel("Frequency")
plt.grid(True)
plt.show()

# Rolling Sharpe Ratio
window = 252  # 1 year rolling window
rolling_returns = returns.rolling(window).mean() * 252
rolling_vol = returns.rolling(window).std() * np.sqrt(252)
rolling_sharpe = rolling_returns / rolling_vol

plt.figure(figsize=(12, 6))
rolling_sharpe.plot(linewidth=2)
plt.axhline(y=1.0, color="green", linestyle="--", label="Sharpe = 1.0")
plt.axhline(y=0.0, color="red", linestyle="--", label="Sharpe = 0.0")
plt.title(f"Rolling {window}-Day Sharpe Ratio")
plt.xlabel("Date")
plt.ylabel("Sharpe Ratio")
plt.legend()
plt.grid(True)
plt.show()

# Turnover
plt.figure(figsize=(12, 6))
turnover.plot(linewidth=1, alpha=0.7)
plt.axhline(
    y=turnover.mean(),
    color="red",
    linestyle="--",
    label=f"Mean Turnover: {turnover.mean():.4f}",
)
plt.title("Portfolio Turnover Over Time")
plt.xlabel("Date")
plt.ylabel("Turnover")
plt.legend()
plt.grid(True)
plt.show()

print("\n--- Multi-Pair Backtest Summary ---")
print(f"Traded Pairs: {PAIRS_TO_TRADE}")
print(f"Final NAV Index: {nav.iloc[-1]:.4f}")
