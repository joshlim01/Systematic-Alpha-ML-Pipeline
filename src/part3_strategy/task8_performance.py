"""
Task 8: Performance Evaluation & Tearsheet Generation

Minimal performance metrics and simple report helpers to evaluate backtest
results produced by Task 7. Focus on essential metrics and a compact API
that is easy to use in examples and tests.

"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import warnings
import sys

# Ensure '/content/' is in sys.path to find the 'src' package
# This is necessary if the working directory is not '/content/' or if 'src' isn't being found automatically.
if "/content/" not in sys.path:
    sys.path.insert(0, "/content/")

# Define ANNUALIZATION_FACTOR here for use in metrics
ANNUALIZATION_FACTOR = 252  # Assuming 252 trading days in a year


def calculate_performance_metrics(returns_series: pd.Series) -> Dict[str, float]:
    """
    Calculate key performance metrics for a return series.

    Args:
        returns_series (pd.Series): Strategy returns per period

    Returns:
        Dict[str, float]: Metrics such as total_return, sharpe_ratio, max_drawdown
    """
    #
    # Implementation hints for performance metrics:
    # 1. Preprocess: remove NaNs via returns_series.dropna()
    rets = returns_series.dropna()
    if rets.empty:
        warnings.warn("Input returns series is empty after dropping NaNs.", UserWarning)
        return {
            "total_return": 0.0,
            "annualized_return": 0.0,
            "annualized_volatility": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "sortino_ratio": 0.0,
            "win_rate": 0.0,
            "profit_loss_ratio": 0.0,
        }
    # 2. Return metrics:
    #    - total return: (1 + r).prod() - 1
    total_return = (1 + rets).prod() - 1

    #    - annualized return: (1 + r.mean()) ** 252 - 1  (assume 252 trading days)
    mean_return = rets.mean()
    annualized_return = (1 + mean_return) ** ANNUALIZATION_FACTOR - 1

    # 3. Risk metrics:
    #    - annualized volatility: r.std() * sqrt(252)
    volatility = rets.std()
    annualized_volatility = volatility * np.sqrt(ANNUALIZATION_FACTOR)

    #    - max drawdown: max((running peak - cumulative) / running peak)
    cumulative = (1.0 + rets).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()  # Most negative value

    # 4. Risk-adjusted return:
    #    - Sharpe ratio: annualized return / annualized volatility
    if annualized_volatility > 1e-9:
        sharpe_ratio = annualized_return / annualized_volatility
    else:
        sharpe_ratio = 0.0

    # Sortino Ratio: Ann. Return / Ann. Downside Deviation
    negative_rets = rets[rets < 0]
    if not negative_rets.empty:
        # Downside deviation calculation
        downside_std = negative_rets.std()
        annualized_downside = downside_std * np.sqrt(ANNUALIZATION_FACTOR)

        if annualized_downside > 1e-9:
            sortino_ratio = annualized_return / annualized_downside
        else:
            # If downside risk is 0 but return is positive, ratio is technically infinite
            sortino_ratio = float("inf") if annualized_return > 0 else 0.0
    else:
        # No negative returns implies 0 downside risk
        sortino_ratio = float("inf") if annualized_return > 0 else 0.0

    # Additional Metrics (Win Rate & P/L Ratio)
    winning_periods = (rets > 0).sum()
    losing_periods = (rets < 0).sum()
    total_periods = len(rets)

    win_rate = winning_periods / total_periods if total_periods > 0 else 0.0

    avg_win = rets[rets > 0].mean() if winning_periods > 0 else 0.0
    avg_loss = abs(rets[rets < 0].mean()) if losing_periods > 0 else 0.0

    if avg_loss > 1e-9:
        profit_loss_ratio = avg_win / avg_loss
    else:
        profit_loss_ratio = float("inf") if avg_win > 0 else 0.0

    # 5. Build result dict:
    #    - Include total_return, annualized_return, annualized_volatility
    #    - sharpe_ratio, max_drawdown, turnover, etc.
    #
    # Expected output: Dict[str, float] containing all key metrics

    sortino_safe = 999.0 if sortino_ratio == float("inf") else float(sortino_ratio)
    pl_ratio_safe = (
        999.0 if profit_loss_ratio == float("inf") else float(profit_loss_ratio)
    )

    return {
        "total_return": float(total_return),
        "annualized_return": float(annualized_return),
        "annualized_volatility": float(annualized_volatility),
        "sharpe_ratio": float(sharpe_ratio),
        "sortino_ratio": sortino_safe,
        "max_drawdown": float(max_drawdown),
        "win_rate": float(win_rate),
        "profit_loss_ratio": pl_ratio_safe,
    }

    # raise NotImplementedError("Please implement performance metrics calculation logic")


def compare_with_benchmarks(
    strategy_returns: pd.Series, benchmark_returns: pd.Series
) -> Dict[str, float]:
    """
    Compare strategy with a benchmark using simple metrics.

    Args:
        strategy_returns (pd.Series): Strategy returns
        benchmark_returns (pd.Series): Benchmark returns

    Returns:
        Dict[str, float]: Comparison metrics
    """
    #
    # Benchmark comparison implementation hints:
    # 1. Align and clean data:
    #    - Drop NaNs in strategy returns
    strat = strategy_returns.dropna()
    #    - Reindex benchmark to strategy index: benchmark_returns.reindex(s.index)
    #    - Ensure equal lengths and sufficient data
    bench = benchmark_returns.reindex(strat.index).fillna(0.0)

    if strat.empty or len(strat) < 2:
        warnings.warn("Insufficient data for benchmark comparison.", UserWarning)
        return {
            "information_ratio": 0.0,
            "tracking_error": 0.0,
            "beta": 0.0,
            "correlation": 0.0,
            "excess_return": 0.0,
        }
    # 2. Excess return: excess = strategy_returns - benchmark_returns
    excess = strat - bench
    excess_mean = excess.mean()

    # Annualized excess return
    # Using geometric annualization for consistency with other metrics
    annualized_excess_return = (1 + excess_mean) ** ANNUALIZATION_FACTOR - 1

    # 3. Information ratio:
    #    - tracking_error = excess.std() * sqrt(252)
    #    - IR = annualized excess return / tracking_error
    tracking_error = excess.std() * np.sqrt(ANNUALIZATION_FACTOR)

    if tracking_error > 1e-9:
        information_ratio = annualized_excess_return / tracking_error
    else:
        information_ratio = 0.0
    # 4. Correlation: strategy_returns.corr(benchmark_returns)
    if bench.var() > 1e-9:
        covariance = strat.cov(bench)
        variance_bench = bench.var()
        beta = covariance / variance_bench
    else:
        beta = 0.0

    correlation = strat.corr(bench)

    # 5. Return a metrics dict
    #
    # Expected output: Dict[str, float] containing information_ratio, correlation, etc.
    return {
        "information_ratio": float(information_ratio),
        "tracking_error": float(tracking_error),
        "beta": float(beta),
        "correlation": float(correlation),
        "excess_return": float(
            annualized_excess_return
        ),  # Renamed to standard key per Task 3.2.2
    }


# raise NotImplementedError("Please implement benchmark comparison logic")


def generate_performance_report(strategy_results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create a compact performance report dictionary from Task 7 results.

    Args:
        strategy_results (Dict[str, Any]): Output of Task 7 backtest

    Returns:
        Dict[str, Any]: Report with metrics and final nav
    """
    #
    # Report generation implementation hints:
    # 1. Extract from backtest results:
    #    - returns = strategy_results.get("returns", ...)
    #    - nav = strategy_results.get("nav", ...)
    #    - optionally weights history, trade log, etc.

    returns = strategy_results.get("returns", pd.Series())
    nav = strategy_results.get("nav", pd.Series())
    turnover = strategy_results.get("turnover", pd.Series())
    tx_costs = strategy_results.get("transaction_costs", pd.Series())
    trade_log = strategy_results.get("trade_log", [])

    if returns.empty:
        return {"error": "No returns data available for report generation"}

    # 2. Call performance calculation:
    #    - use calculate_performance_metrics()
    metrics = calculate_performance_metrics(returns)

    # 3. Construct report:
    #    - include metrics dict
    #    - final nav: nav.iloc[-1]
    #    - number of periods: len(returns)
    #    - other summary info

    final_nav = float(nav.iloc[-1]) if not nav.empty else 1.0
    num_periods = len(returns)
    total_turnover = float(turnover.sum()) if not turnover.empty else 0.0
    total_tx_costs = float(tx_costs.sum()) if not tx_costs.empty else 0.0
    avg_turnover = float(turnover.mean()) if not turnover.empty else 0.0
    num_trades = len(trade_log)

    # 4. Return the report dict
    #
    # Expected output: Dict[str, Any] containing a complete performance report
    report = {
        "metrics": metrics,
        "summary": {
            "final_nav": final_nav,
            "num_periods": num_periods,
            "total_turnover": total_turnover,
            "average_turnover_per_period": avg_turnover,
            "total_transaction_costs": total_tx_costs,
            "num_trades": num_trades,
            "start_date": str(returns.index[0]) if not returns.empty else None,
            "end_date": str(returns.index[-1]) if not returns.empty else None,
        },
        "time_series_info": {
            "returns_len": len(returns),
            "nav_len": len(nav),
        },
    }

    return report

    # raise NotImplementedError("Please implement performance report generation logic")


# Minimal demo
if __name__ == "__main__":
    # Corrected imports based on the file structure and sys.path modification
    from src.data_loader import DataLoader
    from src.part3_strategy.task7_backtest import (
        LongShortStrategy,
        MultiPairStatArbBacktester,
    )

    loader = DataLoader()
    data_5m = loader.load_5min_data()
    prices = data_5m.xs("close_px", axis=1, level=1)
    rets = prices.pct_change().fillna(0.0)

    # Example 1: Use optimized parameters for better performance
    # - Longer rebalance period reduces turnover and transaction costs
    # - Moderate quantiles provide better diversification
    # - Lower transaction cost assumption for 5-minute data

    strat = LongShortStrategy(
        signal_type="macd",
        rebalance_periods=48,  # Rebalance every 48 periods (4 hours for 5-min data)
        long_quantile=0.2,  # Top 20% to long
        short_quantile=0.2,  # Bottom 20% to short
        transaction_cost=0.0001,  # Lower cost for high-frequency
        signal_params={"fast": 8, "slow": 21, "signal": 9},  # Faster MACD for intraday
    )
    results = strat.backtest(returns=rets, prices=prices)
    report = generate_performance_report(results)
    # Print formatted report
    print("\n" + "=" * 60)
    print("PERFORMANCE REPORT: MACD")
    print("=" * 60)

    print("\n--- Performance Metrics ---")
    metrics = report.get("metrics", {})
    print(f"Total Return:           {metrics.get('total_return', 0)*100:>8.2f}%")
    print(f"Annualized Return:     {metrics.get('annualized_return', 0)*100:>8.2f}%")
    print(
        f"Annualized Volatility: {metrics.get('annualized_volatility', 0)*100:>8.2f}%"
    )
    print(f"Sharpe Ratio:          {metrics.get('sharpe_ratio', 0):>8.3f}")
    print(f"Sortino Ratio:         {metrics.get('sortino_ratio', 0):>8.3f}")
    print(f"Max Drawdown:          {metrics.get('max_drawdown', 0)*100:>8.2f}%")
    print(f"Win Rate:              {metrics.get('win_rate', 0)*100:>8.2f}%")
    print(f"Profit/Loss Ratio:     {metrics.get('profit_loss_ratio', 0):>8.3f}")

    print("\n--- Summary Statistics ---")
    summary = report.get("summary", {})
    print(f"Final NAV:              {summary.get('final_nav', 0):>8.4f}")
    print(f"Number of Periods:      {summary.get('num_periods', 0):>8}")
    print(f"Total Turnover:         {summary.get('total_turnover', 0):>8.2f}")
    print(
        f"Avg Turnover/Period:    {summary.get('average_turnover_per_period', 0):>8.4f}"
    )
    print(f"Total Transaction Costs:{summary.get('total_transaction_costs', 0):>8.6f}")
    print(f"Number of Trades:       {summary.get('num_trades', 0):>8}")
    print(f"Start Date:             {summary.get('start_date', 'N/A'):>8}")
    print(f"End Date:               {summary.get('end_date', 'N/A'):>8}")

    print("\n" + "=" * 60)

    # Example 2: StatARB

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

    # 1. Initialize the Backtester
    backtester = MultiPairStatArbBacktester(
        prices_wide=prices,
        pairs_list=PAIRS_TO_TRADE,
        window=90,  # Longer lookback for stability
        entry_z=1.8,  # Slightly stricter entry threshold
        exit_z=0.7,  # Wider exit threshold
        max_pair_exposure=0.4,  # Max 40% capital allocated per side of a pair (80% gross exposure max)
    )
    backtest_results = backtester.backtest(initial_nav=1.0)  # Start NAV at 1.0

    report = generate_performance_report(backtest_results)

    # Print formatted report
    print("\n" + "=" * 60)
    print("PERFORMANCE REPORT: Stat ARB")
    print("=" * 60)

    print("\n--- Performance Metrics ---")
    metrics = report.get("metrics", {})
    print(f"Total Return:           {metrics.get('total_return', 0)*100:>8.2f}%")
    print(f"Annualized Return:     {metrics.get('annualized_return', 0)*100:>8.2f}%")
    print(
        f"Annualized Volatility: {metrics.get('annualized_volatility', 0)*100:>8.2f}%"
    )
    print(f"Sharpe Ratio:          {metrics.get('sharpe_ratio', 0):>8.3f}")
    print(f"Sortino Ratio:         {metrics.get('sortino_ratio', 0):>8.3f}")
    print(f"Max Drawdown:          {metrics.get('max_drawdown', 0)*100:>8.2f}%")
    print(f"Win Rate:              {metrics.get('win_rate', 0)*100:>8.2f}%")
    print(f"Profit/Loss Ratio:     {metrics.get('profit_loss_ratio', 0):>8.3f}")

    print("\n--- Summary Statistics ---")
    summary = report.get("summary", {})
    print(f"Final NAV:              {summary.get('final_nav', 0):>8.4f}")
    print(f"Number of Periods:      {summary.get('num_periods', 0):>8}")
    print(f"Total Turnover:         {summary.get('total_turnover', 0):>8.2f}")
    print(
        f"Avg Turnover/Period:    {summary.get('average_turnover_per_period', 0):>8.4f}"
    )
    print(f"Total Transaction Costs:{summary.get('total_transaction_costs', 0):>8.6f}")
    print(f"Number of Trades:       {summary.get('num_trades', 0):>8}")
    print(f"Start Date:             {summary.get('start_date', 'N/A'):>8}")
    print(f"End Date:               {summary.get('end_date', 'N/A'):>8}")

    print("\n" + "=" * 60)
