"""
Task 9: Critical Analysis & Proposed Improvements

Provide simple analysis helpers to inspect strategy performance and produce
concise improvement suggestions automatically as a starting point.

"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd


def identify_drawdown_periods(nav_series: pd.Series, threshold: float = 0.05) -> List[Dict]:
    """
    Identify drawdown periods in the NAV series.
    
    Args:
        nav_series (pd.Series): Net asset value time series
        threshold (float): Minimum drawdown magnitude to report (default: 0.05 = 5%)
    
    Returns:
        List[Dict]: List of drawdown period dictionaries containing:
            - start_date: Drawdown start date
            - end_date: Drawdown end date
            - max_drawdown: Maximum drawdown magnitude
            - max_drawdown_date: Date of maximum drawdown
            - duration_days: Duration in days
            - recovery_days: Recovery time in days (None if not recovered)
    """
    if nav_series.empty or len(nav_series) < 2:
        return []
    
    # Calculate drawdown series
    running_max = nav_series.expanding().max()
    drawdown = (nav_series - running_max) / running_max
    
    # Identify periods where drawdown exceeds threshold
    in_drawdown = drawdown < -threshold
    
    drawdown_periods = []
    start_idx = None
    start_date = None
    
    for i, (date, is_dd) in enumerate(zip(nav_series.index, in_drawdown)):
        if is_dd and start_idx is None:
            # Start of new drawdown period
            start_idx = i
            start_date = date
            
        elif not is_dd and start_idx is not None:
            # End of drawdown period (recovered)
            end_date = date
            dd_slice = drawdown.iloc[start_idx:i+1]
            max_dd = float(dd_slice.min())
            max_dd_date = dd_slice.idxmin()
            
            # Calculate duration in days
            try:
                duration_days = (end_date - start_date).days
            except (TypeError, AttributeError):
                # Handle case where index is not datetime
                duration_days = i - start_idx
            
            # Calculate recovery time (from max dd to exit)
            try:
                recovery_days = (end_date - max_dd_date).days
            except (TypeError, AttributeError):
                max_dd_idx = dd_slice.index.get_loc(max_dd_date) if hasattr(dd_slice.index, 'get_loc') else 0
                recovery_days = (i - start_idx) - max_dd_idx
            
            drawdown_periods.append({
                'start_date': str(start_date),
                'end_date': str(end_date),
                'max_drawdown': max_dd,
                'max_drawdown_date': str(max_dd_date),
                'duration_days': duration_days,
                'recovery_days': recovery_days,
            })
            
            start_idx = None
            start_date = None
    
    # Handle case where still in drawdown at end of series
    if start_idx is not None:
        end_date = nav_series.index[-1]
        dd_slice = drawdown.iloc[start_idx:]
        max_dd = float(dd_slice.min())
        max_dd_date = dd_slice.idxmin()
        
        try:
            duration_days = (end_date - start_date).days
        except (TypeError, AttributeError):
            duration_days = len(nav_series) - 1 - start_idx
        
        drawdown_periods.append({
            'start_date': str(start_date),
            'end_date': str(end_date),
            'max_drawdown': max_dd,
            'max_drawdown_date': str(max_dd_date),
            'duration_days': duration_days,
            'recovery_days': None,  # Not yet recovered
        })
    
    return drawdown_periods


def _longest_streak(series: pd.Series, condition) -> int:
    """
    Find the longest consecutive streak matching a condition.
    
    Args:
        series: Series of values to check
        condition: Function that returns True/False for each value
    
    Returns:
        int: Length of longest streak
    """
    count = 0
    max_count = 0
    for val in series:
        if condition(val):
            count += 1
            max_count = max(max_count, count)
        else:
            count = 0
    return max_count


def analyze_strategy_performance(strategy_results: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyze key characteristics of the strategy performance to identify
    strengths and weaknesses.

    Args:
        strategy_results (Dict[str, Any]): Output from Task 7 backtest

    Returns:
        Dict[str, Any]: Analysis summary containing:
            - drawdown: Maximum drawdown analysis
            - streaks: Win/loss streak analysis
            - exposure: Long/short exposure analysis
            - time_series: Time series performance metrics
            - trading: Trading statistics
            - final_nav: Final portfolio value
    """
    # 1. EXTRACT DATA AND VALIDATE
    returns = strategy_results.get('returns', pd.Series())
    if isinstance(returns, pd.Series):
        returns = returns.dropna()
    else:
        returns = pd.Series(returns).dropna()
    
    nav = strategy_results.get('nav', pd.Series())
    weights = strategy_results.get('weights', pd.DataFrame())
    
    if returns.empty or len(returns) < 2:
        return {'error': 'Insufficient data for analysis'}
    
    # 2. DRAWDOWN ANALYSIS
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.expanding().max()
    drawdown = (cumulative - running_max) / running_max
    
    max_dd = float(drawdown.min())
    max_dd_date = drawdown.idxmin()
    
    # Find start of max drawdown period (peak before the trough)
    max_dd_start = running_max[:max_dd_date].idxmax()
    
    # Calculate average drawdown
    avg_drawdown = float(drawdown.mean())
    
    # Identify significant drawdown periods using the helper function
    if not nav.empty:
        drawdown_periods = identify_drawdown_periods(nav, threshold=0.05)
    else:
        # Use cumulative returns as NAV proxy
        drawdown_periods = identify_drawdown_periods(cumulative, threshold=0.05)
    
    # 3. WIN/LOSS STREAK ANALYSIS
    longest_win_streak = _longest_streak(returns, lambda x: x > 0)
    longest_loss_streak = _longest_streak(returns, lambda x: x < 0)
    
    # Count total wins and losses
    total_wins = int((returns > 0).sum())
    total_losses = int((returns < 0).sum())
    total_periods = len(returns)
    win_rate = total_wins / total_periods if total_periods > 0 else 0.0
    
    # 4. RETURN DECOMPOSITION (if weights available)
    avg_long_exposure = 0.0
    avg_short_exposure = 0.0
    turnover = 0.0
    position_concentration = 0.0
    
    if isinstance(weights, pd.DataFrame) and not weights.empty:
        # Separate long and short positions
        long_weights = weights.clip(lower=0)
        short_weights = weights.clip(upper=0)
        
        # Calculate average exposures
        avg_long_exposure = float(long_weights.sum(axis=1).mean())
        avg_short_exposure = float(abs(short_weights.sum(axis=1)).mean())
        
        # Calculate turnover (sum of absolute weight changes)
        weight_changes = weights.diff().abs()
        if len(weight_changes) > 1:
            turnover = float(weight_changes.sum(axis=1).mean())
        
        # Calculate position concentration (Herfindahl index)
        weights_squared = weights ** 2
        concentration_per_period = weights_squared.sum(axis=1)
        position_concentration = float(concentration_per_period.mean())
    
    # 5. TIME SERIES METRICS
    # Monthly aggregation
    try:
        monthly_returns = returns.resample('M').sum()
        winning_months = int((monthly_returns > 0).sum())
        total_months = len(monthly_returns)
        monthly_win_rate = winning_months / total_months if total_months > 0 else 0.0
    except (TypeError, ValueError):
        # Handle non-datetime index
        winning_months = 0
        total_months = 0
        monthly_win_rate = 0.0
    
    # Calculate profit/loss metrics
    positive_returns = returns[returns > 0]
    negative_returns = returns[returns < 0]
    
    avg_profit = float(positive_returns.mean()) if len(positive_returns) > 0 else 0.0
    avg_loss = float(negative_returns.mean()) if len(negative_returns) > 0 else 0.0
    profit_loss_ratio = abs(avg_profit / avg_loss) if avg_loss != 0 else float('inf')
    
    # Volatility metrics
    volatility = float(returns.std())
    annualized_volatility = volatility * np.sqrt(252 * 48)  # Assuming 5-min data, 48 periods/day
    
    # Rolling performance metrics
    if len(returns) >= 20:
        rolling_sharpe = returns.rolling(20).mean() / returns.rolling(20).std()
        rolling_sharpe = rolling_sharpe.dropna()
        avg_rolling_sharpe = float(rolling_sharpe.mean()) if len(rolling_sharpe) > 0 else 0.0
    else:
        avg_rolling_sharpe = 0.0
    
    # 6. CALCULATE ADDITIONAL METRICS
    total_return = float(cumulative.iloc[-1] - 1) if len(cumulative) > 0 else 0.0
    
    # Sharpe ratio approximation (assuming risk-free rate = 0)
    mean_return = float(returns.mean())
    sharpe_ratio = (mean_return / volatility) * np.sqrt(252 * 48) if volatility > 0 else 0.0
    
    # Calmar ratio (annualized return / max drawdown)
    annualized_return = total_return * (252 * 48 / len(returns)) if len(returns) > 0 else 0.0
    calmar_ratio = annualized_return / abs(max_dd) if max_dd != 0 else 0.0
    
    # 7. BUILD ANALYSIS RESULT
    analysis = {
        'drawdown': {
            'max_drawdown': max_dd,
            'max_drawdown_date': str(max_dd_date),
            'max_drawdown_start': str(max_dd_start),
            'avg_drawdown': avg_drawdown,
            'drawdown_periods': drawdown_periods,
            'num_significant_drawdowns': len(drawdown_periods),
        },
        'streaks': {
            'longest_winning_streak': int(longest_win_streak),
            'longest_losing_streak': int(longest_loss_streak),
            'total_wins': total_wins,
            'total_losses': total_losses,
            'win_rate': float(win_rate),
        },
        'exposure': {
            'avg_long_exposure': avg_long_exposure,
            'avg_short_exposure': avg_short_exposure,
            'net_exposure': avg_long_exposure - avg_short_exposure,
        },
        'trading': {
            'avg_turnover': turnover,
            'position_concentration': position_concentration,
        },
        'time_series': {
            'winning_months': winning_months,
            'total_months': total_months,
            'monthly_win_rate': float(monthly_win_rate),
            'avg_rolling_sharpe': avg_rolling_sharpe,
        },
        'return_metrics': {
            'total_return': total_return,
            'avg_profit': avg_profit,
            'avg_loss': avg_loss,
            'profit_loss_ratio': profit_loss_ratio if profit_loss_ratio != float('inf') else None,
            'volatility': volatility,
            'annualized_volatility': annualized_volatility,
            'sharpe_ratio': sharpe_ratio,
            'calmar_ratio': calmar_ratio,
        },
        'final_nav': float(nav.iloc[-1]) if not nav.empty else float(cumulative.iloc[-1]) if len(cumulative) > 0 else 1.0,
    }
    
    return analysis


def generate_improvement_proposals(analysis_results: Dict[str, Any]) -> Dict[str, List[str]]:
    """
    Generate simple, actionable suggestions based on analysis findings.

    Args:
        analysis_results (Dict[str, Any]): Output of analyze_strategy_performance

    Returns:
        Dict[str, List[str]]: Suggested improvements categorized by:
            - risk_management: Risk control recommendations
            - return_enhancement: Return improvement recommendations
            - cost_optimization: Cost reduction recommendations
            - operational_improvement: Operational recommendations
    """
    # Handle error case
    if 'error' in analysis_results:
        return {
            'risk_management': ['Insufficient data for analysis. Collect more historical data.'],
            'return_enhancement': [],
            'cost_optimization': [],
            'operational_improvement': ['Ensure data pipeline is functioning correctly.'],
        }
    
    proposals = {
        'risk_management': [],
        'return_enhancement': [],
        'cost_optimization': [],
        'operational_improvement': [],
    }
    
    # Extract key metrics safely
    drawdown_info = analysis_results.get('drawdown', {})
    max_dd = abs(drawdown_info.get('max_drawdown', 0))
    num_drawdowns = drawdown_info.get('num_significant_drawdowns', 0)
    
    streaks_info = analysis_results.get('streaks', {})
    longest_loss = streaks_info.get('longest_losing_streak', 0)
    longest_win = streaks_info.get('longest_winning_streak', 0)
    win_rate = streaks_info.get('win_rate', 0.5)
    
    return_metrics = analysis_results.get('return_metrics', {})
    total_return = return_metrics.get('total_return', 0)
    sharpe_ratio = return_metrics.get('sharpe_ratio', 0)
    volatility = return_metrics.get('volatility', 0)
    profit_loss_ratio = return_metrics.get('profit_loss_ratio', 1)
    
    trading_info = analysis_results.get('trading', {})
    turnover = trading_info.get('avg_turnover', 0)
    concentration = trading_info.get('position_concentration', 0)
    
    time_series_info = analysis_results.get('time_series', {})
    monthly_win_rate = time_series_info.get('monthly_win_rate', 0.5)
    
    final_nav = analysis_results.get('final_nav', 1.0)
    
    # ========== RISK MANAGEMENT RECOMMENDATIONS ==========
    
    if max_dd > 0.20:  # 20% drawdown threshold
        proposals['risk_management'].append(
            "Implement stop-loss mechanism: Maximum drawdown exceeds 20% ({:.1%}). "
            "Consider adding portfolio-level stop-loss at 15% to limit losses during "
            "adverse market conditions.".format(max_dd)
        )
    
    if longest_loss >= 5:
        proposals['risk_management'].append(
            "Add market regime filter: Strategy experienced {} consecutive losing periods. "
            "Consider implementing a market regime detector to pause trading during "
            "unfavorable conditions (e.g., high VIX, trending markets contrary to strategy).".format(longest_loss)
        )
    
    if volatility > 0.02:  # High volatility threshold
        proposals['risk_management'].append(
            "Implement dynamic position sizing: Strategy shows high volatility. "
            "Consider using volatility-adjusted position sizing (e.g., inverse volatility weighting) "
            "to maintain more consistent risk exposure."
        )
    
    if max_dd > 0.15:
        proposals['risk_management'].append(
            "Add drawdown-based deleveraging: When portfolio drawdown exceeds 10%, "
            "automatically reduce position sizes by 50% until recovery to prevent "
            "catastrophic losses."
        )
    
    if num_drawdowns > 3:
        proposals['risk_management'].append(
            "Frequent drawdown periods detected ({}). Consider adding diversification "
            "across uncorrelated strategies or asset classes to smooth returns.".format(num_drawdowns)
        )
    
    # ========== RETURN ENHANCEMENT RECOMMENDATIONS ==========
    
    if total_return < 0:
        proposals['return_enhancement'].append(
            "Reassess signal quality: Strategy shows negative total return ({:.2%}). "
            "Review the underlying signals and consider: (1) checking for lookahead bias, "
            "(2) validating signal decay, (3) testing on out-of-sample data.".format(total_return)
        )
    
    if sharpe_ratio < 1.0:
        proposals['return_enhancement'].append(
            "Optimize risk-adjusted returns: Current Sharpe ratio ({:.2f}) is below 1.0. "
            "Consider: (1) combining multiple uncorrelated signals, (2) implementing "
            "factor timing, (3) optimizing the weighting scheme.".format(sharpe_ratio)
        )
    
    if win_rate < 0.5:
        proposals['return_enhancement'].append(
            "Improve entry timing: Win rate ({:.1%}) is below 50%. Consider adding "
            "confirmation filters before entering positions, such as momentum confirmation "
            "or volume analysis.".format(win_rate)
        )
    
    if profit_loss_ratio is not None and profit_loss_ratio < 1.0:
        proposals['return_enhancement'].append(
            "Improve profit/loss ratio: Average profit is smaller than average loss "
            "(ratio: {:.2f}). Consider implementing: (1) trailing stops to let winners run, "
            "(2) tighter stop-losses to cut losers early.".format(profit_loss_ratio)
        )
    
    if monthly_win_rate < 0.5:
        proposals['return_enhancement'].append(
            "Monthly win rate ({:.1%}) below 50%. Consider adding monthly momentum "
            "or trend filters to avoid trading in unfavorable months.".format(monthly_win_rate)
        )
    
    if 0 < total_return < 0.05:
        proposals['return_enhancement'].append(
            "Strategy shows modest positive returns ({:.2%}). Consider increasing "
            "leverage cautiously or expanding to additional alpha sources.".format(total_return)
        )
    
    # ========== COST OPTIMIZATION RECOMMENDATIONS ==========
    
    if turnover > 0.3:  # High turnover threshold
        proposals['cost_optimization'].append(
            "High turnover detected (avg: {:.1%}). Consider: (1) reducing rebalancing "
            "frequency, (2) adding minimum weight change thresholds, (3) implementing "
            "buffer zones around target weights.".format(turnover)
        )
    
    if turnover > 0.5:
        proposals['cost_optimization'].append(
            "Very high turnover may significantly impact returns through transaction costs. "
            "Estimate impact: assuming 10bps per trade, annual cost could exceed {:.1%}.".format(
                turnover * 252 * 0.001 * 100
            )
        )
    
    if turnover > 0:
        proposals['cost_optimization'].append(
            "Optimize execution: Implement smart order routing and TWAP/VWAP execution "
            "algorithms to reduce market impact, especially for less liquid positions."
        )
    
    if concentration > 0.25:  # High concentration
        proposals['cost_optimization'].append(
            "High position concentration detected (HHI: {:.2f}). Large positions may "
            "incur higher market impact costs. Consider capping maximum position sizes.".format(concentration)
        )
    
    # ========== OPERATIONAL IMPROVEMENT RECOMMENDATIONS ==========
    
    proposals['operational_improvement'].append(
        "Expand stock universe: Consider including more stocks to improve diversification "
        "and increase the opportunity set for alpha generation."
    )
    
    proposals['operational_improvement'].append(
        "Add liquidity filters: Ensure sufficient liquidity for all traded stocks "
        "(e.g., minimum average daily volume > $1M) to reduce execution risk."
    )
    
    if max_dd < 0.10 and total_return > 0.10:
        proposals['operational_improvement'].append(
            "Strategy shows good risk-adjusted performance. Conduct extensive sensitivity "
            "analysis and stress testing across different market regimes before increasing "
            "capital allocation."
        )
    
    if longest_win >= 10:
        proposals['operational_improvement'].append(
            "Long winning streak detected ({}). Verify this is not due to overfitting. "
            "Conduct walk-forward analysis and test on completely out-of-sample data.".format(longest_win)
        )
    
    proposals['operational_improvement'].append(
        "Implement real-time monitoring: Set up alerts for unusual drawdowns, "
        "deviation from expected behavior, and execution quality metrics."
    )
    
    if volatility > 0:
        proposals['operational_improvement'].append(
            "Consider adding volatility targeting: Dynamically adjust exposure to "
            "maintain consistent portfolio volatility (e.g., target 10% annualized)."
        )
    
    # Remove empty categories
    return {k: v for k, v in proposals.items() if v}


# Minimal demo
if __name__ == "__main__":
    from src.data_loader import DataLoader
    from src.part3_strategy.task7_backtest import LongShortStrategy

    loader = DataLoader()
    data_5m = loader.load_5min_data()
    prices = data_5m.xs("close_px", axis=1, level=1)
    rets = prices.pct_change().fillna(0.0)

    strat = LongShortStrategy(signal_type="bollinger", rebalance_periods=12)
    results = strat.backtest(returns=rets, prices=prices)

    analysis = analyze_strategy_performance(results)
    ideas = generate_improvement_proposals(analysis)
    print("Analysis:", analysis)
    print("Proposals:", ideas)


