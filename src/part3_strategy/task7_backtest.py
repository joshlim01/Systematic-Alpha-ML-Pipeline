"""
Task 7: Strategy Construction & Backtesting

This module provides a minimal yet complete multi-asset long-short strategy
implementation based on simple technical signals (Bollinger Bands or MACD),
including position construction, turnover and transaction cost modeling,
capital usage tracking, and trade logs, with a small runnable example.

Functions/classes follow simple, explicit interfaces to be easily reused by
other parts. If real data is not available, it can run with the sample data
from `DataLoader` for demonstration.

"""

import pandas as pd
import numpy as np
from statsmodels.api import OLS, add_constant
from typing import Dict, List, Tuple, Any, Optional
import matplotlib.pyplot as plt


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


class _BaseSingleAssetStrategy:
    """
    Base class for single-asset strategies maintaining rolling state.
    Each call to update(price, ... ) advances the internal state by one bar
    and produces a signal based ONLY on information up to the current bar.
    The trade will be executed at the NEXT bar by the backtest engine.
    """

    def update(self, price: float, volume: Optional[float] = None) -> float:
        raise NotImplementedError


class _BollingerSingleAsset(_BaseSingleAssetStrategy):
    def __init__(self, window: int = 20, num_std: float = 2.0) -> None:
        self.window = int(window)
        self.num_std = float(num_std)
        self.prices: List[float] = []
        self.prev_below_lower: Optional[bool] = None
        self.prev_above_upper: Optional[bool] = None
        self.current_price: Optional[float] = None
        self.upper_band: Optional[float] = None
        self.lower_band: Optional[float] = None
        self.middle_band: Optional[float] = None

    def update(self, price: float, volume: Optional[float] = None) -> float:
        #
        # Bollinger Bands implementation hints:
        # 1. Update price history: self.prices.append(float(price))
        self.prices.append(float(price))

        # 2. Check history length: if len(self.prices) < self.window: return 0.0
        if len(self.prices) < self.window:
            return 0.0

        # 3. Compute statistics:
        #    - window_prices = np.array(self.prices[-self.window:])
        #    - ma = window_prices.mean()
        #    - vol = window_prices.std(ddof=0)
        #    - upper = ma + self.num_std * vol
        #    - lower = ma - self.num_std * vol
        window_prices = np.array(self.prices[-self.window :])
        ma = window_prices.mean()
        vol = window_prices.std(ddof=0)
        upper = ma + self.num_std * vol
        lower = ma - self.num_std * vol

        # Store for scoring purposes
        self.current_price = price
        self.upper_band = upper
        self.lower_band = lower
        self.middle_band = ma

        # 4. Detect crossings:
        #    - was_below_lower, was_above_upper (previous state)
        #    - is_below_lower = price < lower, is_above_upper = price > upper (current)
        was_below_lower = self.prev_below_lower
        was_above_upper = self.prev_above_upper
        is_below_lower = price < lower
        is_above_upper = price > upper
        if was_below_lower is None:
            was_below_lower = is_below_lower
            self.prev_below_lower = is_below_lower
        if was_above_upper is None:
            was_above_upper = is_above_upper
            self.prev_above_upper = is_above_upper
        signal = 0.0

        #    - buy signal: was_below_lower and price >= lower
        if was_above_upper and not is_below_lower:
            signal = 1.0

        #    - sell signal: was_above_upper and price <= upper
        elif was_below_lower and not is_above_upper:
            signal = -1.0

        # 5. Update flags: self.prev_below_lower, self.prev_above_upper
        self.prev_below_lower = is_below_lower
        self.prev_above_upper = is_above_upper

        # 6. Return signal: +1.0 (buy), -1.0 (sell), 0.0 (no signal)
        return signal

    def get_band_position(self) -> Optional[float]:
        """
        Get normalized position within Bollinger Bands for scoring.
        Returns: -1 (at lower band) to +1 (at upper band), 0 (at middle)
        """
        if (
            self.current_price is None
            or self.upper_band is None
            or self.lower_band is None
        ):
            return None
        if self.upper_band == self.lower_band:
            return 0.0
        # Normalize position: -1 at lower, 0 at middle, +1 at upper
        position = (
            (self.current_price - self.middle_band)
            / (self.upper_band - self.lower_band)
            * 2.0
        )
        return np.clip(position, -1.0, 1.0)


class _MACDSingleAsset(_BaseSingleAssetStrategy):
    def __init__(self, fast: int = 12, slow: int = 26, sig: int = 9) -> None:
        self.fast = int(fast)
        self.slow = int(slow)
        self.sig = int(sig)
        self.ema_fast: Optional[float] = None
        self.ema_slow: Optional[float] = None
        self.macd_sig: Optional[float] = None
        self.prev_macd_lt_sig: Optional[bool] = None
        self.prev_macd_gt_sig: Optional[bool] = None
        self.macd_value: Optional[float] = None  # Store raw MACD value for scoring

    def _ema(self, prev: Optional[float], price: float, span: int) -> float:
        if prev is None:
            return float(price)
        alpha = 2.0 / (span + 1.0)
        return alpha * float(price) + (1.0 - alpha) * prev

    def update(self, price: float, volume: Optional[float] = None) -> float:
        #
        # MACD implementation hints:
        # 1. Update EMAs:
        #    - self.ema_fast = self._ema(self.ema_fast, price, self.fast)
        #    - self.ema_slow = self._ema(self.ema_slow, price, self.slow)
        self.ema_fast = self._ema(self.ema_fast, price, self.fast)
        self.ema_slow = self._ema(self.ema_slow, price, self.slow)

        # 2. Compute MACD line: macd = self.ema_fast - self.ema_slow
        macd = self.ema_fast - self.ema_slow
        self.macd_value = macd  # Store for scoring

        # 3. Update signal line EMA: self.macd_sig = self._ema(self.macd_sig, macd, self.sig)
        self.macd_sig = self._ema(self.macd_sig, macd, self.sig)

        # Check if signal line is initialized (need at least sig periods)
        if self.macd_sig is None:
            return 0.0

        signal = 0.0

        # 4. Detect crossovers:
        #    - Current state: is_lt = macd < self.macd_sig, is_gt = macd > self.macd_sig
        is_lt = macd < self.macd_sig
        is_gt = macd > self.macd_sig
        #    - Previous state: was_lt, was_gt (MACD vs signal)
        was_lt = self.prev_macd_lt_sig
        was_gt = self.prev_macd_gt_sig

        # Initialize previous state if None
        if was_lt is None:
            was_lt = is_lt
            self.prev_macd_lt_sig = is_lt
        if was_gt is None:
            was_gt = is_gt
            self.prev_macd_gt_sig = is_gt

        #    - Bullish crossover: was_lt and macd >= self.macd_sig
        if was_lt and macd >= self.macd_sig:
            signal = 1.0

        #    - Bearish crossover: was_gt and macd <= self.macd_sig
        elif was_gt and macd <= self.macd_sig:
            signal = -1.0

        # 5. Update flags: self.prev_macd_lt_sig, self.prev_macd_gt_sig
        self.prev_macd_lt_sig = is_lt
        self.prev_macd_gt_sig = is_gt

        # 6. Return signal: +1.0 (buy), -1.0 (sell), 0.0 (no signal)
        return signal

    def get_macd_value(self) -> Optional[float]:
        """Get the raw MACD value for scoring purposes."""
        return self.macd_value


class LongShortStrategy:
    """
    Multi-asset long-short strategy with simple signal-to-weights mapping and
    turnover-based transaction costs.

    Args:
        long_quantile (float): Top quantile to long (e.g., 0.1 for top 10%)
        short_quantile (float): Bottom quantile to short
        rebalance_periods (int): Rebalance frequency in bars
        transaction_cost (float): Cost per unit turnover (e.g., 0.0005 = 5bps)
        max_gross_leverage (float): Sum(|weights|) target at rebalance (e.g., 1.0)
        signal_type (str): 'predictions', 'bollinger', or 'macd'
        signal_params (Optional[Dict[str, Any]]): Parameters for signal functions
    """

    def __init__(
        self,
        long_quantile: float = 0.1,
        short_quantile: float = 0.1,
        rebalance_periods: int = 12,
        transaction_cost: float = 0.0005,
        max_gross_leverage: float = 1.0,
        signal_type: str = "predictions",
        signal_params: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.long_quantile = float(long_quantile)
        self.short_quantile = float(short_quantile)
        self.rebalance_periods = int(rebalance_periods)
        self.transaction_cost = float(transaction_cost)
        self.max_gross_leverage = float(max_gross_leverage)
        self.signal_type = signal_type
        self.signal_params = signal_params or {}
        self._single_asset: Dict[str, _BaseSingleAssetStrategy] = {}

    def _init_single_asset_strategies(self, symbols: List[str]) -> None:
        self._single_asset = {}
        if self.signal_type == "bollinger":
            w = int(self.signal_params.get("window", 20))
            nstd = float(self.signal_params.get("num_std", 2.0))
            for s in symbols:
                self._single_asset[s] = _BollingerSingleAsset(window=w, num_std=nstd)
        elif self.signal_type == "macd":
            f = int(self.signal_params.get("fast", 12))
            sl = int(self.signal_params.get("slow", 26))
            sg = int(self.signal_params.get("signal", 9))
            for s in symbols:
                self._single_asset[s] = _MACDSingleAsset(fast=f, slow=sl, sig=sg)
        elif self.signal_type == "predictions":
            # No per-asset strategy instances needed
            pass
        else:
            raise ValueError("Unsupported signal_type: %s" % self.signal_type)

    def _construct_weights_from_scores_once(
        self, scores: pd.Series, symbols: List[str]
    ) -> pd.Series:
        """
        Build equal-weight long/short weights cross-sectionally from a single
        timestamp score vector.
        """
        s = scores.dropna()
        if s.empty:
            return pd.Series(0.0, index=symbols)
        q_long = s.quantile(1.0 - self.long_quantile)
        q_short = s.quantile(self.short_quantile)
        long_names = list(s[s >= q_long].index)
        short_names = list(s[s <= q_short].index)
        gross_side = self.max_gross_leverage / 2.0
        wl = gross_side / max(len(long_names), 1)
        ws = -gross_side / max(len(short_names), 1)
        w = pd.Series(0.0, index=symbols)
        if long_names:
            w.loc[long_names] = wl
        if short_names:
            w.loc[short_names] = ws
        return w

    def _construct_target_weights(self, scores: pd.DataFrame) -> pd.DataFrame:
        # Deprecated in row-wise engine; kept for backward compatibility if needed
        index = scores.index
        symbols = list(scores.columns)
        out = pd.DataFrame(0.0, index=index, columns=symbols)
        for ts in index:
            out.loc[ts] = self._construct_weights_from_scores_once(
                scores.loc[ts], symbols
            )
        return out

    def backtest(
        self,
        returns: Optional[pd.DataFrame] = None,
        prices: Optional[pd.DataFrame] = None,
        predictions: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Run backtest of the long-short strategy.

        Args:
            returns (Optional[pd.DataFrame]): Asset returns `[time x symbols]`. If None, computed from prices.
            prices (Optional[pd.DataFrame]): K-bar data (MultiIndex columns) or wide close price matrix.
            predictions (Optional[pd.DataFrame]): Cross-sectional scores `[time x symbols]`. If None, derive from signals.

        Returns:
            Dict[str, Any]: Results including returns, nav, weights, turnover, costs, and trade log.
        """
        # TODO: STUDENT IMPLEMENTATION REQUIRED
        #
        # Long-short backtest implementation hints:
        # 1. Preprocessing:
        #    - Ensure either prices or returns is provided
        if prices is None and returns is None:
            raise ValueError("Prices or returns are empty, try again.")

        #    - Extract price matrix via _extract_close_prices()
        if returns is None:
            price_matrix = _extract_close_prices(prices)
            returns = _pct_change_returns(price_matrix)
        else:
            price_matrix = _extract_close_prices(prices) if prices is not None else None

        #    - Get symbol list and time index
        symbols = list(returns.columns)
        time_index = returns.index

        # 2. Initialize strategy and containers:
        #    - If using technical indicators, init per-asset strategies: _init_single_asset_strategies()
        self._init_single_asset_strategies(symbols)
        #    - Create containers: weights history, turnover, costs, portfolio returns, etc.
        port_ret = pd.Series(0.0, index=time_index)
        weights_hist = pd.DataFrame(0.0, index=time_index, columns=symbols)
        turnover = pd.Series(0.0, index=time_index)
        tx_costs = pd.Series(0.0, index=time_index)
        gross_exposure = pd.Series(0.0, index=time_index)
        trade_log = pd.Series("", index=time_index, dtype="object")
        current_w = pd.Series(0.0, index=symbols)
        bars_since_rebalance = 0
        # Store signal scores for technical indicators (cumulative or raw values)
        signal_scores = pd.DataFrame(0.0, index=time_index, columns=symbols)
        # Store recent returns for momentum scoring
        recent_returns = pd.DataFrame(0.0, index=time_index, columns=symbols)

        # 3. Main loop (iterate over time):
        for i, t in enumerate(time_index):
            #    a) Compute current-period returns
            return_t = returns.loc[t]

            #    b) Calculate portfolio return with current weights
            port_ret.loc[t] = (current_w * return_t).sum()
            gross_exposure.loc[t] = current_w.abs().sum()

            #    c) Generate signals and check if it's time to rebalance
            bars_since_rebalance += 1
            should_rebalance = (bars_since_rebalance >= self.rebalance_periods) or (
                i == 0
            )

            if should_rebalance:
                # Generate signals/scores
                if predictions is None:
                    if price_matrix is None:
                        raise ValueError("Technical indicators require price data.")

                    # Calculate momentum (recent returns) for additional scoring
                    # Use longer lookback for more stable momentum signal
                    lookback = min(max(6, self.rebalance_periods // 2), i + 1)
                    if i >= lookback - 1:
                        # Use returns from previous periods (avoid look-ahead)
                        recent_ret = returns.iloc[max(0, i - lookback + 1) : i].sum()
                        recent_returns.loc[t] = recent_ret
                    else:
                        recent_returns.loc[t] = 0.0

                    # Update technical indicators and get signals
                    raw_signals = pd.Series(
                        {
                            s: self._single_asset[s].update(price_matrix.loc[t, s])
                            for s in symbols
                        }
                    )

                    # Enhanced scoring: combine signals with signal strength and momentum
                    if self.signal_type == "macd":
                        # Enhanced cumulative signals with MACD strength boost
                        if i == 0:
                            signal_scores.loc[t] = raw_signals
                        else:
                            # Accumulate signals over rebalance period
                            lookback = min(self.rebalance_periods, i)
                            prev_scores = signal_scores.iloc[
                                max(0, i - lookback) : i
                            ].sum()
                            signal_scores.loc[t] = prev_scores + raw_signals

                        # Get MACD histogram for additional signal strength
                        macd_values = pd.Series(
                            {
                                s: self._single_asset[s].get_macd_value() or 0.0
                                for s in symbols
                            }
                        )
                        signal_values = pd.Series(
                            {s: self._single_asset[s].macd_sig or 0.0 for s in symbols}
                        )
                        macd_histogram = macd_values - signal_values

                        # Normalize both for combination
                        if signal_scores.loc[t].std() > 1e-9:
                            signal_norm = (
                                signal_scores.loc[t] - signal_scores.loc[t].mean()
                            ) / signal_scores.loc[t].std()
                        else:
                            signal_norm = signal_scores.loc[t] * 0

                        if macd_histogram.std() > 1e-9:
                            histogram_norm = (
                                macd_histogram - macd_histogram.mean()
                            ) / macd_histogram.std()
                        else:
                            histogram_norm = macd_histogram * 0

                        # Combine: 70% cumulative signals (proven approach), 30% MACD strength boost
                        scores = 0.7 * signal_norm + 0.3 * histogram_norm

                    elif self.signal_type == "bollinger":
                        # Enhanced scoring: Use distance from bands as signal strength
                        current_prices = pd.Series(
                            {s: price_matrix.loc[t, s] for s in symbols}
                        )
                        middle_bands = pd.Series(
                            {
                                s: self._single_asset[s].middle_band or 0.0
                                for s in symbols
                            }
                        )
                        band_widths = pd.Series(
                            {
                                s: (self._single_asset[s].upper_band or 0.0)
                                - (self._single_asset[s].lower_band or 0.0)
                                for s in symbols
                            }
                        )

                        # Distance from middle, normalized by band width
                        # Inverse for mean reversion: far below middle = positive signal
                        distance_from_middle = (current_prices - middle_bands) / (
                            band_widths + 1e-9
                        )
                        band_score = -distance_from_middle

                        # Cumulative signals with light decay
                        if i == 0:
                            signal_scores.loc[t] = raw_signals
                        else:
                            decay_factor = 0.95
                            prev_scores = (
                                signal_scores.iloc[
                                    max(0, i - min(12, self.rebalance_periods)) : i
                                ].sum()
                                * decay_factor
                            )
                            signal_scores.loc[t] = prev_scores + raw_signals

                        # Momentum
                        momentum = recent_returns.loc[t]

                        # Normalize all components
                        if band_score.std() > 1e-9:
                            band_score = (
                                band_score - band_score.mean()
                            ) / band_score.std()
                        else:
                            band_score = band_score * 0

                        if signal_scores.loc[t].std() > 1e-9:
                            signal_normalized = (
                                signal_scores.loc[t] - signal_scores.loc[t].mean()
                            ) / signal_scores.loc[t].std()
                        else:
                            signal_normalized = signal_scores.loc[t] * 0

                        if momentum.std() > 1e-9:
                            momentum_normalized = (
                                momentum - momentum.mean()
                            ) / momentum.std()
                        else:
                            momentum_normalized = momentum * 0

                        # Combine: 80% band score, 15% signals, 5% momentum
                        scores = (
                            0.8 * band_score
                            + 0.15 * signal_normalized
                            + 0.05 * momentum_normalized
                        )
                    else:
                        # Fallback to simple cumulative signals
                        if i == 0:
                            signal_scores.loc[t] = raw_signals
                        else:
                            prev_scores = signal_scores.iloc[
                                max(0, i - self.rebalance_periods) : i
                            ].sum()
                            signal_scores.loc[t] = prev_scores + raw_signals
                        scores = signal_scores.loc[t]
                else:
                    scores = predictions.loc[t]

                # Calculate new target weights
                target_w = self._construct_weights_from_scores_once(scores, symbols)

                # Calculate turnover and transaction costs
                delta = target_w - current_w
                turnover.loc[t] = abs(delta).sum()
                tx_costs.loc[t] = turnover.loc[t] * self.transaction_cost

                # Deduct transaction costs from portfolio return
                port_ret.loc[t] -= tx_costs.loc[t]

                # Update weights
                current_w = target_w.copy()
                bars_since_rebalance = 0

                # Record trade log
                num_trades = (abs(delta) > 1e-6).sum()
                trade_log.loc[t] = f"Rebalanced: {num_trades} positions changed"
            else:
                # No rebalancing - no turnover or transaction costs
                turnover.loc[t] = 0.0
                tx_costs.loc[t] = 0.0
                trade_log.loc[t] = ""

                # Still update technical indicators to maintain state
                if predictions is None and price_matrix is not None:
                    for s in symbols:
                        self._single_asset[s].update(price_matrix.loc[t, s])

            # Record current weights
            weights_hist.loc[t] = current_w.copy()

        # 4. Post-processing:
        #    - nav = (1 + returns).cumprod()
        #    - capital_used = gross_exposure * nav
        #    - tidy trade log
        nav = (1 + port_ret).cumprod()
        capital_used = gross_exposure * nav

        results = {
            "returns": port_ret,
            "nav": nav,
            "weights": weights_hist,
            "turnover": turnover,
            "transaction_costs": tx_costs,
            "gross_exposure": gross_exposure,
            "capital_used": capital_used,
            "trade_log": trade_log,
        }
        return results


def run_backtest(
    strategy: LongShortStrategy,
    predictions: pd.DataFrame,
    returns: pd.DataFrame,
    transaction_cost: float = 0.0005,
) -> Dict[str, Any]:
    """
    Required wrapper to run backtest with provided predictions and returns.

    Args:
        strategy (LongShortStrategy): Configured strategy instance
        predictions (pd.DataFrame): Cross-sectional scores `[time x symbols]`
        returns (pd.DataFrame): Asset returns `[time x symbols]`
        transaction_cost (float): Cost per unit turnover

    Returns:
        Dict[str, Any]: Backtest results dictionary
    """
    strategy.transaction_cost = float(transaction_cost)
    return strategy.backtest(returns=returns, predictions=predictions)


class MultiPairStatArbBacktester:
    """
    Implements a highly optimized multi-pair statistical arbitrage strategy backtester.

    Optimizations:
    - Vectorized Z-Score and Signal generation (removes expensive rolling calcs from loops).
    - Numpy-based backtest loop for fast iteration.
    - Dollarized NAV with Risk Management.
    """

    def __init__(
        self,
        prices_wide: pd.DataFrame,
        pairs_list: List[Tuple[str, str]],
        window: int = 100,
        entry_z: float = 1.7,
        exit_z: float = 0.3,
        stop_loss_z: float = 2.1,
        max_pair_exposure: float = 0.1,
        max_leverage_cap: float = 1.8,
        transaction_cost_per_trade: float = 0.0005,
    ):
        self.prices_wide = prices_wide.sort_index()  # Ensure time is sorted
        self.pairs_list = pairs_list
        self.window = window
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_loss_z = stop_loss_z

        self.max_pair_exposure = max_pair_exposure
        self.max_leverage_cap = max_leverage_cap
        self.tx_cost = transaction_cost_per_trade

        self.hedge_ratios: Dict[Tuple[str, str], float] = {}

        # Pre-calculate hedge ratios immediately
        self._initialize_pairs()

    def _calculate_hedge_ratio(self, series_a: pd.Series, series_b: pd.Series) -> float:
        """Calculates the optimal hedge ratio (beta) using OLS regression on log prices."""
        try:
            # Drop NaNs for regression calculation to avoid errors
            clean_data = pd.concat([series_a, series_b], axis=1).dropna()
            if clean_data.empty:
                return 1.0

            y = np.log(clean_data.iloc[:, 0])
            x = np.log(clean_data.iloc[:, 1])
            X = add_constant(x, prepend=False)
            model = OLS(y, X).fit()
            return model.params.iloc[0]  # The slope coefficient
        except Exception as e:
            print(f"Warning: Failed to calculate hedge ratio. Error: {e}")
            return 1.0

    def _initialize_pairs(self):
        """Calculates hedge ratios for all valid pairs."""
        for pair in self.pairs_list:
            a, b = pair
            if a not in self.prices_wide.columns or b not in self.prices_wide.columns:
                print(f"Skipping pair {pair}: Asset not found.")
                continue

            beta = self._calculate_hedge_ratio(self.prices_wide[a], self.prices_wide[b])
            self.hedge_ratios[pair] = beta

    def _precalculate_unconstrained_weights(self) -> pd.DataFrame:
        """
        Vectorized generation of target weights for the entire history.
        This avoids calculating rolling means/stds inside the daily loop.
        """
        # Initialize a dataframe of zeros with same shape as prices
        target_weights_df = pd.DataFrame(
            0.0, index=self.prices_wide.index, columns=self.prices_wide.columns
        )

        for pair in self.pairs_list:
            a, b = pair
            if pair not in self.hedge_ratios:
                continue

            beta = self.hedge_ratios[pair]

            # Vectorized Spread Calculation
            price_a = self.prices_wide[a]
            price_b = self.prices_wide[b]
            spread = price_a - beta * price_b

            # Vectorized Rolling Stats
            rolling = spread.rolling(window=self.window)
            mean = rolling.mean()
            std = rolling.std()

            # Handle division by zero
            z_score = (spread - mean) / std
            z_score = z_score.fillna(0.0)  # Handle NaN at start

            # --- Vectorized State Machine ---
            # We use a signal series: 1 (Long Spread), -1 (Short Spread), 0 (Exit)
            # We use NaN to represent "Hold Previous State"

            signals = pd.Series(np.nan, index=self.prices_wide.index)

            # Entry Conditions (Create new positions)
            # Long Spread: Z < -Entry
            signals[z_score < -self.entry_z] = 1.0

            # Short Spread: Z > Entry
            signals[z_score > self.entry_z] = -1.0

            # Exit Conditions (Close positions)
            # Exit: |Z| < Exit
            signals[np.abs(z_score) < self.exit_z] = 0.0

            # Stop Loss (Emergency Exit)
            # If Z deviates too far, cut the position to prevent blow-up.
            if self.stop_loss_z is not None:
                signals[np.abs(z_score) > self.stop_loss_z] = 0.0

            # Forward Fill: Propagates the last valid signal (1, -1, or 0) forward
            # This replicates the "Hold until Exit condition met" logic
            signals = signals.ffill().fillna(0.0)

            # Apply Weights
            # If Signal 1 (Long Spread): Long A, Short B
            # If Signal -1 (Short Spread): Short A, Long B
            # If Signal 0: Flat

            # Note: += allows for overlapping pairs to accumulate weights (if desired),
            # though standard usage implies distinct pairs.
            target_weights_df[a] += signals * self.max_pair_exposure
            target_weights_df[b] += signals * (-self.max_pair_exposure * beta)

        return target_weights_df

    def backtest(self, initial_nav: float) -> Dict[str, Any]:
        """
        Fast execution of the backtest loop using pre-calculated signals and numpy arrays.
        """
        # 1. Pre-calculate 'Ideal' weights (Unconstrained by leverage/NAV check)
        # This removes the heavy lifting from the loop
        ideal_weights_df = self._precalculate_unconstrained_weights()

        # 2. Prepare Numpy Arrays for fast iteration
        # DataFrames are slow to iterate row-by-row; Arrays are fast.
        dates = self.prices_wide.index
        price_values = self.prices_wide.values  # Shape (T, N_assets)
        ideal_weights_values = ideal_weights_df.values  # Shape (T, N_assets)
        n_bars, n_assets = price_values.shape
        ticker_map = {i: col for i, col in enumerate(self.prices_wide.columns)}

        # 3. Initialize Result Arrays
        returns_arr = np.zeros(n_bars)
        nav_arr = np.zeros(n_bars)
        turnover_arr = np.zeros(n_bars)
        tx_costs_arr = np.zeros(n_bars)
        gross_exp_arr = np.zeros(n_bars)
        cap_used_arr = np.zeros(n_bars)

        # Actual weights history (constrained)
        final_weights_arr = np.zeros((n_bars, n_assets))

        trade_log_list = []

        # Set initial state
        current_nav = initial_nav
        current_weights = np.zeros(n_assets)
        nav_arr[0] = initial_nav

        # --- Optimized Loop ---
        for i in range(1, n_bars):  # not days but bars
            # A. Calculate Portfolio Return
            # Ret = Sum( Weight_prev * (Price_curr / Price_prev - 1) )
            # Handle potential division by zero if prices are 0
            prev_prices = price_values[i - 1]
            curr_prices = price_values[i]

            # Safe division
            asset_returns = np.zeros_like(curr_prices)
            valid_price_mask = prev_prices != 0
            asset_returns[valid_price_mask] = (
                curr_prices[valid_price_mask] / prev_prices[valid_price_mask]
            ) - 1.0

            port_ret = np.dot(current_weights, asset_returns)
            returns_arr[i] = port_ret
            current_nav *= 1.0 + port_ret

            # B. Risk Management & Target Weights

            # 1. Get Ideal Weights from pre-calc
            target_weights = ideal_weights_values[i]

            # 2. Calculate Gross Exposure
            current_gross_exp = np.sum(np.abs(current_weights))
            target_gross_exp = np.sum(np.abs(target_weights))

            # 3. Emergency Liquidation Check
            if current_nav < initial_nav * 0.10:
                target_weights = np.zeros(n_assets)
                # (Optional: Log only once to avoid spam)

            # 4. Leverage Cap Check
            # If scaling up leverage beyond cap, reject the change (hold previous)
            elif (
                target_gross_exp > self.max_leverage_cap
                and target_gross_exp > current_gross_exp
            ):
                target_weights = current_weights.copy()

            # C. Transaction Costs & Turnover
            # Changes in weights
            weight_diffs = target_weights - current_weights
            daily_turnover = np.sum(np.abs(weight_diffs))

            turnover_arr[i] = daily_turnover
            daily_tx_cost = daily_turnover * self.tx_cost * current_nav
            tx_costs_arr[i] = daily_tx_cost

            # Update NAV
            current_nav -= daily_tx_cost
            nav_arr[i] = current_nav

            # D. Log Trades (Only if needed, this part is relatively slow compared to math)
            # Optimized to only loop over changed assets
            changed_indices = np.where(np.abs(weight_diffs) > 1e-9)[0]
            if len(changed_indices) > 0:
                current_time = dates[i]
                for idx in changed_indices:
                    trade_log_list.append(
                        {
                            "time": current_time,
                            "ticker": ticker_map[idx],
                            "prev_weight": current_weights[idx],
                            "target_weight": target_weights[idx],
                            "change": weight_diffs[idx],
                            "tx_cost_pct": self.tx_cost,
                        }
                    )

            # Update State
            current_weights = target_weights
            final_weights_arr[i] = current_weights

            # Metrics
            final_gross_exp = np.sum(np.abs(current_weights))
            gross_exp_arr[i] = final_gross_exp
            cap_used_arr[i] = final_gross_exp * current_nav

        # 4. Reconstruction
        results = {
            "returns": pd.Series(returns_arr, index=dates),
            "nav": pd.Series(nav_arr, index=dates),
            "weights": pd.DataFrame(
                final_weights_arr, index=dates, columns=self.prices_wide.columns
            ),
            "turnover": pd.Series(turnover_arr, index=dates),
            "transaction_costs": pd.Series(tx_costs_arr, index=dates),
            "gross_exposure": pd.Series(gross_exp_arr, index=dates),
            "capital_used": pd.Series(cap_used_arr, index=dates),
            "trade_log": pd.DataFrame(trade_log_list),
        }

        return results


# Minimal example for quick manual run
if __name__ == "__main__":
    import sys, os

    _cur_dir = os.path.dirname(__file__)
    _project_root = os.path.abspath(os.path.join(_cur_dir, os.pardir, os.pardir))
    _src_dir = os.path.join(_project_root, "src")
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)
    try:
        from src.data_loader import DataLoader
    except ModuleNotFoundError:
        from data_loader import DataLoader

    loader = DataLoader()
    data_5m = loader.load_5min_data()
    prices_wide = _extract_close_prices(data_5m)
    # Subset for quick demo: first 5000 rows and first 20 symbols
    if len(prices_wide) > 20000:
        prices_wide = prices_wide.iloc[:20000]
    if prices_wide.shape[1] > 20:
        prices_wide = prices_wide.iloc[:, :20]
    rets = _pct_change_returns(prices_wide)

    # Example 1: Bollinger signal-based strategy (no external predictions)
    strat_sig = LongShortStrategy(
        long_quantile=0.2,
        short_quantile=0.2,
        rebalance_periods=12,
        transaction_cost=0.0005,
        max_gross_leverage=1.0,
        signal_type="bollinger",
        signal_params={"window": 20, "num_std": 2.0},
    )
    res_sig = strat_sig.backtest(returns=rets, prices=prices_wide, predictions=None)

    print("\n=== Bollinger Strategy Results ===")
    print(f"Final NAV: {float(res_sig['nav'].iloc[-1]):.4f}")
    print(f"Total Return: {(float(res_sig['nav'].iloc[-1]) - 1.0) * 100:.2f}%")
    print(f"Total Periods: {len(res_sig['returns'])}")
    print(f"Average Daily Turnover: {float(res_sig['turnover'].mean()):.4f}")
    print(f"Total Transaction Costs: {float(res_sig['transaction_costs'].sum()):.6f}")
    print(f"Max Gross Exposure: {float(res_sig['gross_exposure'].max()):.4f}")
    print(f"Number of Trades: {len(res_sig['trade_log'])}")

    # Show some performance metrics
    from src.part3_strategy.task8_performance import calculate_performance_metrics

    try:
        from part3_strategy.task8_performance import calculate_performance_metrics
    except ImportError:
        pass
    else:
        metrics = calculate_performance_metrics(res_sig["returns"])
        if metrics:
            print(f"Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.3f}")
            print(f"Max Drawdown: {metrics.get('max_drawdown', 0) * 100:.2f}%")
            print(
                f"Annualized Return: {metrics.get('annualized_return', 0) * 100:.2f}%"
            )
            print(
                f"Annualized Volatility: {metrics.get('annualized_volatility', 0) * 100:.2f}%"
            )

    # Example 2: If you had model scores (here we just reuse prices to create dummy scores)
    dummy_scores = prices_wide.rank(axis=1, method="first")
    strat_pred = LongShortStrategy(
        long_quantile=0.2,
        short_quantile=0.2,
        rebalance_periods=12,
        transaction_cost=0.0005,
        max_gross_leverage=1.0,
        signal_type="predictions",
    )
    res_pred = run_backtest(
        strat_pred, predictions=dummy_scores, returns=rets, transaction_cost=0.0005
    )

    print("\n=== Predictions-based Strategy Results ===")
    print(f"Final NAV: {float(res_pred['nav'].iloc[-1]):.4f}")
    print(f"Total Return: {(float(res_pred['nav'].iloc[-1]) - 1.0) * 100:.2f}%")
    print(f"Number of Trades: {len(res_pred['trade_log'])}")
    print(f"Total Transaction Costs: {float(res_pred['transaction_costs'].sum()):.6f}")

    # Define the pairs to trade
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

    # Example 3: Stat ARB
    # 1. Initialize the Backtester
    backtester = MultiPairStatArbBacktester(
        prices_wide=prices_wide,
        pairs_list=PAIRS_TO_TRADE,
        window=90,  # Longer lookback for stability
        entry_z=1.8,  # Slightly stricter entry threshold
        exit_z=0.7,  # Wider exit threshold
        max_pair_exposure=0.4,  # Max 40% capital allocated per side of a pair (80% gross exposure max)
    )

    # 2. Run the Backtest
    backtest_results = backtester.backtest(initial_nav=1.0)  # Start NAV at 1.0

    # 3. Print Summary and Plot NAV
    final_nav = backtest_results["nav"].iloc[-1]
    total_return = (final_nav / backtest_results["nav"].iloc[0]) - 1.0

    print("\n--- Multi-Pair Backtest Summary ---")
    print(f"Traded Pairs: {PAIRS_TO_TRADE}")
    print(f"Final NAV Index: {final_nav:.4f}")
    print(f"Total Return: {total_return * 100:.2f}%")
    print(f"Total Trades Logged: {len(backtest_results['trade_log'])}")

    # Plot NAV Curve
    plt.figure(figsize=(12, 6))
    backtest_results["nav"].plot(
        label="Multi-Pair Stat-Arb Strategy NAV (Index)", linewidth=2, color="darkgreen"
    )
    plt.axhline(y=1.0, color="gray", linestyle="--", label="Initial Index Value (1.0)")
    plt.title(f"Stat-Arb Strategy Indexed NAV (Trading {len(PAIRS_TO_TRADE)} Pairs)")
    plt.xlabel("Date")
    plt.ylabel("NAV Index Value")
    plt.legend()
    plt.grid(True)
    plt.show()
