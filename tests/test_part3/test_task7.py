from src.part3_strategy.task7_backtest import _BollingerSingleAsset

bb = _BollingerSingleAsset(window=5, num_std=1.0)
prices = [10, 10, 10, 10, 10, 15, 15, 15, 15, 5, 5, 5, 5]
signals = [bb.update(p) for p in prices]
assert signals == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
