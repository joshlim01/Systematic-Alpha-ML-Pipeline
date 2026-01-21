import pandas as pd
from src.part3_strategy.task8_performance import calculate_performance_metrics

# Example: Known return stream
returns = pd.Series([0.01, 0.02, -0.01, 0.015])  # 4 periods
metrics = calculate_performance_metrics(returns)
# Manually verify:
# total_return = (1.01 * 1.02 * 0.99 * 1.015) - 1 ≈ 0.0344
assert abs(metrics["total_return"] - 0.0344) < 0.001
