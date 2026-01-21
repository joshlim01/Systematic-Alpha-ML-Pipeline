from src.data_loader import DataLoader
from src.part3_strategy.task8_performance import *
from src.part3_strategy.task7_backtest import *
from src.part3_strategy.task9_analysis import *


# Load small dataset
loader = DataLoader()
data = loader.load_5min_data().iloc[:1000, :20]  # Small subset

# Run full backtest pipeline
strategy = LongShortStrategy(signal_type="bollinger")
results = strategy.backtest(prices=data)
metrics = calculate_performance_metrics(results["returns"])
analysis = analyze_strategy_performance(results)
proposals = generate_improvement_proposals(analysis)

# Verify all outputs have expected structure
assert "sharpe_ratio" in metrics
assert "drawdown" in analysis
assert "risk_management" in proposals
