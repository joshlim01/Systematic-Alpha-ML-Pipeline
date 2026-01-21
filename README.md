# Systematic Alpha ML Pipeline (Quantitative Strategy Development)

## 🎯 Project Overview

This repository documents my personal quantitative research project exploring the end-to-end development of a systematic equity trading strategy. The goal is to replicate a realistic quant workflow—from raw market data analysis, to alpha signal modeling, to portfolio construction and performance evaluation—using intraday and daily equity data.

The project is structured as a series of progressively more complex stages, each building toward a production-style long–short trading strategy.

## 📋 Task Structure

### 🔰 Part 1: Data Analysis & Feature Exploration
📖 **Detailed Guide**: [TASK_1.md](./TASK_1.md)

**Focus**: Understanding the data and identifying meaningful signals

**Core Tasks**:
- Task 1.1: Target Variable Engineering & Return Calculation
- Task 1.2: Market & Asset Characteristic Analysis
- Task 1.3: Cross-sectional Analysis

### 🚀 Part 2: Signal Prediction & Alpha Modeling
📖 **Detailed Guide**: [TASK_2.md](./TASK_2.md)

**Focus**: Designing predictive signals and evaluating their effectiveness

**Core Tasks**:
- Task 2.1: Alpha Factor Engineering
- Task 2.2: Information Coefficient (IC) Analysis
- Task 2.3: Machine Learning Model Development

### 🏆 Part 3: Strategy Development & Performance Analysis
📖 **Detailed Guide**: [TASK_3.md](./TASK_3.md)

**Focus**: Turning signals into a tradable strategy

**Core Tasks**:
- Task 3.1: Strategy Construction & Backtesting
- Task 3.2: Performance Evaluation & Report Generation
- Task 3.3: Result Analysis & Improvement Recommendations

## 🚀 Quick Start

### 1. Environment Setup
```bash
pip install -r requirements.txt
python -c "import pandas, numpy, matplotlib; print('Environment ready!')"
```

### 2. Implementation Order
1. Start with Phase 1 (must follow sequence)
2. Run corresponding tests after each task completion
3. Proceed to next task after passing tests

### 3. Test Verification
```bash
# Run specific tests
python -m pytest tests/test_part1/test_task1.py -v

# Run all tests  
python -m pytest tests/ -v
```

### 4. Data Setup
- Data format: pickle files under `data/raw/`
- See `docs/DATA_LOADER_USAGE.md` and `data/README.md` for details

```bash
python - <<'PY'
from src.data_loader import DataLoader
dl = DataLoader()
dl.load_5min_data(); dl.load_daily_data(); dl.load_stock_weights()
print('Data ready')
PY
```

## 🎯 Core Learning Objectives

Through this project, I aimed to:
- Analyze high-frequency and daily financial time series data
- Design and evaluate alpha factors
- Apply machine learning techniques to return prediction
- Build and backtest long–short equity strategies
- Assess performance, risk, and robustness in a systematic way

## 📊 Data Description

### Data Structure
- **5-minute data**: 2019-2024, 100 A-share stocks, including OHLCV and VWAP
- **Daily data**: Same stock universe with daily frequency
- **Stock weights**: For benchmark index construction

### Data Fields
- `open_px`: Open price
- `high_px`: High price
- `low_px`: Low price  
- `close_px`: Close price
- `volume`: Trading volume
- `vwap`: Volume-weighted average price

See `data/README.md` for file paths and formats.


## 📚 My References & Resources

### Required Reading
- [Pandas Time Series Documentation](https://pandas.pydata.org/docs/user_guide/timeseries.html)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [Quantitative Trading Fundamentals](https://en.wikipedia.org/wiki/Quantitative_trading)

### Project Docs
- Data loader usage: `docs/DATA_LOADER_USAGE.md`

## 🏅 Project Outcomes

By completing this project, I developed:
- ✅ A full quantitative research and strategy development pipeline
- ✅ Practical experience with financial ML workflows
- ✅ A reusable backtesting and evaluation framework
- ✅ Industry-style coding and experimentation practices

---

**Last Updated**: December 2025