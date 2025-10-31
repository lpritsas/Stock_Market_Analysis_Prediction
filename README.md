# 📈 Stock Market Analysis & Prediction

[![CI](https://img.shields.io/github/actions/workflow/status/your-username/stock-market-analysis-portfolio/ci.yml?branch=main)](https://github.com/your-username/stock-market-analysis-portfolio/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#)

## Project Structure

```
stock-market-analysis-portfolio/
├─ src/stock_analysis/
│  ├─ __init__.py
│  └─ cli.py                 # CLI wrapper (runs the analysis script)
├─ scripts/
│  └─ stock_market_analysis.py  # converted from the original notebook
├─ data/                     # put input CSVs here (ignored by git)
├─ tests/
├─ run.py                    # convenience entrypoint
├─ requirements.txt
├─ pyproject.toml            # formatting/linting config
├─ .github/workflows/ci.yml  # lint & test on push/PR
├─ .gitignore
├─ LICENSE
└─ README.md
```

# Stock Market Analysis & Prediction (TensorFlow + Keras)

This project demonstrates how to use **Python**, **TensorFlow**, and **Keras** to perform **stock market analysis and prediction** using real data from [Yahoo! Finance](https://finance.yahoo.com/).  
It downloads historical OHLCV data for multiple tickers, visualizes key indicators, and uses an **LSTM neural network** to predict short-term price movements.

---

## Features
- 📈 Multi-ticker analysis via **yfinance**
- 🔍 Automatic visualization of:
  - Closing Prices
  - Trading Volume
  - Moving Averages (10, 20, 50)
  - Daily Returns
  - Correlation Heatmap
- 🤖 **LSTM (Long Short-Term Memory)** model for predictive modeling using **TensorFlow/Keras**
- 🧩 Headless plotting – saves all figures to an `output/` folder
- 💾 Optional export to CSV/Parquet for further analysis

---

## Installation

```bash
git clone https://github.com/<yourusername>/stock-market-analysis-prediction.git
cd stock-market-analysis-prediction
pip install -r requirements.txt


## Quickstart

```bash
# 1) Clone and enter the repo
git clone https://github.com/your-username/stock-market-analysis-portfolio.git
cd stock-market-analysis-portfolio

# 2) Create & activate a virtualenv (recommended)
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 3) Install dependencies
pip install -r requirements.txt

# 4) Run analysis
python run.py --verbose
# or
python -m src.stock_analysis.cli --verbose
# or directly execute the script
python scripts/stock_market_analysis.py
```

> The CLI exposes `DATA_DIR` as an environment variable, pointing to `./data` by default.
> Update paths inside your script if it expects specific file locations.

## Testing

Add tests under `tests/` and run:

```bash
python -m pip install pytest
pytest -q
```

## Code Style

- **Ruff** for linting: `ruff check .`
- **Black** for formatting: `black .`

## License

MIT — see [LICENSE](LICENSE).
