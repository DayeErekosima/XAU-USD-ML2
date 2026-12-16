# XAU/USD ML Predictor

**Machine Learning-Based Gold Market Prediction System**

An experimental machine learning platform designed to analyse and predict movements in the Gold/US Dollar (XAU/USD) forex market using 15-minute market data.

The project aims to combine quantitative market analysis, feature engineering, machine learning and predictive modelling to identify potential market movements and generate data-driven trading signals.

> **Project Status:** Active Development

---

## Overview

Gold is one of the most actively traded financial instruments in the global forex market. Its price is influenced by several interconnected factors, including macroeconomic conditions, monetary policy, inflation expectations, market sentiment and the US dollar.

This project explores how machine learning can be applied to historical and potentially real-time XAU/USD market data to identify patterns, estimate future price movements and support informed trading decisions.

The primary prediction timeframe is **15 minutes**, with an emphasis on developing a reliable, measurable and reproducible forecasting pipeline.

## Project Objectives

- Develop machine learning models for short-term XAU/USD price prediction.
- Engineer meaningful technical and statistical features from market data.
- Identify patterns and relationships in historical gold price movements.
- Evaluate model performance using appropriate time-series validation techniques.
- Investigate directional prediction and potential trading signal generation.
- Develop a system architecture that supports future real-time inference.
- Evaluate model performance against appropriate financial and statistical benchmarks.

## System Architecture

The intended system follows a modular machine learning architecture:

```text
       Market Data Source
              |
              v
       Data Acquisition
              |
              v
       Data Preprocessing
              |
              v
       Feature Engineering
              |
              v
       Feature Selection
              |
              v
       Model Training
              |
              v
       Model Evaluation
              |
              v
       Prediction Engine
              |
              v
       Prediction Interface
```

Each component is designed to be independently maintainable and extensible.

## Prediction Framework

The system focuses on the XAU/USD instrument using 15-minute market intervals.

Potential prediction targets include:

- Future closing price.
- Price movement direction.
- Expected price change.
- Short-term volatility.
- Potential bullish and bearish market conditions.

The final prediction targets and forecast horizon will be documented as the modelling pipeline is established.

## Machine Learning Approach

The project is designed to support experimentation with different machine learning algorithms.

Potential model families include:

| Model | Application |
|---|---|
| Linear Regression | Baseline price forecasting |
| Random Forest | Nonlinear pattern identification |
| XGBoost | Gradient-boosted prediction |
| LightGBM | Efficient gradient boosting |
| LSTM | Sequential market pattern modelling |
| Other deep learning models | Advanced time-series experimentation |

Models will be evaluated against appropriate baselines rather than assuming that greater complexity guarantees better predictive performance.

## Feature Engineering

Potential feature categories include:

**Price-based features**
- Open, High, Low and Close.
- Price returns.
- Log returns.
- Candle body and wick characteristics.
- Price ranges.

**Technical indicators**
- Relative Strength Index (RSI).
- Moving Average Convergence Divergence (MACD).
- Exponential Moving Average (EMA).
- Simple Moving Average (SMA).
- Average True Range (ATR).
- Bollinger Bands.

**Statistical features**
- Rolling mean.
- Rolling standard deviation.
- Momentum.
- Historical volatility.
- Lagged price returns.

Feature availability and selection will depend on the data source and experimental results.

## Model Evaluation

Financial time-series data requires careful validation to avoid look-ahead bias and data leakage.

The evaluation framework aims to incorporate:

- Chronological training, validation and test splits.
- Walk-forward validation.
- Time-series cross-validation.
- Hyperparameter optimisation.
- Baseline model comparisons.

Potential evaluation metrics include:

| Metric | Purpose |
|---|---|
| MAE | Mean absolute prediction error |
| RMSE | Penalises larger prediction errors |
| R² | Explained variance |
| Accuracy | Directional prediction performance |
| Precision | Reliability of positive directional predictions |
| Recall | Coverage of positive directional movements |
| F1-score | Balance between precision and recall |

Where trading signals are evaluated, additional considerations will include transaction costs, spread, slippage, drawdown and risk-adjusted returns.

## Technology Stack

The technology stack is subject to development and implementation decisions.

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Gradient Boosting | XGBoost, LightGBM |
| Deep Learning | PyTorch |
| Data Visualisation | Matplotlib, Plotly |
| Backend | Python-based ML service |
| Version Control | Git, GitHub |

## Project Structure

The repository is organised into modular components.

```text
XAU-USD-ML/
│
├── ml-service/
│   ├── data/
│   ├── models/
│   ├── notebooks/
│   ├── src/
│   ├── tests/
│   └── ...
│
├── .gitignore
├── README.md
└── ...
```

The directory structure will evolve as additional components are implemented.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/DayeErekosima/XAU-USD-ML2.git
```

### 2. Navigate into the project

```bash
cd XAU-USD-ML2
```

### 3. Create a virtual environment

```bash
python3 -m venv ml-service/.venv
```

### 4. Activate the environment

macOS / Linux:

```bash
source ml-service/.venv/bin/activate
```

### 5. Install dependencies

If a requirements file is available:

```bash
pip install -r ml-service/requirements.txt
```

Otherwise, install dependencies according to the project's current configuration.

## Development Roadmap

- [ ] Establish reliable XAU/USD market data acquisition.
- [ ] Implement data validation and preprocessing.
- [ ] Develop exploratory data analysis.
- [ ] Implement feature engineering pipeline.
- [ ] Establish baseline forecasting models.
- [ ] Experiment with advanced machine learning algorithms.
- [ ] Implement chronological model validation.
- [ ] Develop prediction and inference pipeline.
- [ ] Implement backtesting and performance evaluation.
- [ ] Develop prediction interface.
- [ ] Investigate real-time market data integration.
- [ ] Implement model monitoring and retraining strategies.

## Responsible Use

This project is developed for educational, research and experimental purposes.

Machine learning predictions are estimates based on historical data and learned patterns. They do not guarantee future market performance.

Financial markets are inherently uncertain. Model predictions should not be interpreted as guaranteed trading outcomes or financial advice.

Any future trading implementation should incorporate appropriate risk management, transaction costs and independent performance validation.

## Author

**Daye Erekosima**

Machine Learning Engineer | Artificial Intelligence | Data Science

GitHub: [@DayeErekosima](https://github.com/DayeErekosima)

---

*Building and experimenting with machine learning approaches to short-term gold market forecasting.*
