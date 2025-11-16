# 📊 Crisis Resilience Analytics: Predicting Corporate Performance During Economic Downturns

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end machine learning project analyzing how companies perform during major economic crises (2008 Financial Crisis, 2020 COVID-19, 2022 Inflation). Uses historical financial data and market performance to identify resilience patterns and predict drawdown risk.

![Dashboard Preview](docs/images/dashboard_preview.png)

## 🎯 Project Overview

### Business Problem
During economic crises, some companies thrive while others collapse. This project answers:
- **Which financial metrics predict crisis resilience?**
- **How do different sectors perform during various crisis types?**
- **Can we predict a company's maximum drawdown during the next crisis?**

### Key Findings
- **Volatility** is the strongest predictor of crisis performance (40% correlation)
- **Energy sector** dominated in 2022 inflation crisis (+71% avg return)
- **Healthcare** proved most defensive during COVID-19 (+3.8% avg return)
- **2008 Financial Crisis** was most severe (-26% avg return, -76% for finance sector)
- ML model achieves **R² = 0.14** for drawdown prediction (meaningful given data complexity)

## 🚀 Features

### 1. **Interactive Dashboard** (Streamlit)
- Real-time crisis performance analytics
- Sector and company comparisons
- ML-powered drawdown risk prediction
- 4 comprehensive analysis tabs

### 2. **Data Pipeline**
- Automated data collection from Yahoo Finance API
- Feature engineering (13+ financial metrics)
- Multi-crisis dataset (282 company-crisis observations)

### 3. **Machine Learning Models**
- Random Forest, Gradient Boosting, XGBoost, Ridge Regression
- Time-series aware train/test split
- Comprehensive model evaluation and comparison

### 4. **Visualizations & Analysis**
- Crisis comparison charts
- Sector performance heatmaps
- Feature importance analysis
- Prediction vs actual scatter plots

## 📁 Project Structure

```
ML_Project/
├── data/
│   ├── raw/                    # Raw data from APIs
│   ├── processed/              # Cleaned, feature-engineered data
│   └── external/               # Economic indicators
├── src/
│   ├── data/
│   │   ├── collectors.py       # Data collection scripts
│   │   └── processors.py       # Data processing pipeline
│   ├── features/
│   │   └── financial_metrics.py # Feature engineering
│   ├── models/
│   │   └── train_models.py     # ML training pipeline
│   └── analysis/
│       └── crisis_analysis.py  # Statistical analysis
├── models/
│   ├── trained/                # Saved models (.pkl)
│   └── plots/                  # Model performance visualizations
├── docs/
│   ├── images/                 # Analysis charts
│   └── key_insights.txt        # Summary findings
├── app.py                      # Streamlit dashboard
├── requirements.txt
└── README.md
```

## 🛠️ Technologies Used

- **Python 3.8+**: Core programming language
- **Data Collection**: `yfinance`, `pandas-datareader`
- **Data Processing**: `pandas`, `numpy`
- **Machine Learning**: `scikit-learn`, `xgboost`
- **Visualization**: `matplotlib`, `seaborn`, `plotly`
- **Dashboard**: `streamlit`
- **Model Persistence**: `joblib`

## 📊 Dataset

### Data Sources
- **Stock Prices**: Yahoo Finance (yfinance API)
- **Financial Statements**: Quarterly filings (balance sheet, income statement, cash flow)
- **Economic Indicators**: FRED API (GDP, unemployment, inflation, VIX)

### Coverage
- **97 companies** from S&P 100
- **3 crisis periods**: 2008 Financial Crisis, 2020 COVID-19, 2022 Inflation
- **282 observations** (company × crisis combinations)
- **13 financial features** per observation

### Features Engineered
1. **Liquidity Ratios**: Current ratio, quick ratio, cash ratio
2. **Leverage Ratios**: Debt-to-equity, debt-to-assets, equity ratio
3. **Profitability Metrics**: Profit margin, ROA, ROE
4. **Cash Flow**: Operating cash flow, free cash flow
5. **Market Metrics**: Pre-crisis volatility, average volume

## 🎓 Methodology

### 1. Data Collection
```bash
python src/data/collectors.py
```
- Fetches historical data for 97 S&P 100 companies
- Downloads quarterly financial statements
- Collects macroeconomic indicators

### 2. Data Processing
```bash
python src/data/processors.py
```
- Calculates crisis-period returns and drawdowns
- Handles missing data and outliers
- Creates time-series aligned features

### 3. Feature Engineering
```bash
python src/features/financial_metrics.py
```
- Computes financial health metrics
- Generates pre-crisis snapshots
- Merges features with performance targets

### 4. Model Training
```bash
python src/models/train_models.py
```
- Trains multiple ML models
- Uses time-based train/test split (2008+2020 → 2022)
- Generates performance reports and visualizations

### 5. Analysis & Insights
```bash
python src/analysis/crisis_analysis.py
```
- Statistical analysis of crisis patterns
- Sector performance comparisons
- Key insights extraction

## 🚀 Getting Started

### Prerequisites
```bash
Python 3.8 or higher
pip (Python package manager)
```

### Installation

1. **Clone the repository**
```bash
git clone git clone https://github.com/mohamedfahmyyy/crisis-resilience-analytics.git
cd crisis-resilience-analytics
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Run data collection** (Optional - data already included)
```bash
python src/data/collectors.py
```

5. **Launch dashboard**
```bash
streamlit run app.py
```

The dashboard will open at `http://localhost:8501`

## 📈 Results & Performance

### Model Performance

| Model | Test R² (Return) | Test R² (Drawdown) | Best Use Case |
|-------|-----------------|-------------------|---------------|
| **Random Forest** | -0.02 | **0.14** | Drawdown prediction |
| **Gradient Boosting** | -0.06 | -0.04 | Feature importance |
| **Ridge Regression** | 0.01 | 0.12 | Baseline comparison |
| **XGBoost** | -0.05 | 0.10 | Classification tasks |

### Key Insights

1. **Volatility Dominates**: Pre-crisis volatility explains 40% of resilience variance
2. **Sector Matters**: Energy (+71%), Healthcare (+4%) outperform in specific crises
3. **2008 vs 2020**: Finance sector learned from 2008 (avg drawdown improved from -76% to -46%)
4. **Top Resilient Companies**: Netflix, ConocoPhillips, ExxonMobil, Chevron, Tesla

### Limitations
- Small dataset (282 observations) limits complex model performance
- Only 3 crisis periods may not capture all patterns
- Returns are harder to predict than drawdowns (high noise)
- Model trained on historical crises may not generalize to future ones

## 🎯 Use Cases

1. **Portfolio Management**: Identify resilient stocks for crisis hedging
2. **Risk Assessment**: Predict potential drawdowns for existing holdings
3. **Sector Allocation**: Understand which sectors perform in different crisis types
4. **Investment Research**: Analyze financial metrics that drive resilience

## 🔮 Future Enhancements

- [ ] Add more crisis periods (Dot-com bubble, 1987 crash)
- [ ] Incorporate sentiment analysis from news/social media
- [ ] Implement ensemble models with better accuracy
- [ ] Add real-time data updates via API
- [ ] Deploy dashboard to cloud (Streamlit Cloud/Heroku)
- [ ] Create API for programmatic access
- [ ] Add backtesting framework

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 👤 Author

Mohamed Hassan
- GitHub: [@mohamedfahmyyy](https://github.com/mohamedfahmyyy)
- LinkedIn: [Mohamed Hassan](https://www.linkedin.com/in/mohamed-hassan-27901330a?utm_source=share&utm_campaign=share_via&utm_content=profile&utm_medium=ios_app)
- Email: moh365fahmey@gmail.com

## 📚 References

- Yahoo Finance API Documentation
- Federal Reserve Economic Data (FRED)
- "Machine Learning for Asset Managers" - Marcos López de Prado
- scikit-learn Documentation

## 🙏 Acknowledgments

- Data provided by Yahoo Finance and FRED
- Inspiration from quantitative finance research
- Built with Python's amazing data science ecosystem

---

**⭐ If you found this project useful, please consider giving it a star!**