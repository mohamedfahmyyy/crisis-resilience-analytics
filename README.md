# 📊 Crisis Resilience Analytics: Data-Driven Analysis of Corporate Performance During Economic Downturns

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end data analytics project analyzing how 97 S&P 100 companies performed during three major economic crises (2008 Financial Crisis, 2020 COVID-19, 2022 Inflation). Features automated data pipelines, comprehensive statistical analysis, and an interactive dashboard for exploring resilience patterns.

![Dashboard Preview](docs/images/dashboard_preview.png)

## 🎯 Project Overview

### Business Problem
During economic crises, some companies thrive while others collapse. This project provides data-driven answers to:
- **Which financial metrics correlate with crisis resilience?**
- **How do different sectors perform during various crisis types?**
- **What patterns distinguish top-performing companies from failures?**

### Key Insights Discovered

🔍 **Volatility is King**: Pre-crisis volatility shows strongest correlation (40%) with crisis performance - stable companies weather storms better

📈 **Sector Timing Matters**: 
- Energy sector dominated 2022 inflation crisis (+71% average return)
- Healthcare proved most defensive during COVID-19 (+3.8% avg return)
- Finance sector learned from 2008 (drawdown improved from -76% to -46% in 2020)

💰 **Top Resilient Companies**: Netflix, ConocoPhillips, ExxonMobil, Chevron, Tesla consistently outperformed across multiple crises

📉 **2008 Was Brutal**: Most severe crisis with -26% average return and catastrophic finance sector losses (-44% avg)

## 🚀 Features

### 1. **Automated Data Pipeline**
- Real-time data collection from Yahoo Finance API (97 companies)
- Quarterly financial statement processing (balance sheet, income, cash flow)
- Feature engineering creating 13+ financial health metrics
- Handles 282 company-crisis observations automatically

### 2. **Interactive Analytics Dashboard** (Streamlit)
- Real-time crisis performance comparison
- Sector and company deep-dive analysis
- Risk assessment calculator
- 4 comprehensive analysis modules

### 3. **Statistical Analysis Framework**
- Cross-crisis performance patterns
- Correlation analysis of financial metrics
- Sector performance benchmarking
- Time-series trend identification

### 4. **Professional Visualizations**
- Crisis comparison charts
- Sector performance heatmaps
- Financial metrics correlation plots
- Company performance trajectories

## 📁 Project Structure

```
ML_Project/
├── data/
│   ├── raw/                    # Raw API data (97 companies × 3 crises)
│   ├── processed/              # Cleaned datasets with engineered features
│   └── external/               # Economic indicators (FRED)
├── src/
│   ├── data/
│   │   ├── collectors.py       # Automated data collection
│   │   └── processors.py       # ETL pipeline
│   ├── features/
│   │   └── financial_metrics.py # Feature engineering (13+ metrics)
│   ├── models/
│   │   └── train_models.py     # Analysis & modeling
│   └── analysis/
│       └── crisis_analysis.py  # Statistical analysis
├── models/
│   ├── trained/                # Saved models & scalers
│   └── plots/                  # Performance visualizations
├── docs/
│   ├── images/                 # Analysis charts & dashboard screenshots
│   └── key_insights.txt        # Summary findings
├── app.py                      # Interactive Streamlit dashboard
├── requirements.txt
└── README.md
```

## 🛠️ Technologies & Skills Demonstrated

### Data Engineering
- **APIs**: `yfinance`, `pandas-datareader` for automated data collection
- **ETL Pipeline**: Custom data processing with validation and error handling
- **Feature Engineering**: 13+ financial metrics from raw statements

### Data Analysis
- **Statistical Analysis**: Correlation, distribution, trend analysis
- **Python Libraries**: `pandas`, `numpy`, `scipy`
- **Time-Series**: Multi-period crisis comparison

### Visualization & Communication
- **Interactive Dashboard**: `streamlit` with 4 analysis modules
- **Charts**: `plotly`, `matplotlib`, `seaborn`
- **Reporting**: Automated insight generation

### Machine Learning (Supporting Role)
- **Frameworks**: `scikit-learn`, `xgboost`
- **Models**: Random Forest, Gradient Boosting, Ridge Regression
- **Validation**: Time-series aware train/test splits

## 📊 Dataset

### Coverage
- **97 companies** from S&P 100 index
- **3 crisis periods**: 2008 Financial Crisis, 2020 COVID-19, 2022 Inflation
- **282 observations** (company × crisis combinations)
- **18-year timespan** (2007-2024)

### Features Engineered
1. **Liquidity Ratios**: Current ratio, quick ratio, cash ratio
2. **Leverage Ratios**: Debt-to-equity, debt-to-assets, equity ratio
3. **Profitability Metrics**: Profit margin, ROA, ROE
4. **Cash Flow**: Operating cash flow, free cash flow
5. **Market Metrics**: Pre-crisis volatility, trading volume

### Performance Targets
- **Return**: Total return during crisis period
- **Max Drawdown**: Worst peak-to-trough decline
- **Volatility**: Annualized price volatility

## 🎓 Methodology

### Phase 1: Data Collection
```bash
python src/data/collectors.py
```
- Automated API calls to Yahoo Finance
- Downloads historical prices + quarterly financials
- Collects macroeconomic indicators from FRED
- Implements rate limiting and error handling

### Phase 2: Data Processing
```bash
python src/data/processors.py
```
- Calculates crisis-period returns and drawdowns
- Handles missing data with median imputation
- Creates time-aligned feature sets
- Validates data quality

### Phase 3: Feature Engineering
```bash
python src/features/financial_metrics.py
```
- Computes 13+ financial health metrics
- Generates pre-crisis snapshots (90 days before)
- Merges features with performance outcomes
- Handles timezone and date alignment

### Phase 4: Statistical Analysis
```bash
python src/analysis/crisis_analysis.py
```
- Cross-crisis performance comparison
- Sector resilience patterns
- Financial metric correlations
- Generates 8+ visualizations

### Phase 5: Interactive Dashboard
```bash
streamlit run app.py
```
- 4-tab dashboard interface
- Real-time filtering and exploration
- Company lookup and comparison
- Risk assessment tools

## 🚀 Getting Started

### Prerequisites
```bash
Python 3.8 or higher
pip (Python package manager)
```

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/mohamedfahmyyy/crisis-resilience-analytics.git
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

4. **Run full analysis** (Optional - processed data included)
```bash
python src/data/collectors.py       # Collect data (~30 min)
python src/data/processors.py       # Process data
python src/features/financial_metrics.py  # Engineer features
python src/analysis/crisis_analysis.py    # Generate insights
```

5. **Launch interactive dashboard**
```bash
streamlit run app.py
```

Dashboard opens at `http://localhost:8501`

## 📈 Key Findings

### 1. Volatility Predicts Resilience
Pre-crisis volatility shows **40% correlation** with crisis performance - the strongest predictor among all financial metrics. Companies with stable price history weather crises significantly better.

### 2. Sector Performance Varies By Crisis Type

| Sector | 2008 Financial | 2020 COVID | 2022 Inflation |
|--------|---------------|------------|----------------|
| **Energy** | -28% | -20% | **+71%** ✅ |
| **Healthcare** | -24% | **+4%** ✅ | +7% |
| **Finance** | **-44%** ❌ | -25% | -17% |
| **Technology** | -31% | +2% | -39% |
| **Consumer** | -19% | -6% | -13% |

### 3. Learning From History
Finance sector showed marked improvement: average drawdown reduced from -76% (2008) to -46% (2020), indicating better risk management post-2008 reforms.

### 4. Top Resilient Companies
Across all three crises, these companies consistently outperformed:
1. **Netflix** (NFLX) - Avg resilience score: 1.85
2. **ConocoPhillips** (COP) - Avg return: +26%
3. **ExxonMobil** (XOM) - Strong inflation hedge
4. **Chevron** (CVX) - Defensive energy play
5. **Tesla** (TSLA) - High growth resilience

### 5. Crisis Severity Ranking
1. **2008 Financial Crisis**: Most severe (-26% avg return, -55% max drawdown)
2. **2022 Inflation**: Second worst (-16% avg return, -37% max drawdown)
3. **2020 COVID-19**: Fastest recovery (-14% avg return, -34% max drawdown)

## 🎯 Business Applications

### For Portfolio Managers
- Identify defensive stocks for crisis hedging
- Sector allocation during uncertainty
- Resilience scoring for holdings

### For Risk Analysts
- Early warning indicators
- Drawdown estimation
- Scenario planning

### For Researchers
- Crisis pattern analysis
- Financial metric effectiveness
- Cross-crisis comparison framework

## 🔮 Future Enhancements

- [ ] Expand to full S&P 500 coverage
- [ ] Add more historical crises (Dot-com, 1987)
- [ ] Real-time data updates via scheduled jobs
- [ ] Sentiment analysis from news/earnings calls
- [ ] Cloud deployment (AWS/Streamlit Cloud)
- [ ] REST API for programmatic access
- [ ] PDF report generation

## 📝 Technical Challenges Solved

1. **Timezone Handling**: Harmonized UTC and timezone-naive timestamps across data sources
2. **Missing Data**: Intelligent imputation using sector medians
3. **API Rate Limiting**: Implemented exponential backoff and caching
4. **Feature Alignment**: Synchronized quarterly financials with daily prices
5. **Outlier Management**: Used percentile-based filtering for robust analysis

## 📚 References & Inspiration

- Federal Reserve Economic Data (FRED)
- Yahoo Finance API
- "Quantitative Momentum" - Wesley Gray, Jack Vogel
- "Machine Learning for Asset Managers" - Marcos López de Prado
- S&P 500 Historical Data Analysis

## 👤 Author

**Mohamed Fahmy**
- GitHub: [@mohamedfahmyyy](https://github.com/mohamedfahmyyy)
- LinkedIn: [Mohamed Hassan](https://www.linkedin.com/in/mohamed-hassan-27901330a?utm_source=share&utm_campaign=share_via&utm_content=profile&utm_medium=ios_app)
- Email: moh365fahmey@gmail.com


## 🙏 Acknowledgments

- Data provided by Yahoo Finance and FRED
- Built with Python's data science ecosystem
- Inspired by quantitative finance research

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

**⭐ If you found this project insightful, please consider giving it a star!**

*Built as a demonstration of end-to-end data analytics capabilities - from data collection to interactive visualization.*