"""
Financial metrics calculation for ML features.
"""

import pandas as pd
import numpy as np
import logging
import os
from typing import Dict, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FinancialMetricsCalculator:
    """Calculate financial health metrics."""
    
    @staticmethod
    def calculate_liquidity_ratios(balance_sheet: pd.DataFrame) -> pd.Series:
        """Calculate liquidity metrics. Returns most recent quarter ratios."""
        try:
            # Get most recent quarter (first column)
            bs = balance_sheet.iloc[:, 0]
            
            # Extract key items (try different naming conventions)
            current_assets = bs.get('Current Assets', np.nan)
            current_liabilities = bs.get('Current Liabilities', np.nan)
            cash = bs.get('Cash And Cash Equivalents',
                         bs.get('CashAndCashEquivalents', np.nan))
            inventory = bs.get('Inventory', np.nan)
            
            current_ratio = current_assets / current_liabilities if pd.notna(current_liabilities) and current_liabilities != 0 else np.nan
            quick_ratio = (current_assets - inventory) / current_liabilities if pd.notna(current_liabilities) and current_liabilities != 0 and pd.notna(inventory) else np.nan
            cash_ratio = cash / current_liabilities if pd.notna(current_liabilities) and current_liabilities != 0 else np.nan

            metrics = {
                'current_ratio': current_ratio,
                'quick_ratio': quick_ratio,
                'cash_ratio': cash_ratio,
            }
            
            return pd.Series(metrics)
            
        except Exception as e:
            logger.error(f"Error calculating liquidity: {e}")
            return pd.Series({'current_ratio': np.nan, 'quick_ratio': np.nan, 'cash_ratio': np.nan})
    
    @staticmethod
    def calculate_leverage_ratios(balance_sheet: pd.DataFrame) -> pd.Series:
        """Calculate leverage/solvency metrics."""
        try:
            bs = balance_sheet.iloc[:, 0]
            
            total_debt = bs.get('Total Debt', 
                              bs.get('TotalDebt', np.nan))
            total_equity = bs.get('Stockholders Equity',
                                bs.get('StockholdersEquity', np.nan))
            total_assets = bs.get('Total Assets',
                                bs.get('TotalAssets', np.nan))
            
            debt_to_equity = total_debt / total_equity if pd.notna(total_equity) and total_equity != 0 else np.nan
            debt_to_assets = total_debt / total_assets if pd.notna(total_assets) and total_assets != 0 else np.nan
            equity_ratio = total_equity / total_assets if pd.notna(total_assets) and total_assets != 0 else np.nan

            metrics = {
                'debt_to_equity': debt_to_equity,
                'debt_to_assets': debt_to_assets,
                'equity_ratio': equity_ratio,
            }
            
            return pd.Series(metrics)
            
        except Exception as e:
            logger.error(f"Error calculating leverage: {e}")
            return pd.Series({'debt_to_equity': np.nan, 'debt_to_assets': np.nan, 'equity_ratio': np.nan})
    
    @staticmethod
    def calculate_profitability_ratios(
        financials: pd.DataFrame,
        balance_sheet: pd.DataFrame
    ) -> pd.Series:
        """Calculate profitability metrics."""
        try:
            fin = financials.iloc[:, 0]
            bs = balance_sheet.iloc[:, 0]
            
            revenue = fin.get('Total Revenue', 
                            fin.get('TotalRevenue', np.nan))
            net_income = fin.get('Net Income',
                               fin.get('NetIncome', np.nan))
            total_assets = bs.get('Total Assets', np.nan)
            total_equity = bs.get('Stockholders Equity', np.nan)
            
            metrics = {
                'profit_margin': net_income / revenue if revenue != 0 else np.nan,
                'roa': net_income / total_assets if total_assets != 0 else np.nan,
                'roe': net_income / total_equity if total_equity != 0 else np.nan,
            }
            
            return pd.Series(metrics)
            
        except Exception as e:
            logger.error(f"Error calculating profitability: {e}")
            return pd.Series({'profit_margin': np.nan, 'roa': np.nan, 'roe': np.nan})
    
    @staticmethod
    def calculate_cashflow_metrics(cashflow: pd.DataFrame) -> pd.Series:
        """Calculate cash flow metrics."""
        try:
            cf = cashflow.iloc[:, 0]
            
            operating_cf = cf.get('Operating Cash Flow', np.nan)
            free_cf = cf.get('Free Cash Flow', np.nan)

            metrics = {
                'operating_cashflow': operating_cf,
                'free_cashflow': free_cf,
            }
            
            return pd.Series(metrics)
            
        except Exception as e:
            logger.error(f"Error calculating cashflow: {e}")
            return pd.Series({'operating_cashflow': np.nan, 'free_cashflow': np.nan})
    
    @staticmethod
    def calculate_market_metrics(
        prices: pd.DataFrame,
        before_crisis_days: int = 90
    ) -> pd.Series:
        """Calculate market-based metrics."""
        try:
            # Use last 90 days before crisis as pre-crisis period
            recent_prices = prices.tail(before_crisis_days)
            
            returns = recent_prices['Close'].pct_change()
            
            metrics = {
                'volatility': returns.std() * np.sqrt(252) * 100,  # Annualized
                'beta': np.nan,  # Would need market data for proper calculation
                'avg_volume': recent_prices['Volume'].mean(),
            }
            
            return pd.Series(metrics)
            
        except Exception as e:
            logger.error(f"Error calculating market metrics: {e}")
            return pd.Series({'volatility': np.nan, 'beta': np.nan, 'avg_volume': np.nan})
    
    def calculate_all_metrics(
        self,
        ticker: str,
        data: Dict[str, pd.DataFrame],
        crisis_date: str
    ) -> pd.Series:
        """Calculate all metrics for a company before a crisis."""
        
        metrics = {}
        metrics['ticker'] = ticker
        
        # Filter prices before crisis
        prices_before = data['prices'][data['prices'].index < crisis_date]
        
        # Calculate each category
        if 'balance_sheet' in data and not data['balance_sheet'].empty:
            liquidity = self.calculate_liquidity_ratios(data['balance_sheet'])
            leverage = self.calculate_leverage_ratios(data['balance_sheet'])
            metrics.update(liquidity.to_dict())
            metrics.update(leverage.to_dict())
        
        if 'financials' in data and not data['financials'].empty and 'balance_sheet' in data:
            profitability = self.calculate_profitability_ratios(
                data['financials'], 
                data['balance_sheet']
            )
            metrics.update(profitability.to_dict())
        
        if 'cashflow' in data and not data['cashflow'].empty:
            cashflow = self.calculate_cashflow_metrics(data['cashflow'])
            metrics.update(cashflow.to_dict())
        
        if not prices_before.empty:
            market = self.calculate_market_metrics(prices_before)
            metrics.update(market.to_dict())
        
        return pd.Series(metrics)


class FeatureEngineer:
    """Create ML-ready features."""
    
    def __init__(self):
        self.metrics_calc = FinancialMetricsCalculator()
        self.raw_dir = 'data/raw'
        self.processed_dir = 'data/processed'
    
    def load_company_data(self, ticker: str) -> Dict[str, pd.DataFrame]:
        """Load company data."""
        data = {}
        
        for dtype in ['prices', 'balance_sheet', 'financials', 'cashflow']:
            path = os.path.join(self.raw_dir, f"{ticker}_{dtype}.csv")
            if os.path.exists(path):
                df = pd.read_csv(path, index_col=0)
                
                # Convert index to datetime for prices
                if dtype == 'prices':
                    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
                
                data[dtype] = df
        
        return data
    
    def create_features_for_crisis(
        self,
        crisis_name: str,
        crisis_start: str
    ) -> pd.DataFrame:
        """Create features for all companies before a specific crisis."""
        
        # Get all tickers
        files = os.listdir(self.raw_dir)
        tickers = list(set([f.split('_')[0] for f in files if f.endswith('.csv')]))
        
        logger.info(f"Creating features for {crisis_name} ({len(tickers)} companies)")
        
        all_features = []
        
        for ticker in tickers:
            try:
                data = self.load_company_data(ticker)
                
                if not data:
                    continue
                
                # Calculate metrics before crisis
                metrics = self.metrics_calc.calculate_all_metrics(
                    ticker,
                    data,
                    crisis_start
                )
                
                metrics['crisis'] = crisis_name
                all_features.append(metrics)
                
            except Exception as e:
                logger.error(f"Error with {ticker}: {e}")
        
        features_df = pd.DataFrame(all_features)
        logger.info(f"Created features: {features_df.shape}")
        
        return features_df
    
    def create_full_dataset(self) -> pd.DataFrame:
        """Create complete ML dataset."""
        
        crisis_periods = {
            '2008_financial': '2007-12-01',
            '2020_covid': '2020-02-01',
            '2022_inflation': '2022-01-01'
        }
        
        all_features = []
        
        for crisis_name, crisis_start in crisis_periods.items():
            features = self.create_features_for_crisis(crisis_name, crisis_start)
            all_features.append(features)
        
        full_dataset = pd.concat(all_features, ignore_index=True)
        
        # Load performance data
        perf_path = os.path.join(self.processed_dir, 'crisis_performance.csv')
        performance = pd.read_csv(perf_path)
        
        # Merge features with performance
        dataset = full_dataset.merge(
            performance[['ticker', 'crisis', 'return', 'max_drawdown', 'volatility']],
            on=['ticker', 'crisis'],
            how='inner',
            suffixes=('', '_perf')
        )
        
        # Save
        output_path = os.path.join(self.processed_dir, 'ml_dataset.csv')
        dataset.to_csv(output_path, index=False)
        
        logger.info(f"Final dataset: {dataset.shape}")
        feature_cols = [c for c in dataset.columns if c not in ['ticker', 'crisis', 'return', 'max_drawdown', 'volatility']]
        logger.info(f"Features: {feature_cols}")
        
        return dataset


if __name__ == "__main__":
    engineer = FeatureEngineer()
    dataset = engineer.create_full_dataset()
    
    print("\n✓ Feature engineering complete!")
    print(f"\nDataset shape: {dataset.shape}")
    print(f"\nFirst few rows:")
    print(dataset.head())
    print(f"\nMissing values:")
    print(dataset.isnull().sum())
    print(f"\nColumns:")
    print(dataset.columns.tolist())