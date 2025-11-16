"""
Data collection for crisis resilience analysis.
"""

import yfinance as yf
import pandas as pd
import pandas_datareader as pdr
from datetime import datetime
import os
import logging
from typing import List, Dict, Optional
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StockDataCollector:
    """Collect stock and financial data."""
    
    def __init__(self, data_dir: str = 'data/raw'):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
    
    def fetch_company_data(
        self, 
        ticker: str, 
        start_date: str = '2007-01-01',
        end_date: str = '2024-12-31'
    ) -> Optional[Dict[str, pd.DataFrame]]:
        """Fetch all data for a company."""
        try:
            stock = yf.Ticker(ticker)
            
            # Price data
            prices = stock.history(start=start_date, end=end_date)
            
            # Financial statements (quarterly)
            financials = stock.quarterly_financials
            balance_sheet = stock.quarterly_balance_sheet
            cashflow = stock.quarterly_cashflow
            
            # Basic info
            info = stock.info
            
            data = {
                'prices': prices,
                'financials': financials,
                'balance_sheet': balance_sheet,
                'cashflow': cashflow,
                'info': pd.DataFrame([info])
            }
            
            logger.info(f"✓ Fetched {ticker}")
            return data
            
        except Exception as e:
            logger.error(f"✗ Error fetching {ticker}: {e}")
            return None
    
    def fetch_multiple_companies(
        self, 
        tickers: List[str],
        delay: float = 1.0
    ) -> Dict[str, Dict]:
        """Fetch data for multiple companies with rate limiting."""
        results = {}
        
        for i, ticker in enumerate(tickers):
            logger.info(f"Fetching {i+1}/{len(tickers)}: {ticker}")
            data = self.fetch_company_data(ticker)
            
            if data:
                results[ticker] = data
                self.save_company_data(ticker, data)
            
            time.sleep(delay)  # Rate limiting
        
        logger.info(f"Successfully fetched {len(results)}/{len(tickers)} companies")
        return results
    
    def save_company_data(self, ticker: str, data: Dict) -> None:
        """Save data to CSV."""
        for key, df in data.items():
            if isinstance(df, pd.DataFrame) and not df.empty:
                filepath = os.path.join(self.data_dir, f"{ticker}_{key}.csv")
                df.to_csv(filepath)


class EconomicDataCollector:
    """Collect macroeconomic indicators from FRED."""
    
    def __init__(self, data_dir: str = 'data/external'):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
        # Key economic indicators
        self.indicators = {
            'GDP': 'GDP',
            'UNEMPLOYMENT': 'UNRATE',
            'INFLATION': 'CPIAUCSL',
            'FED_FUNDS': 'FEDFUNDS',
            'VIX': 'VIXCLS',
            'YIELD_10Y': 'DGS10',
            'YIELD_2Y': 'DGS2',
            'SP500': '^GSPC',
        }
    
    def fetch_all_indicators(
        self,
        start_date: str = '2007-01-01',
        end_date: str = '2024-12-31'
    ) -> pd.DataFrame:
        """Fetch all economic indicators."""
        data_dict = {}
        
        for name, series_id in self.indicators.items():
            try:
                if series_id.startswith('^'):
                    # Stock index via yfinance
                    df = yf.download(series_id, start=start_date, end=end_date, progress=False)
                    data_dict[name] = df['Close'].squeeze()  # Convert to 1D
                else:
                    # FRED data
                    df = pdr.DataReader(series_id, 'fred', start_date, end_date)
                    data_dict[name] = df.iloc[:, 0]
                
                logger.info(f"✓ Fetched {name}")
                
            except Exception as e:
                logger.error(f"✗ Error fetching {name}: {e}")
        
        # Combine into single DataFrame
        economic_data = pd.DataFrame(data_dict)
        
        # Save
        filepath = os.path.join(self.data_dir, 'economic_indicators.csv')
        economic_data.to_csv(filepath)
        
        logger.info(f"Saved economic data: {economic_data.shape}")
        return economic_data


# Usage script
if __name__ == "__main__":
    # S&P 100 tickers (subset for testing)
    test_tickers = [
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'BRK.B',
        'JPM', 'JNJ', 'V', 'PG', 'UNH', 'MA', 'HD', 'CVX', 'MRK', 'ABBV',
        'BAC', 'KO', 'PEP', 'COST', 'TMO', 'MCD', 'CSCO', 'ACN', 'ABT',
        'WMT', 'DHR', 'VZ', 'ADBE', 'CMCSA', 'NKE', 'INTC', 'DIS', 'NEE',
        'TXN', 'BMY', 'PM', 'UPS', 'RTX', 'HON', 'QCOM', 'LOW', 'ORCL',
        'AMGN', 'IBM', 'BA', 'CAT', 'GE', 'SBUX', 'AMD', 'INTU', 'AMAT',
        'AXP', 'BKNG', 'GILD', 'MMM', 'MDT', 'NOW', 'BLK', 'ISRG', 'LMT'
    ]
    
    # Collect stock data
    stock_collector = StockDataCollector()
    stock_collector.fetch_multiple_companies(test_tickers[:20])  # Start with 20
    
    # Collect economic data
    econ_collector = EconomicDataCollector()
    econ_collector.fetch_all_indicators()
    
    print("✓ Data collection complete!")