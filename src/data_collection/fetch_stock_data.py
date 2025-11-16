import yfinance as yf
import pandas as pd
from datetime import datetime
import os
import sys
sys.path.append('.')
from config.sp100_tickers import SP100_TICKERS

class StockDataCollector:
    def __init__(self):
        self.data_dir = 'data/raw'
        os.makedirs(self.data_dir, exist_ok=True)
    
    def fetch_company_data(self, ticker, start_date, end_date):
        """Fetch stock price and basic financials for a company"""
        try:
            stock = yf.Ticker(ticker)
            
            # Get historical price data
            hist = stock.history(start=start_date, end=end_date)
            
            # Get financials
            financials = stock.financials
            balance_sheet = stock.balance_sheet
            cashflow = stock.cashflow
            
            return {
                'ticker': ticker,
                'price_history': hist,
                'financials': financials,
                'balance_sheet': balance_sheet,
                'cashflow': cashflow
            }
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")
            return None
    
    def save_data(self, data, ticker):
        """Save data to CSV"""
        if data:
            data['price_history'].to_csv(
                f"{self.data_dir}/{ticker}_prices.csv"
            )
            data['financials'].to_csv(
                f"{self.data_dir}/{ticker}_financials.csv"
            )
            data['balance_sheet'].to_csv(
                f"{self.data_dir}/{ticker}_balance_sheet.csv"
            )
            data['cashflow'].to_csv(
                f"{self.data_dir}/{ticker}_cashflow.csv"
            )
            print(f"Saved data for {ticker}")

if __name__ == "__main__":
    collector = StockDataCollector()
    
    # Use S&P 100 companies
    for ticker in SP100_TICKERS:
        print(f"Fetching {ticker}...")
        data = collector.fetch_company_data(
            ticker, 
            start_date='2007-01-01', 
            end_date='2024-12-31'
        )
        collector.save_data(data, ticker)
        print(f"✓ {ticker} complete\n")