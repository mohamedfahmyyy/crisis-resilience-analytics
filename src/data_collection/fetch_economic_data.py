import pandas_datareader as pdr
from datetime import datetime
import pandas as pd
import os

class EconomicDataCollector:
    def __init__(self):
        self.data_dir = 'data/external'
        os.makedirs(self.data_dir, exist_ok=True)
        self.fred_indicators = {
            'GDP': 'GDP',
            'UNEMPLOYMENT': 'UNRATE',
            'INFLATION': 'CPIAUCSL',
            'FED_FUNDS': 'FEDFUNDS',
            'VIX': 'VIXCLS',
            'YIELD_10Y': 'DGS10',
            'YIELD_2Y': 'DGS2',
        }
    
    def fetch_fred_data(self, start_date, end_date):
        """Fetch economic indicators from FRED"""
        economic_data = {}
        
        for name, series_id in self.fred_indicators.items():
            try:
                data = pdr.DataReader(
                    series_id, 
                    'fred', 
                    start_date, 
                    end_date
                )
                economic_data[name] = data
                print(f"Fetched {name}")
            except Exception as e:
                print(f"Error fetching {name}: {e}")
        
        return economic_data
    
    def save_data(self, economic_data):
        """Save to CSV"""
        for name, data in economic_data.items():
            data.to_csv(f"{self.data_dir}/{name}.csv")
        print(f"Saved {len(economic_data)} economic indicators")

if __name__ == "__main__":
    collector = EconomicDataCollector()
    data = collector.fetch_fred_data('2007-01-01', '2024-12-31')
    collector.save_data(data)