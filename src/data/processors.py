"""
Data processing and cleaning.
"""

import pandas as pd
import numpy as np
import os
import logging
from typing import Dict, List, Tuple
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataProcessor:
    """Process and clean raw data."""
    
    def __init__(
        self, 
        raw_dir: str = 'data/raw',
        processed_dir: str = 'data/processed'
    ):
        self.raw_dir = raw_dir
        self.processed_dir = processed_dir
        os.makedirs(processed_dir, exist_ok=True)
    
    def load_company_data(self, ticker: str) -> Dict[str, pd.DataFrame]:
        """Load all data for a company."""
        data = {}
        
        for data_type in ['prices', 'financials', 'balance_sheet', 'cashflow']:
            filepath = os.path.join(self.raw_dir, f"{ticker}_{data_type}.csv")
            
            if os.path.exists(filepath):
                df = pd.read_csv(filepath, index_col=0)
                
                # Convert index to datetime and strip timezone
                if data_type == 'prices':
                    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
                else:
                    try:
                        df.index = pd.to_datetime(df.index)
                    except:
                        pass  # Keep as-is if conversion fails
                
                data[data_type] = df
            else:
                logger.warning(f"Missing {data_type} for {ticker}")
        
        return data
    
    def get_available_tickers(self) -> List[str]:
        """Get list of tickers with data."""
        files = os.listdir(self.raw_dir)
        tickers = set()
        
        for f in files:
            if f.endswith('_prices.csv'):
                ticker = f.replace('_prices.csv', '')
                tickers.add(ticker)
        
        return sorted(list(tickers))
    
    def calculate_crisis_performance(
        self, 
        prices: pd.DataFrame,
        crisis_periods: Dict[str, Tuple[str, str]]
    ) -> pd.DataFrame:
        """Calculate performance metrics during crisis periods."""
        
        results = []
        
        for crisis_name, (start, end) in crisis_periods.items():
            try:
                # Convert dates to timezone-naive timestamps
                start_dt = pd.Timestamp(start)
                end_dt = pd.Timestamp(end)
                
                crisis_prices = prices.loc[start_dt:end_dt, 'Close']
                
                if len(crisis_prices) < 10:  # Need minimum data
                    continue
                
                # Calculate metrics
                start_price = crisis_prices.iloc[0]
                end_price = crisis_prices.iloc[-1]
                min_price = crisis_prices.min()
                max_price = crisis_prices.max()
                
                performance = {
                    'crisis': crisis_name,
                    'start_date': start,
                    'end_date': end,
                    'return': (end_price / start_price - 1) * 100,
                    'max_drawdown': (min_price / crisis_prices.iloc[0] - 1) * 100,
                    'volatility': crisis_prices.pct_change().std() * np.sqrt(252) * 100,
                    'days': len(crisis_prices)
                }
                
                results.append(performance)
                
            except Exception as e:
                logger.error(f"Error calculating {crisis_name}: {e}")
        
        return pd.DataFrame(results)
    
    def process_all_companies(
        self, 
        crisis_periods: Dict[str, Tuple[str, str]]
    ) -> pd.DataFrame:
        """Process all companies and create master dataset."""
        
        tickers = self.get_available_tickers()
        logger.info(f"Processing {len(tickers)} companies...")
        
        all_data = []
        
        for ticker in tickers:
            try:
                data = self.load_company_data(ticker)
                
                if 'prices' not in data:
                    continue
                
                # Calculate crisis performance
                crisis_perf = self.calculate_crisis_performance(
                    data['prices'], 
                    crisis_periods
                )
                crisis_perf['ticker'] = ticker
                
                all_data.append(crisis_perf)
                logger.info(f"✓ Processed {ticker}")
                
            except Exception as e:
                logger.error(f"✗ Error processing {ticker}: {e}")
        
        # Combine all data
        if not all_data:
            logger.error("No data was successfully processed!")
            return pd.DataFrame(columns=['ticker', 'crisis', 'start_date', 'end_date', 'return', 'max_drawdown', 'volatility', 'days'])
        
        master_df = pd.concat(all_data, ignore_index=True)
        
        # Save
        output_path = os.path.join(self.processed_dir, 'crisis_performance.csv')
        master_df.to_csv(output_path, index=False)
        
        logger.info(f"Processed data shape: {master_df.shape}")
        return master_df


# Define crisis periods
CRISIS_PERIODS = {
    '2008_financial': ('2007-12-01', '2009-06-30'),
    '2020_covid': ('2020-02-01', '2020-04-30'),
    '2022_inflation': ('2022-01-01', '2022-10-31')
}


if __name__ == "__main__":
    processor = DataProcessor()
    
    # Process all companies
    df = processor.process_all_companies(CRISIS_PERIODS)
    
    print(f"\n✓ Processed {len(df)} company-crisis observations")
    print(f"\nColumns: {df.columns.tolist()}")
    
    if len(df) > 0:
        print(f"\nSample data:")
        print(df.head())
        
        # Basic stats
        print(f"\nCrisis breakdown:")
        print(df.groupby('crisis').size())
    else:
        print("\n⚠ WARNING: No data was processed! Check the errors above.")