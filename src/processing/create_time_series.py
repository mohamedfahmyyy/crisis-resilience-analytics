import pandas as pd
import numpy as np
from datetime import datetime
import sys
sys.path.append('.')
from config.sp100_tickers import SP100_TICKERS
from config.sector_mapping import SECTOR_MAPPING

def create_monthly_sector_returns():
    """Calculate monthly returns for each sector"""
    
    results = []
    
    for ticker in SP100_TICKERS:
        if ticker not in SECTOR_MAPPING:
            continue
        
        sector = SECTOR_MAPPING[ticker]
        
        try:
            prices = pd.read_csv(f'data/raw/{ticker}_prices.csv', index_col=0, parse_dates=True)
            prices.index = pd.to_datetime(prices.index.astype(str))
            
            # Resample to monthly
            monthly = prices['Close'].resample('M').last()
            monthly_returns = monthly.pct_change() * 100
            
            for date, ret in monthly_returns.items():
                results.append({
                    'date': date,
                    'ticker': ticker,
                    'sector': sector,
                    'monthly_return': ret
                })
        except Exception as e:
            print(f"Error with {ticker}: {e}")
            continue
    
    df = pd.DataFrame(results)
    
    # Average by sector and month
    sector_monthly = df.groupby(['date', 'sector'])['monthly_return'].mean().reset_index()
    
    return sector_monthly

def load_economic_indicators():
    """Load and prepare economic indicators"""
    
    indicators = {}
    
    # Load each indicator
    for name in ['VIX', 'UNEMPLOYMENT', 'INFLATION', 'FED_FUNDS', 'YIELD_10Y', 'YIELD_2Y']:
        try:
            data = pd.read_csv(f'data/external/{name}.csv', index_col=0, parse_dates=True)
            data.index = pd.to_datetime(data.index)
            
            # Resample to monthly (last value of month)
            monthly = data.resample('M').last()
            indicators[name] = monthly
        except Exception as e:
            print(f"Error loading {name}: {e}")
    
    # Combine all indicators
    combined = pd.DataFrame()
    for name, data in indicators.items():
        combined[name] = data.iloc[:, 0]  # Take first column
    
    # Calculate derived features
    combined['yield_curve'] = combined['YIELD_10Y'] - combined['YIELD_2Y']  # Inversion signal
    combined['VIX_change'] = combined['VIX'].pct_change()
    combined['inflation_change'] = combined['INFLATION'].pct_change()
    
    return combined

def create_modeling_dataset():
    """Combine sector returns with economic indicators"""
    
    print("Creating monthly sector returns...")
    sector_returns = create_monthly_sector_returns()
    
    print("Loading economic indicators...")
    econ_data = load_economic_indicators()
    
    # Merge on date
    df = sector_returns.copy()
    df['date'] = pd.to_datetime(df['date'])
    
    # Add economic indicators (lagged by 1 month - use previous month's indicators)
    df = df.sort_values('date')
    
    for col in econ_data.columns:
        df[f'{col}_lag1'] = df['date'].map(
            lambda x: econ_data.loc[x - pd.DateOffset(months=1), col] 
            if x - pd.DateOffset(months=1) in econ_data.index else np.nan
        )
    
    # Create target: crash = monthly return < -10%
    df['crash'] = (df['monthly_return'] < -10).astype(int)
    
    # Drop rows with missing data
    df = df.dropna()
    
    print(f"\nDataset created: {len(df)} rows")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"\nCrash distribution:\n{df['crash'].value_counts()}")
    print(f"\nSector distribution:\n{df['sector'].value_counts()}")
    
    # Save
    df.to_csv('data/processed/modeling_dataset.csv', index=False)
    print("\n✅ Saved to data/processed/modeling_dataset.csv")
    
    return df

if __name__ == "__main__":
    df = create_modeling_dataset()
    print("\nFirst few rows:")
    print(df.head(10))