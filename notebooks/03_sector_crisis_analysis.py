import pandas as pd
import numpy as np
import sys
sys.path.append('.')
from config.sp100_tickers import SP100_TICKERS
from config.sector_mapping import SECTOR_MAPPING

# Crisis periods
CRISES = {
    '2008 Financial Crisis': ('2008-01-01', '2009-06-01'),
    '2020 COVID': ('2020-02-01', '2020-04-01'),
    '2022 Inflation': ('2022-01-01', '2022-10-01')
}

results = []

for ticker in SP100_TICKERS:
    if ticker not in SECTOR_MAPPING:
        continue  # Skip unmapped tickers
    
    sector = SECTOR_MAPPING[ticker]
    
    try:
        prices = pd.read_csv(f'data/raw/{ticker}_prices.csv', index_col=0, parse_dates=True)
        
        for crisis_name, (start, end) in CRISES.items():
            prices_copy = prices.copy()
            prices_copy.index = prices_copy.index.astype(str)
            
            mask = (prices_copy.index >= start) & (prices_copy.index <= end)
            period = prices_copy[mask]
            
            if len(period) > 1:
                close = pd.to_numeric(period['Close'], errors='coerce')
                crisis_return = (close.iloc[-1] / close.iloc[0] - 1) * 100
            else:
                crisis_return = np.nan
            
            results.append({
                'ticker': ticker,
                'sector': sector,
                'crisis': crisis_name,
                'crisis_return': crisis_return
            })
    except Exception as e:
        continue

df = pd.DataFrame(results)

# Analysis by sector
print("\n" + "="*80)
print("SECTOR-BASED CRISIS ANALYSIS: Which Sectors Get Hit Hardest in Each Crisis?")
print("="*80)

for crisis in df['crisis'].unique():
    crisis_df = df[df['crisis'] == crisis]
    
    print(f"\n{crisis}")
    print("-" * 80)
    
    # Average performance by sector
    sector_performance = crisis_df.groupby('sector')['crisis_return'].agg(['mean', 'std', 'count'])
    sector_performance = sector_performance.sort_values('mean')
    
    print("\nSector Performance (sorted by average return):")
    print(sector_performance)
    
    print(f"\nWorst hit sectors:")
    print(sector_performance.head(3))
    
    print(f"\nBest survivors:")
    print(sector_performance.tail(3))

# Save
df.to_csv('data/processed/sector_crisis_analysis.csv', index=False)
print("\n✅ Saved to data/processed/sector_crisis_analysis.csv")