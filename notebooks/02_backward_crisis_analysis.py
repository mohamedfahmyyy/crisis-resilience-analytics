import pandas as pd
import numpy as np
import sys
sys.path.append('.')
from config.sp100_tickers import SP100_TICKERS

# Crisis periods
CRISES = {
    '2008 Financial Crisis': ('2008-01-01', '2009-06-01'),
    '2020 COVID': ('2020-02-01', '2020-04-01'),
    '2022 Inflation': ('2022-01-01', '2022-10-01')
}

tickers = SP100_TICKERS  # Now using all 100 companies
results = []

for ticker in tickers:
    try:
        prices = pd.read_csv(f'data/raw/{ticker}_prices.csv', index_col=0, parse_dates=True)
        balance_sheet = pd.read_csv(f'data/raw/{ticker}_balance_sheet.csv', index_col=0)
        
        # Get most recent column (most recent date)
        most_recent_col = balance_sheet.columns[0]
        bs_data = balance_sheet[most_recent_col]
        
        # Extract metrics (these are row names, not column names)
        current_assets = float(bs_data.get('Current Assets', 0)) if 'Current Assets' in bs_data.index else np.nan
        current_liabilities = float(bs_data.get('Current Liabilities', 0)) if 'Current Liabilities' in bs_data.index else np.nan
        total_debt = float(bs_data.get('Total Debt', 0)) if 'Total Debt' in bs_data.index else np.nan
        total_equity = float(bs_data.get('Stockholders Equity', 0)) if 'Stockholders Equity' in bs_data.index else np.nan
        
        current_ratio = current_assets / current_liabilities if current_liabilities > 0 else np.nan
        debt_to_equity = total_debt / total_equity if total_equity > 0 else np.nan
        
        # Calculate performance in each crisis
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
                'crisis': crisis_name,
                'current_ratio': current_ratio,
                'debt_to_equity': debt_to_equity,
                'crisis_return': crisis_return
            })
    except Exception as e:
        print(f"Error with {ticker}: {e}")
        continue

df = pd.DataFrame(results)

# Analysis
print("\n" + "="*70)
print("BACKWARD CRISIS ANALYSIS: Do Better Metrics Predict Better Performance?")
print("="*70)

for crisis in df['crisis'].unique():
    crisis_df = df[df['crisis'] == crisis]
    
    print(f"\n{crisis}")
    print("-" * 70)
    
    # Correlation: liquidity vs performance
    corr_liquidity = crisis_df['current_ratio'].corr(crisis_df['crisis_return'])
    corr_leverage = crisis_df['debt_to_equity'].corr(crisis_df['crisis_return'])
    
    print(f"Correlation (Current Ratio vs Crisis Return): {corr_liquidity:.3f}")
    print(f"Interpretation: {'HIGH liquidity = BETTER survival' if corr_liquidity > 0.3 else 'Weak or no relationship'}")
    
    print(f"\nCorrelation (Debt-to-Equity vs Crisis Return): {corr_leverage:.3f}")
    print(f"Interpretation: {'HIGH leverage = WORSE survival' if corr_leverage < -0.3 else 'Weak or no relationship'}")
    
    print(f"\nAverage crisis return: {crisis_df['crisis_return'].mean():.2f}%")
    print(f"\nBest survivors (highest return):")
    print(crisis_df.nlargest(3, 'crisis_return')[['ticker', 'crisis_return', 'current_ratio', 'debt_to_equity']])
    
    print(f"\nWorst performers (lowest return):")
    print(crisis_df.nsmallest(3, 'crisis_return')[['ticker', 'crisis_return', 'current_ratio', 'debt_to_equity']])

# Save
df.to_csv('data/processed/backward_crisis_analysis.csv', index=False)
print("\n✅ Saved to data/processed/backward_crisis_analysis.csv")