import pandas as pd
import numpy as np

class FinancialMetrics:
    
    @staticmethod
    def calculate_performance_metrics(prices, start_date, end_date):
        """Calculate performance during a specific period"""
        try:
            # Convert index to string for filtering
            prices_copy = prices.copy()
            prices_copy.index = prices_copy.index.astype(str)
            
            # Filter rows where index is between dates
            mask = (prices_copy.index >= start_date) & (prices_copy.index <= end_date)
            period_prices = prices_copy[mask]
            
            if len(period_prices) < 2:
                return None
            
            close_prices = pd.to_numeric(period_prices['Close'], errors='coerce')
            returns = close_prices.pct_change()
            
            metrics = {
                'cumulative_return': (close_prices.iloc[-1] / close_prices.iloc[0] - 1) * 100,
                'max_drawdown': ((close_prices / close_prices.cummax() - 1) * 100).min(),
                'volatility': returns.std() * np.sqrt(252) * 100 if returns.std() > 0 else 0,
                'sharpe_ratio': (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0
            }
            return metrics
        except Exception as e:
            print(f"Error: {e}")
            return None


if __name__ == "__main__":
    ticker = 'AAPL'
    prices = pd.read_csv(f'data/raw/{ticker}_prices.csv', index_col=0, parse_dates=True)
    
    calc = FinancialMetrics()
    
    perf_2008 = calc.calculate_performance_metrics(prices, '2008-01-01', '2009-06-01')
    print("\n2008 Crisis Performance (AAPL):")
    if perf_2008:
        for key, val in perf_2008.items():
            print(f"{key}: {val:.2f}")
    
    perf_2020 = calc.calculate_performance_metrics(prices, '2020-02-01', '2020-04-01')
    print("\n2020 COVID Performance (AAPL):")
    if perf_2020:
        for key, val in perf_2020.items():
            print(f"{key}: {val:.2f}")