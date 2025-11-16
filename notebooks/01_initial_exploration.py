import pandas as pd
import matplotlib.pyplot as plt
import os

# Load one company as test
ticker = 'AAPL'
prices = pd.read_csv(f'data/raw/{ticker}_prices.csv', index_col=0, parse_dates=True)

# Plot price during crisis periods
fig, ax = plt.subplots(figsize=(15, 6))
prices['Close'].plot(ax=ax)

# Mark crisis periods
crisis_periods = {
    '2008 Financial Crisis': ('2007-12-01', '2009-06-01'),
    '2020 COVID': ('2020-02-01', '2020-04-01'),
    '2022 Inflation': ('2022-01-01', '2022-10-01')
}

for crisis, (start, end) in crisis_periods.items():
    ax.axvspan(start, end, alpha=0.3, label=crisis)

ax.legend()
ax.set_title(f'{ticker} Stock Price with Crisis Periods')
plt.tight_layout()

# Save it
output_path = 'docs/initial_price_analysis.png'
plt.savefig(output_path, dpi=100)
print(f"Saved chart to {output_path}")

# Calculate simple drawdown
prices['Drawdown'] = (prices['Close'] / prices['Close'].cummax() - 1) * 100

print("\nDrawdown analysis complete!")
print("Chart saved to docs/initial_price_analysis.png")