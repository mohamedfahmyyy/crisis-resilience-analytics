import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('data/processed/sector_crisis_analysis.csv')

# Calculate average by sector and crisis
sector_avg = df.groupby(['crisis', 'sector'])['crisis_return'].mean().reset_index()

# Pivot for heatmap
heatmap_data = sector_avg.pivot(index='sector', columns='crisis', values='crisis_return')

# Sort sectors by 2022 performance for better visualization
heatmap_data = heatmap_data.sort_values('2022 Inflation')

# Create figure with 2 subplots
fig, axes = plt.subplots(1, 2, figsize=(18, 8))

# Heatmap
sns.heatmap(heatmap_data, annot=True, fmt='.1f', cmap='RdYlGn', center=0, 
            cbar_kws={'label': 'Return (%)'}, ax=axes[0], linewidths=0.5)
axes[0].set_title('Sector Performance Across Crises', fontsize=14, fontweight='bold')
axes[0].set_xlabel('')
axes[0].set_ylabel('Sector', fontsize=12)

# Bar chart for 2022 (most interesting - energy positive)
crisis_2022 = sector_avg[sector_avg['crisis'] == '2022 Inflation'].sort_values('crisis_return')
colors = ['red' if x < 0 else 'green' for x in crisis_2022['crisis_return']]
axes[1].barh(crisis_2022['sector'], crisis_2022['crisis_return'], color=colors, alpha=0.7)
axes[1].axvline(0, color='black', linestyle='--', linewidth=1)
axes[1].set_xlabel('Return (%)', fontsize=12)
axes[1].set_title('2022 Inflation Crisis: Energy Explodes, Tech Crashes', fontsize=14, fontweight='bold')
axes[1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('docs/sector_crisis_analysis.png', dpi=300, bbox_inches='tight')
print("✅ Saved visualization to docs/sector_crisis_analysis.png")

# Individual crisis comparisons
fig2, axes2 = plt.subplots(1, 3, figsize=(20, 6))

for idx, crisis in enumerate(['2008 Financial Crisis', '2020 COVID', '2022 Inflation']):
    crisis_data = sector_avg[sector_avg['crisis'] == crisis].sort_values('crisis_return')
    colors = ['darkred' if x < -30 else 'red' if x < 0 else 'green' for x in crisis_data['crisis_return']]
    
    axes2[idx].barh(crisis_data['sector'], crisis_data['crisis_return'], color=colors, alpha=0.7)
    axes2[idx].axvline(0, color='black', linestyle='--', linewidth=1)
    axes2[idx].set_xlabel('Return (%)', fontsize=11)
    axes2[idx].set_title(crisis, fontsize=12, fontweight='bold')
    axes2[idx].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig('docs/crisis_comparison.png', dpi=300, bbox_inches='tight')
print("✅ Saved comparison to docs/crisis_comparison.png")

plt.show()