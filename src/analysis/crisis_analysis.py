"""
Comprehensive Crisis Resilience Analysis
Generates insights and visualizations for the project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class CrisisAnalysis:
    """Analyze crisis resilience patterns across companies."""
    
    def __init__(self, data_path='data/processed/ml_dataset.csv'):
        self.df = pd.read_csv(data_path)
        self.results = {}
        
    def basic_statistics(self):
        """Generate basic statistics."""
        print("="*70)
        print("CRISIS RESILIENCE ANALYSIS - KEY STATISTICS")
        print("="*70)
        
        print(f"\nDataset Overview:")
        print(f"  Total observations: {len(self.df)}")
        print(f"  Unique companies: {self.df['ticker'].nunique()}")
        print(f"  Crisis periods analyzed: {self.df['crisis'].nunique()}")
        
        print(f"\nCrisis Breakdown:")
        print(self.df['crisis'].value_counts())
        
        print(f"\nPerformance Statistics:")
        print(self.df[['return', 'max_drawdown', 'volatility']].describe())
        
        # Winners vs Losers
        print(f"\nTop 10 Performers (by return):")
        top_10 = self.df.nlargest(10, 'return')[['ticker', 'crisis', 'return', 'max_drawdown']]
        print(top_10.to_string(index=False))
        
        print(f"\nWorst 10 Performers (by return):")
        worst_10 = self.df.nsmallest(10, 'return')[['ticker', 'crisis', 'return', 'max_drawdown']]
        print(worst_10.to_string(index=False))
        
    def crisis_comparison(self):
        """Compare performance across different crises."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Return distribution by crisis
        ax = axes[0, 0]
        self.df.boxplot(column='return', by='crisis', ax=ax)
        ax.set_title('Return Distribution by Crisis', fontsize=14, fontweight='bold')
        ax.set_xlabel('Crisis Period', fontsize=12)
        ax.set_ylabel('Return (%)', fontsize=12)
        plt.sca(ax)
        plt.xticks(rotation=45)
        
        # 2. Max Drawdown by crisis
        ax = axes[0, 1]
        self.df.boxplot(column='max_drawdown', by='crisis', ax=ax)
        ax.set_title('Max Drawdown by Crisis', fontsize=14, fontweight='bold')
        ax.set_xlabel('Crisis Period', fontsize=12)
        ax.set_ylabel('Max Drawdown (%)', fontsize=12)
        plt.sca(ax)
        plt.xticks(rotation=45)
        
        # 3. Volatility by crisis
        ax = axes[1, 0]
        crisis_stats = self.df.groupby('crisis')['return'].agg(['mean', 'std']).reset_index()
        crisis_stats.plot(x='crisis', y='mean', kind='bar', ax=ax, color='steelblue', legend=False)
        ax.set_title('Average Return by Crisis', fontsize=14, fontweight='bold')
        ax.set_xlabel('Crisis Period', fontsize=12)
        ax.set_ylabel('Average Return (%)', fontsize=12)
        ax.axhline(y=0, color='red', linestyle='--', linewidth=2)
        plt.sca(ax)
        plt.xticks(rotation=45)
        
        # 4. Crisis severity
        ax = axes[1, 1]
        severity = self.df.groupby('crisis')['max_drawdown'].mean().sort_values()
        severity.plot(kind='barh', ax=ax, color='coral')
        ax.set_title('Average Max Drawdown by Crisis', fontsize=14, fontweight='bold')
        ax.set_xlabel('Average Max Drawdown (%)', fontsize=12)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('docs/images/crisis_comparison.png', dpi=300, bbox_inches='tight')
        print("\n✓ Saved: docs/images/crisis_comparison.png")
        plt.close()
        
    def financial_metrics_analysis(self):
        """Analyze which financial metrics matter most."""
        
        # Select key metrics
        metrics = ['debt_to_equity', 'current_ratio', 'profit_margin', 
                   'roa', 'free_cashflow', 'volatility']
        
        # Create resilience score (high return + low drawdown)
        self.df['resilience_score'] = (
            (self.df['return'] - self.df['return'].mean()) / self.df['return'].std() -
            (self.df['max_drawdown'] - self.df['max_drawdown'].mean()) / self.df['max_drawdown'].std()
        )
        
        # Calculate correlations
        correlations = []
        for metric in metrics:
            if metric in self.df.columns:
                corr = self.df[metric].corr(self.df['resilience_score'])
                correlations.append({'metric': metric, 'correlation': corr})
        
        corr_df = pd.DataFrame(correlations).sort_values('correlation', key=abs, ascending=False)
        
        print("\n" + "="*70)
        print("KEY FINANCIAL METRICS CORRELATION WITH RESILIENCE")
        print("="*70)
        print(corr_df.to_string(index=False))
        
        # Visualization
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for idx, metric in enumerate(metrics):
            if metric in self.df.columns and idx < 6:
                ax = axes[idx]
                
                # Remove outliers for better visualization
                data = self.df[[metric, 'resilience_score']].dropna()
                q1, q3 = data[metric].quantile([0.05, 0.95])
                mask = (data[metric] >= q1) & (data[metric] <= q3)
                data = data[mask]
                
                ax.scatter(data[metric], data['resilience_score'], alpha=0.5, s=50)
                
                # Add trend line
                z = np.polyfit(data[metric], data['resilience_score'], 1)
                p = np.poly1d(z)
                ax.plot(data[metric], p(data[metric]), "r--", linewidth=2)
                
                corr = data[metric].corr(data['resilience_score'])
                ax.set_title(f'{metric}\nCorrelation: {corr:.3f}', fontsize=11, fontweight='bold')
                ax.set_xlabel(metric.replace('_', ' ').title(), fontsize=10)
                ax.set_ylabel('Resilience Score', fontsize=10)
                ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('docs/images/financial_metrics_impact.png', dpi=300, bbox_inches='tight')
        print("\n✓ Saved: docs/images/financial_metrics_impact.png")
        plt.close()
        
    def sector_patterns(self):
        """Identify resilience patterns (create pseudo-sectors from tickers)."""
        
        # Create simple sector classification based on common patterns
        def classify_sector(ticker):
            tech = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'AMD', 'INTC', 'CSCO', 'ORCL', 'ADBE']
            finance = ['JPM', 'BAC', 'WFC', 'GS', 'MS', 'C', 'BK', 'USB', 'SCHW', 'AXP', 'COF']
            healthcare = ['JNJ', 'UNH', 'PFE', 'ABBV', 'TMO', 'ABT', 'MRK', 'BMY', 'AMGN', 'GILD', 'LLY', 'MDT']
            consumer = ['WMT', 'HD', 'COST', 'MCD', 'NKE', 'SBUX', 'PG', 'KO', 'PEP', 'TGT', 'LOW']
            energy = ['XOM', 'CVX', 'COP']
            
            if ticker in tech:
                return 'Technology'
            elif ticker in finance:
                return 'Finance'
            elif ticker in healthcare:
                return 'Healthcare'
            elif ticker in consumer:
                return 'Consumer'
            elif ticker in energy:
                return 'Energy'
            else:
                return 'Other'
        
        self.df['sector'] = self.df['ticker'].apply(classify_sector)
        
        # Sector performance
        sector_perf = self.df.groupby(['sector', 'crisis']).agg({
            'return': 'mean',
            'max_drawdown': 'mean',
            'ticker': 'count'
        }).reset_index()
        sector_perf.columns = ['sector', 'crisis', 'avg_return', 'avg_drawdown', 'count']
        
        print("\n" + "="*70)
        print("SECTOR PERFORMANCE BY CRISIS")
        print("="*70)
        print(sector_perf.to_string(index=False))
        
        # Visualization
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Average return by sector
        sector_return = self.df.groupby('sector')['return'].mean().sort_values()
        sector_return.plot(kind='barh', ax=axes[0], color='steelblue')
        axes[0].set_title('Average Return by Sector', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Average Return (%)', fontsize=12)
        axes[0].axvline(x=0, color='red', linestyle='--', linewidth=2)
        axes[0].grid(axis='x', alpha=0.3)
        
        # Average drawdown by sector
        sector_dd = self.df.groupby('sector')['max_drawdown'].mean().sort_values()
        sector_dd.plot(kind='barh', ax=axes[1], color='coral')
        axes[1].set_title('Average Max Drawdown by Sector', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Average Max Drawdown (%)', fontsize=12)
        axes[1].grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('docs/images/sector_analysis.png', dpi=300, bbox_inches='tight')
        print("\n✓ Saved: docs/images/sector_analysis.png")
        plt.close()
        
    def key_insights(self):
        """Generate key insights summary."""
        
        insights = []
        
        # 1. Most resilient companies
        top_resilient = self.df.groupby('ticker')['resilience_score'].mean().nlargest(5)
        insights.append(f"Most Resilient Companies: {', '.join(top_resilient.index.tolist())}")
        
        # 2. Worst crisis
        worst_crisis = self.df.groupby('crisis')['return'].mean().idxmin()
        worst_return = self.df.groupby('crisis')['return'].mean().min()
        insights.append(f"Worst Crisis: {worst_crisis} (avg return: {worst_return:.2f}%)")
        
        # 3. Key metric
        correlations = []
        for col in ['debt_to_equity', 'current_ratio', 'profit_margin', 'volatility']:
            if col in self.df.columns:
                corr = abs(self.df[col].corr(self.df['resilience_score']))
                correlations.append((col, corr))
        
        if correlations:
            best_metric = max(correlations, key=lambda x: x[1])
            insights.append(f"Most Predictive Metric: {best_metric[0]} (correlation: {best_metric[1]:.3f})")
        
        # 4. Sector winner
        if 'sector' in self.df.columns:
            best_sector = self.df.groupby('sector')['return'].mean().idxmax()
            best_return = self.df.groupby('sector')['return'].mean().max()
            insights.append(f"Most Resilient Sector: {best_sector} (avg return: {best_return:.2f}%)")
        
        print("\n" + "="*70)
        print("KEY INSIGHTS")
        print("="*70)
        for i, insight in enumerate(insights, 1):
            print(f"{i}. {insight}")
        
        # Save insights
        with open('docs/key_insights.txt', 'w') as f:
            f.write("CRISIS RESILIENCE ANALYSIS - KEY INSIGHTS\n")
            f.write("="*70 + "\n\n")
            for i, insight in enumerate(insights, 1):
                f.write(f"{i}. {insight}\n")
        
        print("\n✓ Saved: docs/key_insights.txt")
        
    def run_full_analysis(self):
        """Run complete analysis pipeline."""
        print("\n" + "="*70)
        print("STARTING COMPREHENSIVE CRISIS RESILIENCE ANALYSIS")
        print("="*70)
        
        import os
        os.makedirs('docs/images', exist_ok=True)
        
        print("\n1. Generating basic statistics...")
        self.basic_statistics()
        
        print("\n2. Comparing crisis periods...")
        self.crisis_comparison()
        
        print("\n3. Analyzing financial metrics...")
        self.financial_metrics_analysis()
        
        print("\n4. Examining sector patterns...")
        self.sector_patterns()
        
        print("\n5. Extracting key insights...")
        self.key_insights()
        
        print("\n" + "="*70)
        print("✓ ANALYSIS COMPLETE!")
        print("="*70)
        print("\nGenerated files:")
        print("  - docs/images/crisis_comparison.png")
        print("  - docs/images/financial_metrics_impact.png")
        print("  - docs/images/sector_analysis.png")
        print("  - docs/key_insights.txt")


if __name__ == "__main__":
    analyzer = CrisisAnalysis()
    analyzer.run_full_analysis()