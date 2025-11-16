"""
Crisis Resilience Analysis Dashboard
Interactive Streamlit app for exploring crisis performance patterns
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
import joblib
import json


st.set_page_config(
    page_title="Crisis Resilience Analyzer",
    page_icon="📊",
    layout="wide"
)


@st.cache_data
def load_data():
    df = pd.read_csv('data/processed/ml_dataset.csv')
    
    # Add sector classification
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
    
    df['sector'] = df['ticker'].apply(classify_sector)
    
  
    df['resilience_score'] = (
        (df['return'] - df['return'].mean()) / df['return'].std() -
        (df['max_drawdown'] - df['max_drawdown'].mean()) / df['max_drawdown'].std()
    )
    
    return df


@st.cache_resource
def load_model():
    try:
        model = joblib.load('models/trained/max_drawdown_model.pkl')
        scaler = joblib.load('models/trained/max_drawdown_scaler.pkl')
        return model, scaler
    except:
        return None, None

df = load_data()
model, scaler = load_model()


st.title("📊 Crisis Resilience Analysis Dashboard")
st.markdown("### Analyzing Company Performance During Economic Crises (2008, 2020, 2022)")


st.sidebar.header("Filters")
selected_crisis = st.sidebar.multiselect(
    "Select Crisis Period",
    options=df['crisis'].unique(),
    default=df['crisis'].unique()
)

selected_sector = st.sidebar.multiselect(
    "Select Sector",
    options=sorted(df['sector'].unique()),
    default=sorted(df['sector'].unique())
)


filtered_df = df[
    (df['crisis'].isin(selected_crisis)) &
    (df['sector'].isin(selected_sector))
]


tab1, tab2, tab3, tab4 = st.tabs(["📈 Overview", "🏆 Top Performers", "🔍 Company Lookup", "🤖 Predict Risk"])

with tab1:
    st.header("Crisis Performance Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Avg Return",
            f"{filtered_df['return'].mean():.2f}%",
            delta=f"{filtered_df['return'].std():.2f}% std"
        )
    
    with col2:
        st.metric(
            "Avg Max Drawdown",
            f"{filtered_df['max_drawdown'].mean():.2f}%",
            delta=f"{filtered_df['max_drawdown'].std():.2f}% std"
        )
    
    with col3:
        st.metric(
            "Companies Analyzed",
            filtered_df['ticker'].nunique()
        )
    
    with col4:
        positive_returns = (filtered_df['return'] > 0).sum()
        st.metric(
            "Positive Returns",
            f"{positive_returns} ({positive_returns/len(filtered_df)*100:.1f}%)"
        )
    
   
    st.subheader("Performance by Crisis Period")
    
    col1, col2 = st.columns(2)
    
    with col1:
        crisis_returns = filtered_df.groupby('crisis')['return'].mean().reset_index()
        fig = px.bar(
            crisis_returns,
            x='crisis',
            y='return',
            title='Average Return by Crisis',
            color='return',
            color_continuous_scale='RdYlGn'
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        crisis_dd = filtered_df.groupby('crisis')['max_drawdown'].mean().reset_index()
        fig = px.bar(
            crisis_dd,
            x='crisis',
            y='max_drawdown',
            title='Average Max Drawdown by Crisis',
            color='max_drawdown',
            color_continuous_scale='Reds_r'
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # Sector analysis
    st.subheader("Performance by Sector")
    
    sector_perf = filtered_df.groupby('sector').agg({
        'return': 'mean',
        'max_drawdown': 'mean',
        'ticker': 'count'
    }).reset_index()
    sector_perf.columns = ['Sector', 'Avg Return (%)', 'Avg Drawdown (%)', 'Count']
    sector_perf = sector_perf.sort_values('Avg Return (%)', ascending=False)
    
    fig = px.bar(
        sector_perf,
        x='Sector',
        y='Avg Return (%)',
        title='Average Return by Sector',
        color='Avg Return (%)',
        color_continuous_scale='RdYlGn',
        text='Count'
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.header("Top Performing Companies")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏆 Best Returns")
        top_returns = filtered_df.nlargest(10, 'return')[['ticker', 'sector', 'crisis', 'return', 'max_drawdown']]
        st.dataframe(
            top_returns.style.format({'return': '{:.2f}%', 'max_drawdown': '{:.2f}%'}),
            hide_index=True,
            use_container_width=True
        )
    
    with col2:
        st.subheader("📉 Worst Returns")
        worst_returns = filtered_df.nsmallest(10, 'return')[['ticker', 'sector', 'crisis', 'return', 'max_drawdown']]
        st.dataframe(
            worst_returns.style.format({'return': '{:.2f}%', 'max_drawdown': '{:.2f}%'}),
            hide_index=True,
            use_container_width=True
        )
    
    
    st.subheader("Overall Resilience Ranking")
    resilience_rank = df.groupby('ticker').agg({
        'resilience_score': 'mean',
        'return': 'mean',
        'max_drawdown': 'mean',
        'sector': 'first'
    }).reset_index()
    resilience_rank = resilience_rank.sort_values('resilience_score', ascending=False).head(20)
    resilience_rank.columns = ['Ticker', 'Resilience Score', 'Avg Return (%)', 'Avg Drawdown (%)', 'Sector']
    
    st.dataframe(
        resilience_rank.style.format({
            'Resilience Score': '{:.3f}',
            'Avg Return (%)': '{:.2f}%',
            'Avg Drawdown (%)': '{:.2f}%'
        }),
        hide_index=True,
        use_container_width=True
    )

with tab3:
    st.header("Company Performance Lookup")
    
    selected_company = st.selectbox(
        "Select Company",
        options=sorted(df['ticker'].unique())
    )
    
    company_data = df[df['ticker'] == selected_company]
    
    if not company_data.empty:
        # Company overview
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Sector", company_data['sector'].iloc[0])
        
        with col2:
            avg_return = company_data['return'].mean()
            st.metric("Avg Return", f"{avg_return:.2f}%")
        
        with col3:
            avg_dd = company_data['max_drawdown'].mean()
            st.metric("Avg Max Drawdown", f"{avg_dd:.2f}%")
        
        # Performance by crisis
        st.subheader("Performance Across Crises")
        
        fig = go.Figure()
        
        fig.add_trace(go.Bar(
            x=company_data['crisis'],
            y=company_data['return'],
            name='Return',
            marker_color='lightblue'
        ))
        
        fig.add_trace(go.Bar(
            x=company_data['crisis'],
            y=company_data['max_drawdown'],
            name='Max Drawdown',
            marker_color='lightcoral'
        ))
        
        fig.update_layout(
            title=f"{selected_company} Performance by Crisis",
            xaxis_title="Crisis",
            yaxis_title="Percentage (%)",
            barmode='group'
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Financial Metrics (Latest)")
        
        metrics_cols = ['debt_to_equity', 'current_ratio', 'profit_margin', 'roa', 'roe', 'volatility']
        latest_metrics = company_data.iloc[-1]
        
        metrics_data = []
        for col in metrics_cols:
            if col in company_data.columns:
                value = latest_metrics[col]
                if pd.notna(value):
                    metrics_data.append({'Metric': col.replace('_', ' ').title(), 'Value': f"{value:.4f}"})
        
        if metrics_data:
            st.dataframe(pd.DataFrame(metrics_data), hide_index=True, use_container_width=True)

with tab4:
    st.header("🤖 Predict Drawdown Risk")
    
    if model is not None:
        st.markdown("### Enter Company Financial Metrics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            current_ratio = st.number_input("Current Ratio", value=1.5, step=0.1)
            debt_to_equity = st.number_input("Debt to Equity", value=1.0, step=0.1)
            profit_margin = st.number_input("Profit Margin", value=0.15, step=0.01)
            roa = st.number_input("Return on Assets (ROA)", value=0.10, step=0.01)
            roe = st.number_input("Return on Equity (ROE)", value=0.15, step=0.01)
        
        with col2:
            quick_ratio = st.number_input("Quick Ratio", value=1.2, step=0.1)
            debt_to_assets = st.number_input("Debt to Assets", value=0.5, step=0.1)
            equity_ratio = st.number_input("Equity Ratio", value=0.5, step=0.1)
            operating_cf = st.number_input("Operating Cash Flow (M)", value=1000, step=100)
            free_cf = st.number_input("Free Cash Flow (M)", value=800, step=100)
        
        volatility = st.slider("Pre-Crisis Volatility (%)", 10.0, 70.0, 25.0, 1.0)
        avg_volume = st.number_input("Average Volume", value=5000000, step=100000)
        
        if st.button("Predict Drawdown Risk"):
            features = pd.DataFrame({
                'current_ratio': [current_ratio],
                'quick_ratio': [quick_ratio],
                'cash_ratio': [current_ratio * 0.8],  # Approximate
                'debt_to_equity': [debt_to_equity],
                'debt_to_assets': [debt_to_assets],
                'equity_ratio': [equity_ratio],
                'profit_margin': [profit_margin],
                'roa': [roa],
                'roe': [roe],
                'operating_cashflow': [operating_cf],
                'free_cashflow': [free_cf],
                'volatility': [volatility],
                'avg_volume': [avg_volume]
            })
            
            try:
                features_scaled = scaler.transform(features)
                prediction = model.predict(features_scaled)[0]
                
                st.success("Prediction Complete!")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Predicted Max Drawdown", f"{prediction:.2f}%")
                
                with col2:
                    if prediction > -20:
                        risk = "🟢 Low Risk"
                    elif prediction > -40:
                        risk = "🟡 Medium Risk"
                    else:
                        risk = "🔴 High Risk"
                    st.metric("Risk Level", risk)
                
                with col3:
                    percentile = (df['max_drawdown'] < prediction).mean() * 100
                    st.metric("Better Than", f"{percentile:.0f}% of companies")
                
                st.info(f"💡 Interpretation: Based on these financial metrics, the company is predicted to experience a maximum drawdown of **{prediction:.2f}%** during a crisis. This places it in the **{risk.split()[1]}** category.")
                
            except Exception as e:
                st.error(f"Prediction error: {e}")
    else:
        st.warning("Model not found. Please ensure models are trained first.")

st.markdown("---")
st.markdown("**Data Source:** Historical stock data from 2007-2024 | **Crises Analyzed:** 2008 Financial Crisis, 2020 COVID-19, 2022 Inflation Crisis")