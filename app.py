import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from datetime import timedelta

st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv('data/processed/abt.csv')
    return df

@st.cache_resource
def train_model(df):
    """Train the LTV prediction model and return coefficients."""
    feature_cols = ['Recency', 'Frequency', 'Monetary', 'age', 'income']
    X = df[feature_cols].copy()
    y = df['LTV_proxy'].copy()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = LinearRegression()
    model.fit(X_scaled, y)
    
    return model, scaler, feature_cols

df = load_data()

# Compute LTV_proxy if not present in the CSV
if 'LTV_proxy' not in df.columns:
    df['LTV_proxy'] = df['Monetary'] * (1 + df['Frequency'] / 10)
model, scaler, feature_cols = train_model(df)

# Map cluster to persona based on RFM scores
persona_map = {}
for cluster_id in df['Cluster'].unique():
    cluster_data = df[df['Cluster'] == cluster_id]
    mean_r = cluster_data['Recency'].mean()
    mean_f = cluster_data['Frequency'].mean()
    mean_m = cluster_data['Monetary'].mean()
    if mean_r < df['Recency'].median() and mean_m > df['Monetary'].median():
        persona_map[cluster_id] = 'Champions'
    elif mean_m > df['Monetary'].median() and mean_r >= df['Recency'].median():
        persona_map[cluster_id] = 'At-Risk High-Spenders'
    elif mean_f > df['Frequency'].median() and mean_m <= df['Monetary'].median():
        persona_map[cluster_id] = 'Bargain Hunters'
    else:
        persona_map[cluster_id] = 'New/Low-Engagement'

df['Persona'] = df['Cluster'].map(persona_map).fillna('Unknown')

# Sidebar
st.sidebar.title("Customer Segmentation Dashboard")
page = st.sidebar.radio("Navigate to:", ["Overview", "Customer Segments", "Value Prediction"])

# Overview Page
if page == "Overview":
    st.title("Customer Segmentation & Lifetime Value Prediction")
    st.markdown("---")
    
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{len(df):,}")
    col2.metric("Avg Recency", f"{df['Recency'].mean():.0f} days")
    col3.metric("Avg Frequency", f"{df['Frequency'].mean():.1f}")
    col4.metric("Avg Monetary", f"${df['Monetary'].mean():,.0f}")
    
    st.markdown("---")
    
    # Segment distribution pie chart
    st.subheader("Customer Segment Distribution")
    segment_counts = df['Persona'].value_counts()
    fig_pie = px.pie(values=segment_counts.values, names=segment_counts.index,
                     title="Customer Distribution by Segment",
                     color_discrete_sequence=px.colors.qualitative.Set2)
    st.plotly_chart(fig_pie, use_container_width=True)
    
    # Income vs Monetary scatter
    st.subheader("Income vs Total Spend by Segment")
    fig_scatter = px.scatter(df, x='income', y='Monetary', color='Persona',
                            hover_data=['age', 'Frequency', 'Recency'],
                            title="Income vs Monetary Spend",
                            opacity=0.6)
    fig_scatter.update_layout(height=500)
    st.plotly_chart(fig_scatter, use_container_width=True)

# Customer Segments Page
elif page == "Customer Segments":
    st.title("Customer Segments Analysis")
    
    # Filter by cluster
    selected_clusters = st.sidebar.multiselect(
        "Filter by Segment:",
        options=df['Persona'].unique(),
        default=df['Persona'].unique()
    )
    
    filtered_df = df[df['Persona'].isin(selected_clusters)]
    
    # Segment profiles
    st.subheader("Segment Profiles")
    profile = filtered_df.groupby('Persona')[['Recency', 'Frequency', 'Monetary', 'age', 'income']].mean()
    profile['Count'] = filtered_df.groupby('Persona').size()
    st.dataframe(profile.round(2).style.format({
        'Recency': '{:.0f} days',
        'Frequency': '{:.1f}',
        'Monetary': '${:,.0f}',
        'age': '{:.0f}',
        'income': '${:,.0f}',
        'Count': '{:.0f}'
    }))
    
    st.markdown("---")
    
    # Box plots
    st.subheader("Feature Distributions by Segment")
    features_to_plot = ['Recency', 'Frequency', 'Monetary']
    fig_box, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, feat in enumerate(features_to_plot):
        sns.boxplot(data=filtered_df, x='Persona', y=feat, ax=axes[i], palette='Set2')
        axes[i].set_title(f'{feat} by Segment')
        axes[i].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    st.pyplot(fig_box)
    plt.close()
    
    # 3D Scatter Plot
    st.subheader("3D Customer Segmentation (RFM)")
    fig_3d = px.scatter_3d(filtered_df, x='Recency', y='Frequency', z='Monetary',
                           color='Persona', opacity=0.7,
                           title="3D RFM Segmentation",
                           labels={'Recency': 'Recency (days)', 'Frequency': 'Frequency', 'Monetary': 'Monetary ($)'})
    fig_3d.update_layout(height=600)
    st.plotly_chart(fig_3d, use_container_width=True)

# Value Prediction Page
elif page == "Value Prediction":
    st.title("Lifetime Value Prediction Analysis")
    
    # LTV distribution
    st.subheader("LTV Proxy Distribution by Segment")
    fig_ltv, ax = plt.subplots(figsize=(10, 5))
    for persona in df['Persona'].unique():
        subset = df[df['Persona'] == persona]
        ax.hist(subset['LTV_proxy'], bins=30, alpha=0.5, label=persona, edgecolor='black')
    ax.set_xlabel('LTV Proxy ($)')
    ax.set_ylabel('Frequency')
    ax.set_title('LTV Proxy Distribution by Segment')
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig_ltv)
    plt.close()
    
    st.markdown("---")
    
    # Feature importance from trained model
    st.subheader("LTV Prediction - Feature Importance")
    coef_df = pd.DataFrame({
        'Feature': feature_cols,
        'Coefficient': model.coef_
    })
    coef_df = coef_df.sort_values('Coefficient', key=abs, ascending=True)
    
    fig_coef = px.bar(coef_df, x='Coefficient', y='Feature', orientation='h',
                      title="Linear Regression Coefficients (Feature Importance)",
                      color='Coefficient',
                      color_continuous_scale=['red', 'green'])
    fig_coef.update_layout(height=400)
    st.plotly_chart(fig_coef, use_container_width=True)
    
    st.markdown("---")
    
    # Correlation heatmap
    st.subheader("Feature Correlation Matrix")
    numeric_cols = ['Recency', 'Frequency', 'Monetary', 'age', 'income', 'LTV_proxy']
    corr_matrix = df[numeric_cols].corr()
    
    fig_corr, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax, fmt='.2f')
    ax.set_title('Feature Correlation Matrix')
    plt.tight_layout()
    st.pyplot(fig_corr)
    plt.close()
    
    # Average metrics by segment table
    st.subheader("Average Metrics by Segment")
    segment_summary = df.groupby('Persona')[['Recency', 'Frequency', 'Monetary', 'LTV_proxy']].mean()
    segment_summary['Count'] = df.groupby('Persona').size()
    st.dataframe(segment_summary.round(2))
