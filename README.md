# Customer Segmentation and Lifetime Value Prediction

A comprehensive data science project that analyzes customer behavior through RFM (Recency, Frequency, Monetary) analysis, applies K-Means clustering for customer segmentation, and trains regression models to predict Customer Lifetime Value (CLV).

## Business Problem

Modern businesses need to move beyond generic marketing strategies. This project analyzes customer transaction data to:
- Identify distinct customer behavioral segments
- Predict customer lifetime value
- Provide data-driven marketing recommendations

## Project Structure

```
project-root/
├── data/
│   ├── raw/                  # Generated raw datasets
│   └── processed/            # Cleaned and merged analytical base table
├── notebooks/
│   └── customer_analysis.ipynb # Primary exploratory and modeling notebook
├── src/
│   ├── generate_data.py      # Script to synthesize the initial dataset
│   └── __init__.py
├── app.py                    # Streamlit dashboard entry point
├── requirements.txt          # Pinned Python dependencies
├── report.md                 # Executive summary of business findings
└── README.md                 # Project documentation and setup guide
```

## Setup Instructions

### 1. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate Synthetic Data

```bash
python src/generate_data.py
```

This creates `data/raw/demographics.csv` and `data/raw/transactions.csv` with intentional data quality issues (missing values, outliers).

### 4. Run the Analysis Notebook

```bash
jupyter notebook notebooks/customer_analysis.ipynb
```

Execute all cells to perform:
- Data cleaning and preprocessing
- RFM feature engineering
- K-Means clustering with elbow method
- Linear Regression for LTV prediction
- ANOVA statistical validation

### 5. Launch the Streamlit Dashboard

```bash
streamlit run app.py
```

The dashboard provides interactive visualizations of customer segments, feature distributions, and LTV predictions.

## Key Features

- **RFM Analysis**: Transforms raw transaction logs into actionable behavioral metrics
- **K-Means Clustering**: Identifies natural customer groupings without pre-existing labels
- **LTV Prediction**: Linear Regression model forecasts customer lifetime value
- **Statistical Validation**: ANOVA testing confirms segment differences are significant
- **Interactive Dashboard**: Streamlit app enables non-technical stakeholders to explore insights

## Dependencies

- Python 3.11+
- pandas 2.2.2
- numpy 1.26.4
- scikit-learn 1.5.1
- scipy 1.13.1
- matplotlib 3.9.2
- seaborn 0.13.2
- streamlit 1.38.0
- plotly 5.24.1

## Results

The analysis identifies 4 distinct customer segments:
1. **Champions** - High-value, frequent buyers
2. **Loyal Customers** - Consistent revenue stream
3. **At-Risk High-Spenders** - Previously valuable, now disengaging
4. **New/Low-Engagement** - Growth potential

Business recommendations include targeted win-back campaigns, loyalty programs, and personalized product recommendations based on segment profiles.
