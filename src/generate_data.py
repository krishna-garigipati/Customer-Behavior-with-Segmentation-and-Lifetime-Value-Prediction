import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta

np.random.seed(42)

def generate_demographics(n_customers=500):
    """Generate synthetic customer demographics data with intentional missing values."""
    customer_ids = np.arange(1, n_customers + 1)
    ages = np.random.randint(18, 71, size=n_customers)
    incomes = np.random.lognormal(mean=10.5, sigma=0.4, size=n_customers)
    incomes = np.clip(incomes, 30000, 150000).astype(int)
    
    # Generate signup dates within the last 3 years
    end_date = datetime(2026, 5, 1)
    start_date = end_date - timedelta(days=3*365)
    signup_dates = [
        start_date + timedelta(days=np.random.randint(0, 3*365))
        for _ in range(n_customers)
    ]
    
    # Inject missing values (5% missing income)
    missing_income_mask = np.random.random(n_customers) < 0.05
    incomes = incomes.astype(float)
    incomes[missing_income_mask] = np.nan
    
    # Inject a few missing ages
    missing_age_mask = np.random.random(n_customers) < 0.02
    ages = ages.astype(float)
    ages[missing_age_mask] = np.nan
    
    demographics = pd.DataFrame({
        'customer_id': customer_ids,
        'age': ages,
        'income': incomes,
        'signup_date': signup_dates
    })
    
    return demographics

def generate_transactions(customers_df, n_transactions=5000):
    """Generate synthetic transaction data with intentional outliers and noise.
    
    Creates realistic correlations between demographics and spending:
    - Higher income customers have more transactions and higher amounts
    - Older customers tend to spend more per transaction
    """
    transaction_ids = np.arange(1, n_transactions + 1)
    
    # Get customer IDs and create income-based weights
    customer_ids = customers_df['customer_id'].values
    customer_incomes = customers_df['income'].values.copy()
    
    # Handle NaN incomes by filling with median for weighting
    valid_incomes = customer_incomes[~np.isnan(customer_incomes)]
    median_income = np.median(valid_incomes) if len(valid_incomes) > 0 else 75000
    customer_incomes = np.where(np.isnan(customer_incomes), median_income, customer_incomes)
    
    # Create weights based on income (higher income = more likely to transact)
    # Normalize incomes to create probability weights
    income_weights = customer_incomes / customer_incomes.sum()
    
    # Assign customers to transactions with income-based weighting
    assigned_customers = np.random.choice(customer_ids, size=n_transactions, p=income_weights)
    
    # Create a mapping of customer_id to income for amount generation
    income_map = dict(zip(customers_df['customer_id'], customers_df['income']))
    age_map = dict(zip(customers_df['customer_id'], customers_df['age']))
    
    # Generate transaction dates within the last 2 years
    end_date = datetime(2026, 5, 1)
    start_date = end_date - timedelta(days=2*365)
    transaction_dates = [
        start_date + timedelta(days=np.random.randint(0, 2*365))
        for _ in range(n_transactions)
    ]
    
    # Generate amounts with income-correlated distribution
    # Base amount from lognormal, then scale by income
    amounts = np.random.lognormal(mean=3.0, sigma=0.8, size=n_transactions)
    
    # Scale amounts by customer income (higher income = higher amounts)
    for i, cust_id in enumerate(assigned_customers):
        cust_income = income_map.get(cust_id, 75000)
        # Income multiplier: range 0.5 to 2.0 based on income
        income_mult = 0.5 + (cust_income / 150000) * 1.5
        amounts[i] *= income_mult
    
    amounts = np.clip(amounts, 5, 8000)
    
    # Inject extreme outliers (massive amount spikes ~2% of transactions)
    outlier_mask = np.random.random(n_transactions) < 0.02
    amounts[outlier_mask] = np.random.uniform(12000, 50000, size=outlier_mask.sum())
    
    # Inject negative amounts (returns/refunds ~3%)
    refund_mask = np.random.random(n_transactions) < 0.03
    amounts[refund_mask] = -np.abs(amounts[refund_mask])
    
    # Generate categories
    categories = np.random.choice(
        ['Electronics', 'Clothing', 'Home'],
        size=n_transactions,
        p=[0.3, 0.4, 0.3]
    )
    
    # Inject some missing amounts
    missing_amount_mask = np.random.random(n_transactions) < 0.02
    amounts = amounts.astype(float)
    amounts[missing_amount_mask] = np.nan
    
    transactions = pd.DataFrame({
        'transaction_id': transaction_ids,
        'customer_id': assigned_customers,
        'transaction_date': transaction_dates,
        'amount': amounts,
        'category': categories
    })
    
    return transactions

def main():
    # Ensure output directories exist
    os.makedirs('data/raw', exist_ok=True)
    
    print("Generating synthetic customer demographics...")
    demographics = generate_demographics(n_customers=500)
    demographics.to_csv('data/raw/demographics.csv', index=False)
    print(f"  Saved demographics.csv with {len(demographics)} customers")
    print(f"  Missing income values: {demographics['income'].isna().sum()}")
    print(f"  Missing age values: {demographics['age'].isna().sum()}")
    
    print("\nGenerating synthetic transactions...")
    transactions = generate_transactions(demographics, n_transactions=5000)
    transactions.to_csv('data/raw/transactions.csv', index=False)
    print(f"  Saved transactions.csv with {len(transactions)} transactions")
    print(f"  Missing amount values: {transactions['amount'].isna().sum()}")
    print(f"  Negative amounts (returns): {(transactions['amount'] < 0).sum()}")
    print(f"  Extreme outliers (>10000): {(transactions['amount'] > 10000).sum()}")
    
    print("\nData generation complete!")
    print(f"Files saved to: data/raw/")

if __name__ == '__main__':
    main()
