"""
Generate 100,000 realistic transaction records with intelligent fraud detection
7% fraud rate based on risk factors: late night hours, high amounts, risky countries
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

# Configuration
NUM_RECORDS = 100000
FRAUD_RATE = 0.07

# Data pools
TRANSACTION_TYPES = ['Debit', 'Credit']
LOCATIONS = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix', 'Philadelphia', 
             'San Antonio', 'San Diego', 'Dallas', 'San Jose', 'Austin', 'Jacksonville',
             'Fort Worth', 'Columbus', 'Charlotte', 'Seattle', 'Denver', 'Boston', 'Miami']

# High-risk countries for fraud
HIGH_RISK_COUNTRIES = ['Nigeria', 'Russia', 'China', 'Romania', 'Ukraine', 'Brazil']
NORMAL_COUNTRIES = ['USA', 'UK', 'Canada', 'Germany', 'France', 'Australia', 'Japan']

CHANNELS = ['Online', 'ATM', 'Branch']
OCCUPATIONS = ['Engineer', 'Doctor', 'Teacher', 'Student', 'Retired', 'Business Owner', 
               'Lawyer', 'Nurse', 'Accountant', 'Manager']

def generate_transaction_id(idx):
    return f"TX{str(idx+1).zfill(6)}"

def generate_account_id(idx):
    # Create ~10,000 unique accounts (multiple transactions per account)
    account_num = idx % 10000
    return f"AC{str(account_num).zfill(5)}"

def generate_device_id(idx):
    # Create ~20,000 unique devices
    device_num = idx % 20000
    return f"D{str(device_num).zfill(6)}"

def generate_merchant_id(idx):
    # Create ~500 unique merchants
    merchant_num = idx % 500
    return f"M{str(merchant_num).zfill(3)}"

def generate_ip_address():
    return f"{random.randint(1, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}.{random.randint(1, 255)}"

def calculate_fraud_score(amount, hour, country, channel, login_attempts):
    """
    Calculate fraud probability based on risk factors
    Returns a score between 0 and 1
    """
    score = 0.0
    
    # High amount risk (amounts > 1000)
    if amount > 1000:
        score += 0.3
    elif amount > 500:
        score += 0.15
    
    # Late night/early morning risk (11pm - 5am)
    if hour >= 23 or hour <= 5:
        score += 0.25
    elif hour >= 21 or hour <= 7:
        score += 0.1
    
    # High-risk country
    if country in HIGH_RISK_COUNTRIES:
        score += 0.3
    
    # Online transactions are riskier
    if channel == 'Online':
        score += 0.1
    
    # Multiple login attempts
    if login_attempts > 1:
        score += 0.15 * (login_attempts - 1)
    
    return min(score, 1.0)  # Cap at 1.0

def generate_transactions(num_records):
    """Generate realistic transaction data"""
    
    print(f"Generating {num_records:,} transaction records...")
    
    transactions = []
    fraud_count = 0
    target_fraud = int(num_records * FRAUD_RATE)
    
    # Start date for transactions
    start_date = datetime(2023, 1, 1)
    
    for i in range(num_records):
        if i % 10000 == 0:
            print(f"Progress: {i:,}/{num_records:,} ({i/num_records*100:.1f}%)")
        
        # Generate base transaction data
        transaction_date = start_date + timedelta(
            days=random.randint(0, 365),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59),
            seconds=random.randint(0, 59)
        )
        
        hour = transaction_date.hour
        
        # Determine if this should be a fraud transaction
        # Bias towards making high-risk transactions fraudulent
        is_high_risk = random.random() < 0.3  # 30% of transactions are "high risk scenarios"
        
        if is_high_risk and fraud_count < target_fraud:
            # Generate a high-risk fraudulent transaction
            amount = random.uniform(800, 5000)  # High amounts
            hour_override = random.choice([0, 1, 2, 3, 4, 23])  # Late night
            country = random.choice(HIGH_RISK_COUNTRIES)
            channel = random.choice(['Online', 'Online', 'ATM'])  # Bias towards online
            login_attempts = random.randint(2, 5)
            
            # Override hour in transaction_date
            transaction_date = transaction_date.replace(hour=hour_override)
            hour = hour_override
        else:
            # Generate normal transaction
            amount = random.uniform(10, 800)
            country = random.choice(NORMAL_COUNTRIES + NORMAL_COUNTRIES + [random.choice(HIGH_RISK_COUNTRIES)])
            channel = random.choice(CHANNELS)
            login_attempts = 1
        
        # Calculate fraud score
        fraud_score = calculate_fraud_score(amount, hour, country, channel, login_attempts)
        
        # Determine if fraud based on score and remaining fraud quota
        if fraud_count < target_fraud:
            # Higher fraud score = higher chance of being fraud
            is_fraud = random.random() < fraud_score
        else:
            # Already hit fraud quota, force to non-fraud
            is_fraud = False
        
        if is_fraud:
            fraud_count += 1
        
        # Generate previous transaction date (1-30 days before)
        prev_transaction_date = transaction_date - timedelta(days=random.randint(1, 30))
        
        # Create transaction record
        transaction = {
            'TransactionID': generate_transaction_id(i),
            'AccountID': generate_account_id(i),
            'TransactionAmount': round(amount, 2),
            'TransactionDate': transaction_date.strftime('%Y-%m-%d %H:%M:%S'),
            'TransactionType': random.choice(TRANSACTION_TYPES),
            'Location': random.choice(LOCATIONS),
            'DeviceID': generate_device_id(i),
            'IP Address': generate_ip_address(),
            'MerchantID': generate_merchant_id(i),
            'Channel': channel,
            'CustomerAge': random.randint(18, 80),
            'CustomerOccupation': random.choice(OCCUPATIONS),
            'TransactionDuration': random.randint(10, 300),  # seconds
            'LoginAttempts': login_attempts,
            'AccountBalance': round(random.uniform(100, 10000), 2),
            'PreviousTransactionDate': prev_transaction_date.strftime('%Y-%m-%d %H:%M:%S'),
            'is_fraud': 1 if is_fraud else 0
        }
        
        transactions.append(transaction)
    
    print(f"\nGeneration complete!")
    print(f"Total transactions: {num_records:,}")
    print(f"Fraud transactions: {fraud_count:,} ({fraud_count/num_records*100:.2f}%)")
    print(f"Normal transactions: {num_records - fraud_count:,} ({(num_records - fraud_count)/num_records*100:.2f}%)")
    
    return pd.DataFrame(transactions)

if __name__ == "__main__":
    print("=" * 70)
    print("Fraud Detection Dataset Generator")
    print("=" * 70)
    print()
    
    # Generate data
    df = generate_transactions(NUM_RECORDS)
    
    # Save to CSV
    output_file = "data/bank_transactions_data_2.csv"
    df.to_csv(output_file, index=False)
    
    print(f"\n✓ Dataset saved to: {output_file}")
    print(f"✓ File size: {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")
    
    # Show statistics
    print("\n" + "=" * 70)
    print("Dataset Statistics")
    print("=" * 70)
    print(f"\nTotal Records: {len(df):,}")
    print(f"\nFraud Distribution:")
    print(df['is_fraud'].value_counts())
    print(f"\nFraud Rate: {df['is_fraud'].mean()*100:.2f}%")
    
    print(f"\nTransaction Amount Statistics:")
    print(f"  Mean: ${df['TransactionAmount'].mean():.2f}")
    print(f"  Median: ${df['TransactionAmount'].median():.2f}")
    print(f"  Min: ${df['TransactionAmount'].min():.2f}")
    print(f"  Max: ${df['TransactionAmount'].max():.2f}")
    
    print(f"\nFraud vs Normal Amount Comparison:")
    fraud_df = df[df['is_fraud'] == 1]
    normal_df = df[df['is_fraud'] == 0]
    print(f"  Fraud Mean Amount: ${fraud_df['TransactionAmount'].mean():.2f}")
    print(f"  Normal Mean Amount: ${normal_df['TransactionAmount'].mean():.2f}")
    
    print(f"\nChannel Distribution:")
    print(df['Channel'].value_counts())
    
    print(f"\nSample Records:")
    print(df.head(3).to_string())
    
    print("\n" + "=" * 70)
    print("✓ Dataset generation complete!")
    print("=" * 70)
