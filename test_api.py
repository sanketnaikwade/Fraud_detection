"""
Test script for the Fraud Detection API
This script demonstrates how to test the Python API with sample transactions
"""

import requests
import json

# API endpoint
API_URL = "http://localhost:5000/predict"

# Sample test transactions
test_transactions = [
    {
        "name": "Low Risk Transaction",
        "data": {
            "transaction_id": "TX001",
            "user_id": "U12345",
            "amount": 50.00,
            "transaction_type": "POS",
            "merchant_category": "Grocery",
            "country": "USA",
            "hour": 10,
            "device_risk_score": 0.1,
            "ip_risk_score": 0.1
        }
    },
    {
        "name": "Medium Risk Transaction",
        "data": {
            "transaction_id": "TX002",
            "user_id": "U67890",
            "amount": 500.00,
            "transaction_type": "Online",
            "merchant_category": "Electronics",
            "country": "USA",
            "hour": 14,
            "device_risk_score": 0.3,
            "ip_risk_score": 0.2
        }
    },
    {
        "name": "High Risk Transaction",
        "data": {
            "transaction_id": "TX003",
            "user_id": "U99999",
            "amount": 5000.00,
            "transaction_type": "Online",
            "merchant_category": "Electronics",
            "country": "Nigeria",
            "hour": 3,
            "device_risk_score": 0.9,
            "ip_risk_score": 0.8
        }
    },
    {
        "name": "ATM Withdrawal",
        "data": {
            "transaction_id": "TX004",
            "user_id": "U11111",
            "amount": 200.00,
            "transaction_type": "ATM",
            "merchant_category": "Cash",
            "country": "UK",
            "hour": 18,
            "device_risk_score": 0.2,
            "ip_risk_score": 0.15
        }
    }
]

def test_api():
    """Test the fraud detection API with sample transactions"""
    print("=" * 70)
    print("Fraud Detection API Test")
    print("=" * 70)
    print()
    
    for test in test_transactions:
        print(f"Testing: {test['name']}")
        print("-" * 70)
        print(f"Transaction Data: {json.dumps(test['data'], indent=2)}")
        
        try:
            response = requests.post(API_URL, json=test['data'], timeout=10)
            
            if response.status_code == 200:
                result = response.json()
                print(f"\n✓ SUCCESS")
                print(f"  Transaction ID: {result.get('transaction_id')}")
                print(f"  Fraud Detected: {'YES' if result.get('is_fraud') == 1 else 'NO'}")
                print(f"  Risk Score: {result.get('risk_score')}")
                
                if 'model_details' in result:
                    print(f"  XGBoost Probability: {result['model_details'].get('xgboost_probability')}")
                    print(f"  Neural Network Probability: {result['model_details'].get('neural_network_probability')}")
            else:
                print(f"\n✗ ERROR: {response.status_code}")
                print(f"  {response.text}")
                
        except requests.exceptions.ConnectionError:
            print(f"\n✗ CONNECTION ERROR")
            print(f"  Make sure the Python API is running on {API_URL}")
            break
        except Exception as e:
            print(f"\n✗ ERROR: {str(e)}")
        
        print()
        print()

if __name__ == "__main__":
    print("\nMake sure the Python API is running before executing this test!")
    print("Start it with: python fraud_api.py")
    print()
    input("Press Enter to continue with testing...")
    print()
    
    test_api()
    
    print("=" * 70)
    print("Test completed!")
    print("=" * 70)
