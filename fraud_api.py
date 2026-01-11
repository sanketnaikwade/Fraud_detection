from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import joblib
import os
import traceback

app = Flask(__name__)
CORS(app)

# Paths
MODEL_PATH = "models/saved_models"
PREPROCESSING_PATH = "preprocessing/processed_data"

# Global variables for loaded models
xgb_model = None
nn_model = None
scaler = None
label_encoders = None

def load_models():
    """Load pre-trained models and preprocessing objects"""
    global xgb_model, nn_model, scaler, label_encoders
    
    try:
        print("Loading models...")
        
        # Load XGBoost model
        xgb_model = joblib.load(f"{MODEL_PATH}/xgboost_model.pkl")
        print("✓ XGBoost model loaded")
        
        # Load Neural Network model (PyTorch)
        import torch
        import torch.nn as nn
        
        # Load scaler first to get input size
        scaler = joblib.load(f"{PREPROCESSING_PATH}/scaler.pkl")
        input_size = scaler.n_features_in_
        
        # Define the same architecture as in train_nn.py (flat Sequential, not nested)
        nn_model = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
        # Load the model weights
        nn_model.load_state_dict(torch.load(f"{MODEL_PATH}/neural_network.pth", 
                                            map_location=torch.device('cpu'),
                                            weights_only=True))
        nn_model.eval()
        print("✓ Neural Network model loaded")
        print("✓ Scaler loaded")
        

        
        # Load label encoders
        label_encoders = joblib.load(f"{PREPROCESSING_PATH}/label_encoders.pkl")
        print("✓ Label encoders loaded")
        
        print("All models loaded successfully!")
        return True
        
    except Exception as e:
        print(f"Error loading models: {str(e)}")
        print(traceback.format_exc())
        return False

def validate_input(data):
    """Validate that all required fields are present"""
    required_fields = [
        'transaction_id',
        'user_id',
        'amount',
        'transaction_type',
        'merchant_category',
        'country',
        'hour',
        'device_risk_score',
        'ip_risk_score'
    ]
    
    missing_fields = [field for field in required_fields if field not in data]
    
    if missing_fields:
        return False, f"Missing required fields: {', '.join(missing_fields)}"
    
    # Validate data types
    try:
        float(data['amount'])
        int(data['hour'])
        float(data['device_risk_score'])
        float(data['ip_risk_score'])
    except (ValueError, TypeError):
        return False, "Invalid data types for numeric fields"
    
    # Validate hour range
    if not (0 <= int(data['hour']) <= 23):
        return False, "Hour must be between 0 and 23"
    
    # Validate risk scores
    if not (0 <= float(data['device_risk_score']) <= 1):
        return False, "device_risk_score must be between 0 and 1"
    
    if not (0 <= float(data['ip_risk_score']) <= 1):
        return False, "ip_risk_score must be between 0 and 1"
    
    return True, None

def prepare_features(data):
    """
    Transform input data to match the model's expected feature format.
    
    The model was trained on these 9 features (in order):
    1. TransactionAmount
    2. TransactionType (encoded)
    3. Location (encoded)
    4. Channel (encoded)
    5. CustomerAge
    6. CustomerOccupation (encoded)
    7. TransactionDuration
    8. LoginAttempts
    9. AccountBalance
    
    We'll map the user's input fields to these as best as possible.
    """
    
    # Create feature vector with dummy/default values for missing training features
    features = []
    
    # Amount
    features.append(float(data['amount']))
    
    # TransactionType - map user input to encoded value
    transaction_type_map = {
        'POS': 0,
        'Online': 1,
        'ATM': 2,
        'QR': 3
    }
    trans_type = data['transaction_type']
    if trans_type in transaction_type_map:
        features.append(transaction_type_map[trans_type])
    else:
        # Try to use the label encoder if available
        try:
            features.append(label_encoders['TransactionType'].transform([trans_type])[0])
        except:
            features.append(0)  # Default
    
    # Location (country) - encode
    try:
        features.append(label_encoders['Location'].transform([data['country']])[0])
    except:
        features.append(0)  # Default for unknown country
    
    # Channel - use transaction type as proxy
    features.append(features[1])  # Same as transaction type
    
    # CustomerAge - use default (we don't have this)
    features.append(35)  # Default age
    
    # CustomerOccupation - use merchant category as proxy
    try:
        features.append(label_encoders['CustomerOccupation'].transform([data['merchant_category']])[0])
    except:
        features.append(0)  # Default
    
    # TransactionDuration - use hour as proxy (in seconds)
    features.append(int(data['hour']) * 3600)
    
    # LoginAttempts - default
    features.append(1)
    
    # AccountBalance - use amount * 10 as proxy
    features.append(float(data['amount']) * 10)
    
    return np.array(features).reshape(1, -1)

@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict fraud for a transaction.
    
    Expected input:
    {
        "transaction_id": "TX001",
        "user_id": "U123",
        "amount": 500.0,
        "transaction_type": "Online",
        "merchant_category": "Electronics",
        "country": "USA",
        "hour": 14,
        "device_risk_score": 0.3,
        "ip_risk_score": 0.2
    }
    
    Returns:
    {
        "is_fraud": 0 or 1,
        "risk_score": float (0-1)
    }
    """
    
    if not all([xgb_model, nn_model, scaler, label_encoders]):
        return jsonify({
            'error': 'Models not loaded. Please ensure models are trained and saved.'
        }), 500
    
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        # Validate input
        is_valid, error_msg = validate_input(data)
        if not is_valid:
            return jsonify({'error': error_msg}), 400
        
        # Prepare features
        features = prepare_features(data)
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # STAGE 1: XGBoost Fast Filter
        # Run XGBoost first as it's faster and more reliable
        xgb_prob = xgb_model.predict_proba(features_scaled)[0, 1]
        
        # STAGE 2: Neural Network (only if XGBoost suggests potential fraud)
        # This optimization saves computational resources
        if xgb_prob > 0.5:
            # XGBoost thinks it might be fraud, run NN for confirmation
            import torch
            with torch.no_grad():
                features_tensor = torch.tensor(features_scaled, dtype=torch.float32)
                nn_output = nn_model(features_tensor)
                nn_prob = torch.sigmoid(nn_output).item()
            
            # Both models agree it's fraud (both > 0.5)
            is_fraud = 1 if nn_prob > 0.5 else 0
            risk_score = float((xgb_prob + nn_prob) / 2)
            nn_used = True
        else:
            # XGBoost says low risk (< 0.5), skip NN to save resources
            # Directly predict as NOT fraud
            nn_prob = None  # NN not used
            is_fraud = 0
            risk_score = float(xgb_prob)
            nn_used = False
        
        # Return prediction
        response = {
            'transaction_id': data['transaction_id'],
            'is_fraud': int(is_fraud),
            'risk_score': round(risk_score, 4),
            'model_details': {
                'xgboost_probability': round(float(xgb_prob), 4),
                'neural_network_probability': round(float(nn_prob), 4) if nn_prob is not None else None,
                'neural_network_used': nn_used
            }
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        print(f"Error during prediction: {str(e)}")
        print(traceback.format_exc())
        return jsonify({
            'error': f'Prediction failed: {str(e)}'
        }), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    models_loaded = all([xgb_model, nn_model, scaler, label_encoders])
    return jsonify({
        'status': 'healthy' if models_loaded else 'models not loaded',
        'models_loaded': models_loaded
    }), 200

if __name__ == '__main__':
    print("=" * 60)
    print("Fraud Detection API Server")
    print("=" * 60)
    
    # Load models on startup
    if load_models():
        print("\nStarting Flask server on http://localhost:5000")
        print("Endpoints:")
        print("  POST /predict - Make fraud predictions")
        print("  GET  /health  - Health check")
        print("=" * 60)
        app.run(host='0.0.0.0', port=5000, debug=True)
    else:
        print("\n❌ Failed to load models. Please ensure:")
        print("  1. Models are trained (run main.py)")
        print("  2. Model files exist in models/saved_models/")
        print("  3. Preprocessing files exist in preprocessing/processed_data/")
