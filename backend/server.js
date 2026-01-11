const express = require('express');
const axios = require('axios');
const cors = require('cors');
require('dotenv').config();

const app = express();

// Middleware
app.use(cors());
app.use(express.json());

// Configuration
const PYTHON_API_URL = process.env.PYTHON_API_URL || 'http://localhost:5000';
const PORT = process.env.PORT || 3000;

// Validation middleware
const validateTransaction = (req, res, next) => {
    const requiredFields = [
        'transaction_id',
        'user_id',
        'amount',
        'transaction_type',
        'merchant_category',
        'country',
        'hour',
        'device_risk_score',
        'ip_risk_score'
    ];

    const missingFields = requiredFields.filter(field => !(field in req.body));

    if (missingFields.length > 0) {
        return res.status(400).json({
            error: 'Missing required fields',
            missing_fields: missingFields
        });
    }

    // Validate data types
    const { amount, hour, device_risk_score, ip_risk_score } = req.body;

    if (isNaN(amount) || amount < 0) {
        return res.status(400).json({
            error: 'Invalid amount: must be a positive number'
        });
    }

    if (!Number.isInteger(Number(hour)) || hour < 0 || hour > 23) {
        return res.status(400).json({
            error: 'Invalid hour: must be an integer between 0 and 23'
        });
    }

    if (isNaN(device_risk_score) || device_risk_score < 0 || device_risk_score > 1) {
        return res.status(400).json({
            error: 'Invalid device_risk_score: must be between 0 and 1'
        });
    }

    if (isNaN(ip_risk_score) || ip_risk_score < 0 || ip_risk_score > 1) {
        return res.status(400).json({
            error: 'Invalid ip_risk_score: must be between 0 and 1'
        });
    }

    // Validate transaction_type
    const validTypes = ['POS', 'Online', 'ATM', 'QR'];
    if (!validTypes.includes(req.body.transaction_type)) {
        return res.status(400).json({
            error: `Invalid transaction_type: must be one of ${validTypes.join(', ')}`
        });
    }

    next();
};

// Routes
app.get('/health', (req, res) => {
    res.json({
        status: 'healthy',
        service: 'fraud-detection-backend',
        python_api: PYTHON_API_URL
    });
});

app.post('/api/predict', validateTransaction, async (req, res) => {
    try {
        console.log(`[${new Date().toISOString()}] Received prediction request for transaction: ${req.body.transaction_id}`);

        // Forward request to Python API
        const response = await axios.post(`${PYTHON_API_URL}/predict`, req.body, {
            headers: {
                'Content-Type': 'application/json'
            },
            timeout: 10000 // 10 second timeout
        });

        console.log(`[${new Date().toISOString()}] Prediction result: is_fraud=${response.data.is_fraud}, risk_score=${response.data.risk_score}`);

        // Return the response from Python API
        res.json(response.data);

    } catch (error) {
        console.error(`[${new Date().toISOString()}] Error:`, error.message);

        if (error.code === 'ECONNREFUSED') {
            return res.status(503).json({
                error: 'Python fraud detection service is unavailable',
                details: 'Please ensure the Python API is running on port 5000'
            });
        }

        if (error.response) {
            // Python API returned an error
            return res.status(error.response.status).json({
                error: 'Prediction failed',
                details: error.response.data
            });
        }

        // Generic error
        res.status(500).json({
            error: 'Internal server error',
            details: error.message
        });
    }
});


// Error handling middleware
app.use((err, req, res, next) => {
    console.error('Unhandled error:', err);
    res.status(500).json({
        error: 'Internal server error',
        details: err.message
    });
});

// Start server
app.listen(PORT, () => {
    console.log('='.repeat(60));
    console.log('Fraud Detection Express Backend');
    console.log('='.repeat(60));
    console.log(`Server running on: http://localhost:${PORT}`);
    console.log(`Python API URL: ${PYTHON_API_URL}`);
    console.log('\nEndpoints:');
    console.log('  POST /api/predict - Submit transaction for fraud detection');
    console.log('  GET  /health      - Health check');
    console.log('='.repeat(60));
});
