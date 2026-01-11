import { useState, useEffect } from 'react';
import axios from 'axios';
import {
  BarChart, Bar, LineChart, Line, PieChart, Pie, ScatterChart, Scatter,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, Cell
} from 'recharts';
import './App.css';

const API_BASE = 'http://localhost:3000/api';

const COLORS = {
  fraud: '#ef4444',
  normal: '#10b981',
  warning: '#f59e0b',
  primary: '#2563eb'
};

function App() {
  const [transactions, setTransactions] = useState([]);
  const [threshold, setThreshold] = useState(0.5);
  const [loading, setLoading] = useState(false);
  const [formData, setFormData] = useState({
    transaction_id: '',
    user_id: '',
    amount: '',
    transaction_type: 'Online',
    merchant_category: '',
    country: '',
    hour: '',
    device_risk_score: '',
    ip_risk_score: ''
  });
  const [predictionResult, setPredictionResult] = useState(null);

  // Calculate KPIs
  const totalTransactions = transactions.length;
  const fraudTransactions = transactions.filter(t => t.is_fraud === 1).length;
  const fraudRate = totalTransactions > 0 ? ((fraudTransactions / totalTransactions) * 100).toFixed(2) : 0;
  const highRiskTransactions = transactions.filter(t => t.risk_score > threshold).length;

  // Fraud vs Legitimate data
  const fraudVsLegit = [
    { name: 'Legitimate', value: totalTransactions - fraudTransactions, color: COLORS.normal },
    { name: 'Fraud', value: fraudTransactions, color: COLORS.fraud }
  ];

  // Risk Score Distribution
  const riskBuckets = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
  const riskDistribution = riskBuckets.slice(0, -1).map((bucket, i) => ({
    range: `${bucket.toFixed(1)}-${riskBuckets[i + 1].toFixed(1)}`,
    count: transactions.filter(t => t.risk_score >= bucket && t.risk_score < riskBuckets[i + 1]).length
  }));

  // Fraud Trend by Hour
  const fraudTrend = Array.from({ length: 24 }, (_, hour) => ({
    hour,
    fraudCount: transactions.filter(t => t.hour === hour && t.is_fraud === 1).length,
    totalCount: transactions.filter(t => t.hour === hour).length
  }));

  // Transaction Type vs Fraud Rate
  const types = ['POS', 'Online', 'ATM', 'QR'];
  const typeVsFraud = types.map(type => {
    const typeTransactions = transactions.filter(t => t.transaction_type === type);
    const typeFraud = typeTransactions.filter(t => t.is_fraud === 1).length;
    return {
      type,
      fraudRate: typeTransactions.length > 0 ? (typeFraud / typeTransactions.length * 100).toFixed(2) : 0,
      count: typeTransactions.length
    };
  });

  // Country-wise Fraud
  const countryStats = transactions.reduce((acc, t) => {
    if (!acc[t.country]) acc[t.country] = { total: 0, fraud: 0 };
    acc[t.country].total++;
    if (t.is_fraud === 1) acc[t.country].fraud++;
    return acc;
  }, {});
  const countryFraud = Object.entries(countryStats)
    .map(([country, stats]) => ({ country, fraudCount: stats.fraud, total: stats.total }))
    .sort((a, b) => b.fraudCount - a.fraudCount)
    .slice(0, 10);

  // Risk Scatter Data
  const scatterData = transactions.map(t => ({
    device: t.device_risk_score,
    ip: t.ip_risk_score,
    fraud: t.is_fraud
  }));

  // High-Risk Transactions Table
  const highRiskTable = transactions
    .filter(t => t.risk_score > threshold)
    .sort((a, b) => b.risk_score - a.risk_score)
    .slice(0, 20);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    try {
      const payload = {
        ...formData,
        amount: parseFloat(formData.amount),
        hour: parseInt(formData.hour),
        device_risk_score: parseFloat(formData.device_risk_score),
        ip_risk_score: parseFloat(formData.ip_risk_score)
      };
      
      const response = await axios.post(`${API_BASE}/predict`, payload);
      setPredictionResult(response.data);
      
      // Add to transactions list
      setTransactions(prev => [...prev, { ...payload, ...response.data }]);
      
      // Reset form
      setFormData({
        transaction_id: '',
        user_id: '',
        amount: '',
        transaction_type: 'Online',
        merchant_category: '',
        country: '',
        hour: '',
        device_risk_score: '',
        ip_risk_score: ''
      });
    } catch (error) {
      console.error('Prediction error:', error);
      alert('Error making prediction: ' + (error.response?.data?.error || error.message));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="dashboard">
      <header className="dashboard-header">
        <h1>🛡️ Fraud Detection Dashboard</h1>
        <p>Real-time Transaction Monitoring & Analytics</p>
      </header>

      {/* KPI Cards */}
      <div className="kpi-container">
        <div className="kpi-card">
          <div className="kpi-value">{totalTransactions}</div>
          <div className="kpi-label">Total Transactions</div>
        </div>
        <div className="kpi-card fraud">
          <div className="kpi-value">{fraudTransactions}</div>
          <div className="kpi-label">Fraudulent</div>
        </div>
        <div className="kpi-card rate">
          <div className="kpi-value">{fraudRate}%</div>
          <div className="kpi-label">Fraud Rate</div>
        </div>
        <div className="kpi-card warning">
          <div className="kpi-value">{highRiskTransactions}</div>
          <div className="kpi-label">High Risk (&gt;{threshold})</div>
        </div>
      </div>

      {/* Threshold Slider */}
      <div className="threshold-slider">
        <label>
          Risk Threshold: <strong>{threshold.toFixed(2)}</strong>
          <input
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={threshold}
            onChange={(e) => setThreshold(parseFloat(e.target.value))}
          />
        </label>
      </div>

      {/* Charts Row 1 */}
      <div className="charts-row">
        <div className="chart-card">
          <h3>Fraud vs Legitimate</h3>
          <ResponsiveContainer width="100%" height={250}>
            <PieChart>
              <Pie data={fraudVsLegit} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={80} label>
                {fraudVsLegit.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={entry.color} />
                ))}
              </Pie>
              <Tooltip />
              <Legend />
            </PieChart>
          </ResponsiveContainer>
        </div>

        <div className="chart-card">
          <h3>Risk Score Distribution</h3>
          <ResponsiveContainer width="100%" height={250}>
            <BarChart data={riskDistribution}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="range" angle={-45} textAnchor="end" height={80} />
              <YAxis />
              <Tooltip />
              <Bar dataKey="count" fill={COLORS.primary} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Charts Row 2 */}
      <div className="charts-row">
        <div className="chart-card full-width">
          <h3>Fraud Trend Over Time (by Hour)</h3>
          <ResponsiveContainer width="100%" height={250}>
            <LineChart data={fraudTrend}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="hour" label={{ value: 'Hour of Day', position: 'insideBottom', offset: -5 }} />
              <YAxis />
              <Tooltip />
              <Legend />
              <Line type="monotone" dataKey="fraudCount" stroke={COLORS.fraud} name="Fraud Count" />
              <Line type="monotone" dataKey="totalCount" stroke={COLORS.primary} name="Total Count" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Charts Row 3 */}
      <div className="charts-row">
        <div className="chart-card">
          <h3>Transaction Type vs Fraud Rate</h3>
          <ResponsiveContainer width="100%" height={250}>
            <BarChart data={typeVsFraud}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="type" />
              <YAxis label={{ value: 'Fraud Rate (%)', angle: -90, position: 'insideLeft' }} />
              <Tooltip />
              <Bar dataKey="fraudRate" fill={COLORS.warning} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="chart-card">
          <h3>Top Countries by Fraud Count</h3>
          <ResponsiveContainer width="100%" height={250}>
            <BarChart data={countryFraud} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" />
              <YAxis dataKey="country" type="category" width={80} />
              <Tooltip />
              <Bar dataKey="fraudCount" fill={COLORS.fraud} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Scatter Plot */}
      <div className="chart-card full-width">
        <h3>Device Risk vs IP Risk Correlation</h3>
        <ResponsiveContainer width="100%" height={300}>
          <ScatterChart>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="device" name="Device Risk" label={{ value: 'Device Risk Score', position: 'insideBottom', offset: -5 }} />
            <YAxis dataKey="ip" name="IP Risk" label={{ value: 'IP Risk Score', angle: -90, position: 'insideLeft' }} />
            <Tooltip cursor={{ strokeDasharray: '3 3' }} />
            <Legend />
            <Scatter name="Normal" data={scatterData.filter(d => d.fraud === 0)} fill={COLORS.normal} />
            <Scatter name="Fraud" data={scatterData.filter(d => d.fraud === 1)} fill={COLORS.fraud} />
          </ScatterChart>
        </ResponsiveContainer>
      </div>

      {/* Transaction Form */}
      <div className="form-section">
        <h2>Submit New Transaction</h2>
        <form onSubmit={handleSubmit} className="transaction-form">
          <div className="form-grid">
            <input
              type="text"
              placeholder="Transaction ID"
              value={formData.transaction_id}
              onChange={(e) => setFormData({ ...formData, transaction_id: e.target.value })}
              required
            />
            <input
              type="text"
              placeholder="User ID"
              value={formData.user_id}
              onChange={(e) => setFormData({ ...formData, user_id: e.target.value })}
              required
            />
            <input
              type="number"
              step="0.01"
              placeholder="Amount"
              value={formData.amount}
              onChange={(e) => setFormData({ ...formData, amount: e.target.value })}
              required
            />
            <select
              value={formData.transaction_type}
              onChange={(e) => setFormData({ ...formData, transaction_type: e.target.value })}
              required
            >
              <option value="POS">POS</option>
              <option value="Online">Online</option>
              <option value="ATM">ATM</option>
              <option value="QR">QR</option>
            </select>
            <input
              type="text"
              placeholder="Merchant Category"
              value={formData.merchant_category}
              onChange={(e) => setFormData({ ...formData, merchant_category: e.target.value })}
              required
            />
            <input
              type="text"
              placeholder="Country"
              value={formData.country}
              onChange={(e) => setFormData({ ...formData, country: e.target.value })}
              required
            />
            <input
              type="number"
              min="0"
              max="23"
              placeholder="Hour (0-23)"
              value={formData.hour}
              onChange={(e) => setFormData({ ...formData, hour: e.target.value })}
              required
            />
            <input
              type="number"
              step="0.01"
              min="0"
              max="1"
              placeholder="Device Risk (0-1)"
              value={formData.device_risk_score}
              onChange={(e) => setFormData({ ...formData, device_risk_score: e.target.value })}
              required
            />
            <input
              type="number"
              step="0.01"
              min="0"
              max="1"
              placeholder="IP Risk (0-1)"
              value={formData.ip_risk_score}
              onChange={(e) => setFormData({ ...formData, ip_risk_score: e.target.value })}
              required
            />
          </div>
          <button type="submit" disabled={loading} className="submit-btn">
            {loading ? 'Analyzing...' : 'Analyze Transaction'}
          </button>
        </form>

        {predictionResult && (
          <div className={`prediction-result ${predictionResult.is_fraud ? 'fraud' : 'normal'}`}>
            <h3>Prediction Result</h3>
            <div className="result-grid">
              <div><strong>Transaction ID:</strong> {predictionResult.transaction_id}</div>
              <div><strong>Fraud:</strong> {predictionResult.is_fraud ? '🚨 FRAUD DETECTED' : '✅ NO FRAUD'}</div>
              <div><strong>Risk Score:</strong> {predictionResult.risk_score}</div>
              <div><strong>XGBoost Prob:</strong> {predictionResult.model_details.xgboost_probability}</div>
              <div><strong>NN Prob:</strong> {predictionResult.model_details.neural_network_probability || 'N/A'}</div>
              <div><strong>NN Used:</strong> {predictionResult.model_details.neural_network_used ? 'Yes' : 'No'}</div>
            </div>
          </div>
        )}
      </div>

      {/* High-Risk Transactions Table */}
      <div className="table-section">
        <h2>High-Risk Transactions (Risk &gt; {threshold})</h2>
        <div className="table-container">
          <table>
            <thead>
              <tr>
                <th>Transaction ID</th>
                <th>User ID</th>
                <th>Amount</th>
                <th>Type</th>
                <th>Country</th>
                <th>Hour</th>
                <th>Device Risk</th>
                <th>IP Risk</th>
                <th>Risk Score</th>
                <th>Fraud</th>
              </tr>
            </thead>
            <tbody>
              {highRiskTable.length === 0 ? (
                <tr><td colSpan="10" style={{textAlign: 'center'}}>No high-risk transactions</td></tr>
              ) : (
                highRiskTable.map((t, i) => (
                  <tr key={i} className={t.is_fraud ? 'fraud-row' : ''}>
                    <td>{t.transaction_id}</td>
                    <td>{t.user_id}</td>
                    <td>${t.amount}</td>
                    <td>{t.transaction_type}</td>
                    <td>{t.country}</td>
                    <td>{t.hour}</td>
                    <td>{t.device_risk_score}</td>
                    <td>{t.ip_risk_score}</td>
                    <td><strong>{t.risk_score}</strong></td>
                    <td>{t.is_fraud ? '🚨' : '✅'}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

export default App;
