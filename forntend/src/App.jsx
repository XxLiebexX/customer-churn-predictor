import { useState } from 'react'
import axios from 'axios'
import './App.css'

const defaultForm = {
  gender: 0, SeniorCitizen: 0, Partner: 0, Dependents: 0,
  tenure: 12, PhoneService: 1, MultipleLines: 0, InternetService: 1,
  OnlineSecurity: 0, OnlineBackup: 0, DeviceProtection: 0, TechSupport: 0,
  StreamingTV: 0, StreamingMovies: 0, Contract: 0, PaperlessBilling: 1,
  PaymentMethod: 0, MonthlyCharges: 65.0, TotalCharges: 780.0
}

export default function App() {
  const [form, setForm] = useState(defaultForm)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)

  const handleChange = (e) => {
    setForm({ ...form, [e.target.name]: parseFloat(e.target.value) })
  }

  const handleSubmit = async () => {
    setLoading(true)
    try {
      const res = await axios.post('http://localhost:8000/predict', form)
      setResult(res.data)
    } catch {
      alert('Backend error!')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">
      <div className="header">
        <h1>⚡ CHURN PREDICTOR</h1>
        <p>AI-powered customer churn prediction</p>
      </div>

      <div className="container">
        <div className="form-grid">

          <div className="field">
            <label>Gender (0=Female, 1=Male)</label>
            <select name="gender" onChange={handleChange} value={form.gender}>
              <option value={0}>Female</option>
              <option value={1}>Male</option>
            </select>
          </div>

          <div className="field">
            <label>Senior Citizen</label>
            <select name="SeniorCitizen" onChange={handleChange} value={form.SeniorCitizen}>
              <option value={0}>No</option>
              <option value={1}>Yes</option>
            </select>
          </div>

          <div className="field">
            <label>Partner</label>
            <select name="Partner" onChange={handleChange} value={form.Partner}>
              <option value={0}>No</option>
              <option value={1}>Yes</option>
            </select>
          </div>

          <div className="field">
            <label>Dependents</label>
            <select name="Dependents" onChange={handleChange} value={form.Dependents}>
              <option value={0}>No</option>
              <option value={1}>Yes</option>
            </select>
          </div>

          <div className="field">
            <label>Tenure (months)</label>
            <input type="number" name="tenure" value={form.tenure} onChange={handleChange} />
          </div>

          <div className="field">
            <label>Contract</label>
            <select name="Contract" onChange={handleChange} value={form.Contract}>
              <option value={0}>Month-to-month</option>
              <option value={1}>One year</option>
              <option value={2}>Two year</option>
            </select>
          </div>

          <div className="field">
            <label>Internet Service</label>
            <select name="InternetService" onChange={handleChange} value={form.InternetService}>
              <option value={0}>No</option>
              <option value={1}>DSL</option>
              <option value={2}>Fiber optic</option>
            </select>
          </div>

          <div className="field">
            <label>Online Security</label>
            <select name="OnlineSecurity" onChange={handleChange} value={form.OnlineSecurity}>
              <option value={0}>No</option>
              <option value={1}>Yes</option>
            </select>
          </div>

          <div className="field">
            <label>Tech Support</label>
            <select name="TechSupport" onChange={handleChange} value={form.TechSupport}>
              <option value={0}>No</option>
              <option value={1}>Yes</option>
            </select>
          </div>

          <div className="field">
            <label>Streaming TV</label>
            <select name="StreamingTV" onChange={handleChange} value={form.StreamingTV}>
              <option value={0}>No</option>
              <option value={1}>Yes</option>
            </select>
          </div>

          <div className="field">
            <label>Monthly Charges (₹)</label>
            <input type="number" name="MonthlyCharges" value={form.MonthlyCharges} onChange={handleChange} />
          </div>

          <div className="field">
            <label>Total Charges (₹)</label>
            <input type="number" name="TotalCharges" value={form.TotalCharges} onChange={handleChange} />
          </div>

          <div className="field">
            <label>Payment Method</label>
            <select name="PaymentMethod" onChange={handleChange} value={form.PaymentMethod}>
              <option value={0}>Electronic check</option>
              <option value={1}>Mailed check</option>
              <option value={2}>Bank transfer</option>
              <option value={3}>Credit card</option>
            </select>
          </div>

          <div className="field">
            <label>Paperless Billing</label>
            <select name="PaperlessBilling" onChange={handleChange} value={form.PaperlessBilling}>
              <option value={0}>No</option>
              <option value={1}>Yes</option>
            </select>
          </div>

        </div>

        <button className="predict-btn" onClick={handleSubmit} disabled={loading}>
          {loading ? 'ANALYZING...' : '⚡ PREDICT CHURN'}
        </button>

        {result && (
          <div className={`result ${result.prediction === 'Churn' ? 'churn' : 'no-churn'}`}>
            <div className="result-title">
              {result.prediction === 'Churn' ? '⚠️ LIKELY TO CHURN' : '✅ LIKELY TO STAY'}
            </div>
            <div className="result-stats">
              <div className="stat">
                <div className="stat-val">{result.probability}%</div>
                <div className="stat-key">Churn Probability</div>
              </div>
              <div className="stat">
                <div className="stat-val">{result.risk}</div>
                <div className="stat-key">Risk Level</div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}