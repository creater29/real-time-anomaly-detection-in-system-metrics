# Real-Time Anomaly Detection System 🚀

This project simulates a real-time server monitoring system that generates synthetic metrics (CPU, Memory, Latency), engineers contextual features, and detects anomalies using machine learning (Isolation Forest and LSTM Autoencoders).

## Architecture

```text
[ Synthetic Data Generator ]  --> (Raw Metrics: CSV)
            |
            v
[ Feature Engineering ]       --> (Time-Series Features: Rolling/Cyclical)
            |
            +--> [ Isolation Forest Model (Baseline) ]
            |
            +--> [ PyTorch LSTM Autoencoder Model ]
            |
            v
[ Streaming Simulator ]       --> Replays data with artificial delay
            |
            v
[ Streamlit Dashboard ]       --> Real-time visualization & alerting
```

## Setup Instructions

1. **Clone the repository and enter directory:**
   ```bash
   git clone <repo_url>
   cd <repo_directory>
   ```

2. **Set up virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Pipeline

Follow these steps in order to execute the end-to-end pipeline:

1. **Generate Synthetic Data:**
   Creates 30 days of metrics with injected seasonality, drift, and anomalies.
   ```bash
   python data_generator.py
   ```

2. **Feature Engineering:**
   Adds rolling window and cyclical time features required for context.
   ```bash
   python feature_engineering.py
   ```

3. **Train Models:**
   - For Isolation Forest baseline:
     ```bash
     python isolation_forest_model.py
     ```
   - For LSTM Autoencoder (Deep Learning approach):
     ```bash
     python lstm_autoencoder_model.py
     ```

4. **Run Stream Simulation / Dashboard:**
   Start the interactive web dashboard to see the system score metrics in real-time.
   ```bash
   streamlit run dashboard.py
   ```

## Key Concepts & Design Decisions

- **Seasonality & Drift**: Using static thresholds (e.g. CPU > 80%) fails in production due to normal daily traffic peaks and organic usage growth. This project relies on ML models to learn the *patterns* of the data rather than fixed limits.
- **Feature Engineering**: Models are provided with rolling standard deviations, means, and cyclical time features to understand the context of a metric spike.
- **LSTM Autoencoders**: Uses reconstruction error as an anomaly score. By training the network to reconstruct *only* normal data, it fails (producing a high error) when presented with an anomaly it has never seen before.
- **Thresholds & Trade-offs**: Emphasizes the Precision-Recall trade-off. Threshold calibration is framed as a business decision balancing "alert fatigue" (False Positives) vs. "missed outages" (False Negatives).
