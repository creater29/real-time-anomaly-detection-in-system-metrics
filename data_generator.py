import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def generate_synthetic_data(days=30, freq='1min'):
    """
    Generates synthetic server metrics with seasonality, drift, and anomalies.
    """
    timestamps = pd.date_range(start='2024-01-01', periods=days * 24 * 60, freq=freq)
    n_samples = len(timestamps)
    time_arr = np.arange(n_samples)

    daily_seasonality = np.sin(2 * np.pi * time_arr / (24 * 60) - np.pi/2)
    daily_seasonality = (daily_seasonality + 1) / 2

    drift = np.linspace(0, 1, n_samples)
    noise = np.random.normal(0, 0.05, n_samples)

    cpu_usage = 20 + (daily_seasonality * 60) + (noise * 100)
    cpu_usage = np.clip(cpu_usage, 0, 100)

    memory_usage = 40 + (drift * 40) + (daily_seasonality * 10) + (noise * 50)
    memory_usage = np.clip(memory_usage, 0, 100)

    latency_base = 50 + (daily_seasonality * 150)
    latency_noise = np.random.lognormal(mean=0, sigma=0.5, size=n_samples) * 10
    request_latency = latency_base + latency_noise

    df = pd.DataFrame({
        'timestamp': timestamps,
        'cpu_usage': cpu_usage,
        'memory_usage': memory_usage,
        'request_latency': request_latency,
        'is_anomaly': 0
    })
    df.set_index('timestamp', inplace=True)

    anomaly_start_idx = 25 * 24 * 60
    num_anomalies = 10
    anomaly_indices = np.random.choice(np.arange(anomaly_start_idx, n_samples), size=num_anomalies, replace=False)

    for idx in anomaly_indices:
        anomaly_type = np.random.choice(['cpu_spike', 'memory_spike', 'latency_spike', 'system_crash'])
        duration = np.random.randint(1, 15)
        end_idx = min(idx + duration, n_samples)

        df.iloc[idx:end_idx, df.columns.get_loc('is_anomaly')] = 1

        if anomaly_type == 'cpu_spike':
            df.iloc[idx:end_idx, df.columns.get_loc('cpu_usage')] = np.random.uniform(90, 100, end_idx - idx)
        elif anomaly_type == 'memory_spike':
            df.iloc[idx:end_idx, df.columns.get_loc('memory_usage')] = np.random.uniform(85, 95, end_idx - idx)
        elif anomaly_type == 'latency_spike':
            df.iloc[idx:end_idx, df.columns.get_loc('request_latency')] = df.iloc[idx:end_idx, df.columns.get_loc('request_latency')] * np.random.uniform(3, 5, end_idx - idx)
        elif anomaly_type == 'system_crash':
            df.iloc[idx:end_idx, df.columns.get_loc('cpu_usage')] = np.random.uniform(0, 5, end_idx - idx)
            df.iloc[idx:end_idx, df.columns.get_loc('request_latency')] = np.random.uniform(1000, 2000, end_idx - idx)

    return df

if __name__ == "__main__":
    df = generate_synthetic_data()
    df.to_csv("server_metrics.csv")
