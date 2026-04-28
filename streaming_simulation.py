import time
import pandas as pd
import numpy as np
import torch
import joblib
from lstm_autoencoder_model import LSTMAutoencoder, create_sequences

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def simulate_stream(delay=0.1):
    """
    Simulates a real-time data stream by replaying the test dataset.
    """
    print("Loading test data (last 5 days) for streaming simulation...")
    df = pd.read_csv("server_metrics_features.csv", index_col='timestamp', parse_dates=True)

    # Extract the test portion (last 5 days)
    train_end_idx = 25 * 24 * 60
    test_df = df.iloc[train_end_idx:]

    feature_cols = [col for col in df.columns if col != 'is_anomaly']

    print("Loading models and scalers...")
    scaler = joblib.load('scaler.pkl')

    n_features = len(feature_cols)
    model = LSTMAutoencoder(n_features=n_features).to(device)
    model.load_state_dict(torch.load('lstm_autoencoder.pth', weights_only=True, map_location=device))
    model.eval()

    # We need a fixed threshold. In a real scenario, this is saved during training.
    # We will compute it quickly here for simulation purposes, though ideally
    # it should be saved in Phase 5 and loaded here.
    # For now, let's assume a hardcoded threshold from our training run
    # (or you could pass it in). Let's use a safe value like 0.6
    THRESHOLD = 0.6

    seq_length = 30

    # The sliding window buffer to hold the last 'seq_length' data points
    sliding_window = []

    print("\n--- Starting Stream Simulation ---")
    print("Timestamp | CPU | Memory | Latency | Status")
    print("-" * 55)

    # Simulate receiving one data point at a time
    for i in range(len(test_df)):
        current_row = test_df.iloc[i]
        timestamp = test_df.index[i]
        features = current_row[feature_cols].values
        actual_anomaly = current_row['is_anomaly']

        # 1. Scale the incoming data point
        scaled_features = scaler.transform([features])[0]

        # 2. Add to sliding window
        sliding_window.append(scaled_features)

        # 3. Maintain window size
        if len(sliding_window) > seq_length:
            sliding_window.pop(0)

        # 4. If window is full, run inference
        if len(sliding_window) == seq_length:
            # Prepare tensor [batch_size=1, seq_length=30, features]
            seq_tensor = torch.tensor(np.array([sliding_window]), dtype=torch.float32).to(device)

            with torch.no_grad():
                reconstruction = model(seq_tensor)
                # Calculate mean absolute error for this sequence
                loss = torch.mean(torch.abs(reconstruction - seq_tensor)).item()

            is_predicted_anomaly = loss > THRESHOLD

            # Format output
            status = "🔴 ANOMALY" if is_predicted_anomaly else "🟢 NORMAL"
            if actual_anomaly == 1:
                status += " (True Anomaly)"

            print(f"{timestamp.strftime('%H:%M:%S')} | {current_row['cpu_usage']:5.1f}% | {current_row['memory_usage']:5.1f}% | {current_row['request_latency']:6.1f}ms | {status} | Error: {loss:.3f}")

        else:
            print(f"{timestamp.strftime('%H:%M:%S')} | Buffering... ({len(sliding_window)}/{seq_length})")

        # Simulate real-time delay
        time.sleep(delay)

        # Stop early for demonstration purposes (e.g., after 100 points)
        if i >= 100:
            print("--- Stream Simulation Paused ---")
            break

if __name__ == "__main__":
    simulate_stream(delay=0.05)
