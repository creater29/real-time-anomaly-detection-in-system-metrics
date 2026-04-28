import time
import json
import redis
import torch
import numpy as np
import joblib
import pandas as pd
from lstm_autoencoder_model import LSTMAutoencoder

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def start_consumer():
    # Connect to Redis
    try:
        r = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)
        r.ping() # Test connection
    except redis.exceptions.ConnectionError:
        print("ERROR: Could not connect to Redis. Make sure Redis server is running.")
        return

    print("Loading models...")
    df = pd.read_csv("server_metrics_features.csv", nrows=1)
    feature_cols = [col for col in df.columns if col not in ['timestamp', 'is_anomaly']]

    scaler = joblib.load('scaler.pkl')
    model = LSTMAutoencoder(n_features=len(feature_cols)).to(device)
    model.load_state_dict(torch.load('lstm_autoencoder.pth', weights_only=True, map_location=device))
    model.eval()

    THRESHOLD = 0.6
    SEQ_LENGTH = 30
    sliding_window = []

    stream_name = "server_metrics_stream"
    consumer_group = "anomaly_detectors"
    consumer_name = "worker_1"

    # Try to create consumer group, ignore if it already exists
    try:
        r.xgroup_create(stream_name, consumer_group, id='0', mkstream=True)
    except redis.exceptions.ResponseError as e:
        if "BUSYGROUP" not in str(e):
            print(f"Error creating group: {e}")

    print(f"Listening to stream {stream_name} as {consumer_name}...")
    print("-" * 50)

    try:
        while True:
            # Read from stream. '>' means read new messages not delivered to this group yet
            messages = r.xreadgroup(consumer_group, consumer_name, {stream_name: '>'}, count=1, block=1000)

            if not messages:
                continue

            for stream, msg_list in messages:
                for msg_id, payload in msg_list:
                    # Parse payload
                    timestamp = payload['timestamp']
                    features_dict = json.loads(payload['features_json'])

                    # Ensure features are in the same order as training
                    features_array = [features_dict[col] for col in feature_cols]

                    # Scale
                    scaled_features = scaler.transform([features_array])[0]
                    sliding_window.append(scaled_features)

                    if len(sliding_window) > SEQ_LENGTH:
                        sliding_window.pop(0)

                    if len(sliding_window) == SEQ_LENGTH:
                        seq_tensor = torch.tensor(np.array([sliding_window]), dtype=torch.float32).to(device)
                        with torch.no_grad():
                            reconstruction = model(seq_tensor)
                            loss = torch.mean(torch.abs(reconstruction - seq_tensor)).item()

                        status = "🔴 ANOMALY" if loss > THRESHOLD else "🟢 NORMAL"
                        print(f"[{timestamp}] Score: {loss:.3f} -> {status}")
                    else:
                        print(f"[{timestamp}] Buffering... ({len(sliding_window)}/{SEQ_LENGTH})")

                    # Acknowledge message processing so it's removed from pending list
                    r.xack(stream_name, consumer_group, msg_id)

    except KeyboardInterrupt:
        print("\nConsumer stopped.")

if __name__ == "__main__":
    start_consumer()
