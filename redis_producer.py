import time
import json
import redis
import pandas as pd

def start_producer():
    # Connect to local Redis
    r = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)

    print("Loading test data to simulate metrics...")
    df = pd.read_csv("server_metrics_features.csv", index_col='timestamp', parse_dates=True)
    train_end_idx = 25 * 24 * 60
    test_df = df.iloc[train_end_idx:]

    stream_name = "server_metrics_stream"

    print(f"Starting to produce messages to Redis Stream: {stream_name}")
    try:
        for i in range(len(test_df)):
            current_row = test_df.iloc[i]
            timestamp = str(test_df.index[i])

            # Create the payload (as a dictionary, Redis hashes it)
            payload = {
                'timestamp': timestamp,
                'cpu_usage': str(current_row['cpu_usage']),
                'memory_usage': str(current_row['memory_usage']),
                'request_latency': str(current_row['request_latency']),
                # In a real app, the producer wouldn't send the engineered features or labels.
                # It would just send raw metrics, and the consumer would engineer the features.
                # For this simulation, to reuse our trained models easily, we'll send the pre-engineered features.
                'features_json': json.dumps(current_row.drop('is_anomaly').to_dict())
            }

            # Push to stream
            # '*' means Redis automatically generates the ID
            r.xadd(stream_name, payload, '*')

            print(f"Produced: {timestamp} | CPU: {payload['cpu_usage'][:5]} | Mem: {payload['memory_usage'][:5]}")
            time.sleep(0.5) # Simulate delay

            if i > 100:
                break

    except redis.exceptions.ConnectionError:
        print("ERROR: Could not connect to Redis. Make sure Redis server is running (e.g., via Docker).")
    except KeyboardInterrupt:
        print("\nProducer stopped.")

if __name__ == "__main__":
    start_producer()
