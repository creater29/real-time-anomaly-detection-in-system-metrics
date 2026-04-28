import pandas as pd
import numpy as np

def engineer_features(df):
    df_engineered = df.copy()

    hours = df_engineered.index.hour
    minutes = df_engineered.index.minute
    time_in_minutes = hours * 60 + minutes

    df_engineered['time_sin'] = np.sin(2 * np.pi * time_in_minutes / (24 * 60))
    df_engineered['time_cos'] = np.cos(2 * np.pi * time_in_minutes / (24 * 60))

    windows = [15, 60]
    metrics = ['cpu_usage', 'memory_usage', 'request_latency']

    for metric in metrics:
        for window in windows:
            df_engineered[f'{metric}_roll_mean_{window}'] = df_engineered[metric].rolling(window=window, min_periods=1).mean()
            df_engineered[f'{metric}_roll_std_{window}'] = df_engineered[metric].rolling(window=window, min_periods=1).std().fillna(0)
            df_engineered[f'{metric}_diff'] = df_engineered[metric].diff().fillna(0)

    return df_engineered

if __name__ == "__main__":
    df = pd.read_csv("server_metrics.csv", index_col='timestamp', parse_dates=True)
    df_features = engineer_features(df)
    df_features.to_csv("server_metrics_features.csv")
