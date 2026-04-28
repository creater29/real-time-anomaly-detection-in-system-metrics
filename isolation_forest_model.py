import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
import joblib

def train_and_evaluate_isolation_forest():
    print("Loading engineered data...")
    df = pd.read_csv("server_metrics_features.csv", index_col='timestamp', parse_dates=True)

    # Define feature columns (exclude the label)
    feature_cols = [col for col in df.columns if col != 'is_anomaly']

    # Split data: First 25 days for training, last 5 days for testing
    train_end_idx = 25 * 24 * 60

    X_train = df[feature_cols].iloc[:train_end_idx]
    y_train = df['is_anomaly'].iloc[:train_end_idx] # Should be all 0s based on our generation

    X_test = df[feature_cols].iloc[train_end_idx:]
    y_test = df['is_anomaly'].iloc[train_end_idx:]

    # Scale features
    # Standardizing features is important for Isolation Forest, especially when metrics
    # have different scales (e.g., CPU 0-100, Latency 50-2000)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Save the scaler for later use
    joblib.dump(scaler, 'scaler.pkl')

    print("Training Isolation Forest...")
    # contamination: The expected proportion of outliers in the data.
    # We set it relatively low since anomalies are rare events.
    # Note: Even though our training data has no injected anomalies, setting a small
    # contamination allows the model to flag the most extreme normal variations as potential anomalies.
    model = IsolationForest(n_estimators=100, contamination=0.01, random_state=42)
    model.fit(X_train_scaled)

    # Save the model
    joblib.dump(model, 'isolation_forest.pkl')

    print("Evaluating on test set (last 5 days with anomalies)...")
    # predict() returns 1 for inliers (normal) and -1 for outliers (anomalies)
    # We map this to 0 for normal and 1 for anomaly to match our labels
    preds = model.predict(X_test_scaled)
    preds_mapped = [1 if p == -1 else 0 for p in preds]

    print("\nClassification Report:")
    print(classification_report(y_test, preds_mapped))

    precision = precision_score(y_test, preds_mapped)
    recall = recall_score(y_test, preds_mapped)
    f1 = f1_score(y_test, preds_mapped)

    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")

if __name__ == "__main__":
    train_and_evaluate_isolation_forest()
