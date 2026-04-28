import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
import joblib

# Check if GPU is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features, hidden_dim=64):
        super(LSTMAutoencoder, self).__init__()
        # Encoder
        self.encoder = nn.LSTM(input_size=n_features, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        # Decoder
        self.decoder = nn.LSTM(input_size=hidden_dim, hidden_size=n_features, num_layers=1, batch_first=True)

    def forward(self, x):
        # x shape: (batch_size, seq_len, n_features)

        # Encode
        _, (hidden, _) = self.encoder(x)

        # hidden shape: (1, batch_size, hidden_dim)
        # We need to repeat this hidden state for every time step in the sequence
        # to feed it into the decoder.
        seq_len = x.shape[1]
        hidden = hidden.repeat(seq_len, 1, 1).transpose(0, 1) # shape: (batch_size, seq_len, hidden_dim)

        # Decode
        out, _ = self.decoder(hidden) # out shape: (batch_size, seq_len, n_features)
        return out

def create_sequences(data, seq_length):
    xs = []
    for i in range(len(data) - seq_length):
        xs.append(data[i:(i + seq_length)])
    return np.array(xs)

def train_and_evaluate_lstm():
    print("Loading engineered data...")
    df = pd.read_csv("server_metrics_features.csv", index_col='timestamp', parse_dates=True)

    feature_cols = [col for col in df.columns if col != 'is_anomaly']

    train_end_idx = 25 * 24 * 60

    # We fit the scaler ONLY on training data to prevent data leakage
    scaler = joblib.load('scaler.pkl')

    train_data = df[feature_cols].iloc[:train_end_idx]
    test_data = df[feature_cols].iloc[train_end_idx:]
    y_test = df['is_anomaly'].iloc[train_end_idx:]

    train_data_scaled = scaler.transform(train_data)
    test_data_scaled = scaler.transform(test_data)

    # 1. Create Sequences
    # LSTMs require data in the format [batch_size, sequence_length, n_features]
    seq_length = 30 # Look at the last 30 minutes to predict

    X_train_seq = create_sequences(train_data_scaled, seq_length)
    X_test_seq = create_sequences(test_data_scaled, seq_length)

    # Adjust y_test to match the sequence length
    y_test_seq = y_test.iloc[seq_length:].values

    # 2. PyTorch DataLoaders
    train_tensor = torch.tensor(X_train_seq, dtype=torch.float32)
    train_dataset = TensorDataset(train_tensor, train_tensor) # Autoencoder: input is target
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

    # 3. Initialize Model
    n_features = X_train_seq.shape[2]
    model = LSTMAutoencoder(n_features=n_features).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 4. Train Model
    epochs = 10
    print("Training LSTM Autoencoder...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {train_loss/len(train_loader):.4f}")

    # Save model
    torch.save(model.state_dict(), 'lstm_autoencoder.pth')

    # 5. Evaluate and set threshold
    print("Evaluating model...")
    model.eval()

    # Calculate reconstruction error on training data to set a threshold
    with torch.no_grad():
        train_tensor_all = torch.tensor(X_train_seq, dtype=torch.float32).to(device)
        train_reconstruction = model(train_tensor_all)
        # Mean absolute error per sequence
        train_loss = torch.mean(torch.abs(train_reconstruction - train_tensor_all), dim=[1, 2]).cpu().numpy()

    # Set threshold as the 99th percentile of training reconstruction error
    # Because training data is "normal", anything that has a higher error than 99% of normal data is flagged.
    threshold = np.percentile(train_loss, 99)
    print(f"Reconstruction Error Threshold: {threshold:.4f}")

    # Evaluate on test data
    test_tensor = torch.tensor(X_test_seq, dtype=torch.float32).to(device)
    with torch.no_grad():
        test_reconstruction = model(test_tensor)
        test_loss = torch.mean(torch.abs(test_reconstruction - test_tensor), dim=[1, 2]).cpu().numpy()

    preds = (test_loss > threshold).astype(int)

    print("\nClassification Report (LSTM Autoencoder):")
    print(classification_report(y_test_seq, preds))

    precision = precision_score(y_test_seq, preds)
    recall = recall_score(y_test_seq, preds)
    f1 = f1_score(y_test_seq, preds)

    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    # Compare with Isolation Forest roughly
    print("\nNotice how the Precision/Recall tradeoff compares to the Isolation Forest!")

if __name__ == "__main__":
    train_and_evaluate_lstm()
