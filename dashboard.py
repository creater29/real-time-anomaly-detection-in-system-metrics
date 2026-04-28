import streamlit as st
import pandas as pd
import numpy as np
import time
import torch
import joblib
import altair as alt
from lstm_autoencoder_model import LSTMAutoencoder

# --- Layout and Config ---
st.set_page_config(
    page_title="Real-Time Server Monitoring",
    page_icon="🖥️",
    layout="wide"
)
st.title("🖥️ Real-Time Server Anomaly Detection")

# --- Initialize session state variables ---
# Streamlit reruns the whole script from top to bottom on every interaction or time update.
# To keep data across these reruns, we MUST store it in st.session_state.
if 'current_idx' not in st.session_state:
    st.session_state.current_idx = 0
if 'sliding_window' not in st.session_state:
    st.session_state.sliding_window = []
if 'history_df' not in st.session_state:
    st.session_state.history_df = pd.DataFrame()
if 'total_anomalies' not in st.session_state:
    st.session_state.total_anomalies = 0

# --- Load Data and Models (Cached so we don't reload on every rerun) ---
@st.cache_resource
def load_assets():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    df = pd.read_csv("server_metrics_features.csv", index_col='timestamp', parse_dates=True)

    train_end_idx = 25 * 24 * 60
    test_df = df.iloc[train_end_idx:]

    feature_cols = [col for col in df.columns if col != 'is_anomaly']
    scaler = joblib.load('scaler.pkl')

    model = LSTMAutoencoder(n_features=len(feature_cols)).to(device)
    model.load_state_dict(torch.load('lstm_autoencoder.pth', weights_only=True, map_location=device))
    model.eval()

    return test_df, feature_cols, scaler, model, device

test_df, feature_cols, scaler, model, device = load_assets()
THRESHOLD = 0.6
SEQ_LENGTH = 30

# --- UI Layout ---
col1, col2, col3, col4 = st.columns(4)
metric_cpu = col1.empty()
metric_mem = col2.empty()
metric_lat = col3.empty()
metric_status = col4.empty()

st.subheader("Live Metrics")
chart_placeholder = st.empty()

st.sidebar.header("Controls")
is_running = st.sidebar.checkbox("Start Stream", value=False)
delay = st.sidebar.slider("Stream Speed (seconds)", 0.0, 2.0, 0.5)

if st.sidebar.button("Reset Stream"):
    st.session_state.current_idx = 0
    st.session_state.sliding_window = []
    st.session_state.history_df = pd.DataFrame()
    st.session_state.total_anomalies = 0
    st.rerun()

# --- Main Loop ---
if is_running and st.session_state.current_idx < len(test_df):

    # Get current point
    current_row = test_df.iloc[st.session_state.current_idx]
    timestamp = test_df.index[st.session_state.current_idx]
    features = current_row[feature_cols].values

    # Process
    scaled_features = scaler.transform([features])[0]
    st.session_state.sliding_window.append(scaled_features)

    if len(st.session_state.sliding_window) > SEQ_LENGTH:
        st.session_state.sliding_window.pop(0)

    status = "Buffering..."
    status_color = "normal"
    is_anomaly = False

    if len(st.session_state.sliding_window) == SEQ_LENGTH:
        seq_tensor = torch.tensor(np.array([st.session_state.sliding_window]), dtype=torch.float32).to(device)
        with torch.no_grad():
            reconstruction = model(seq_tensor)
            loss = torch.mean(torch.abs(reconstruction - seq_tensor)).item()

        if loss > THRESHOLD:
            status = f"ANOMALY (Error: {loss:.2f})"
            status_color = "inverse" # Red in Streamlit metrics
            is_anomaly = True
            st.session_state.total_anomalies += 1
        else:
            status = f"NORMAL (Error: {loss:.2f})"
            status_color = "normal"

    # Update History DataFrame for plotting
    new_data = pd.DataFrame([{
        'Timestamp': timestamp,
        'CPU': current_row['cpu_usage'],
        'Memory': current_row['memory_usage'],
        'Latency': current_row['request_latency'],
        'Is_Anomaly': is_anomaly
    }])
    st.session_state.history_df = pd.concat([st.session_state.history_df, new_data], ignore_index=True)

    # Keep only last 100 points for the chart to keep it clean
    if len(st.session_state.history_df) > 100:
        st.session_state.history_df = st.session_state.history_df.iloc[-100:]

    # --- Update UI ---
    metric_cpu.metric("CPU Usage", f"{current_row['cpu_usage']:.1f}%")
    metric_mem.metric("Memory Usage", f"{current_row['memory_usage']:.1f}%")
    metric_lat.metric("Latency", f"{current_row['request_latency']:.1f}ms")
    metric_status.metric("System Status", status, delta=st.session_state.total_anomalies, delta_color=status_color)

    # Create Altair chart
    chart_df = st.session_state.history_df.melt(id_vars=['Timestamp', 'Is_Anomaly'], value_vars=['CPU', 'Memory', 'Latency'], var_name='Metric', value_name='Value')

    base = alt.Chart(chart_df).encode(x='Timestamp:T')

    lines = base.mark_line().encode(
        y=alt.Y('Value:Q', scale=alt.Scale(zero=False)),
        color='Metric:N'
    ).properties(height=400)

    # Highlight anomalies in red
    anomalies = base.mark_rule(color='red', opacity=0.5, strokeWidth=2).encode(
        opacity=alt.condition(alt.datum.Is_Anomaly == True, alt.value(0.5), alt.value(0))
    )

    chart_placeholder.altair_chart(lines + anomalies, use_container_width=True)

    # Advance index
    st.session_state.current_idx += 1

    # Wait
    time.sleep(delay)
    st.rerun()

elif st.session_state.current_idx >= len(test_df):
    st.write("End of stream reached.")
