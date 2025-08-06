# 📈 LSTM Autoencoder for Anomaly Detection in Apple Stock Prices

This project uses an LSTM Autoencoder model to detect anomalies in the daily closing prices of Apple Inc. (AAPL) stock. It identifies unusual price behaviors by analyzing reconstruction errors between predicted and actual sequences.

---

## 🔍 Problem Statement

In financial time series, detecting abnormal patterns is crucial for identifying sudden price spikes, crashes, or manipulation. Manual tracking is error-prone — hence, this project leverages deep learning to automate anomaly detection on stock prices using historical data.

---

## 📊 Dataset

- **Source**: [Yahoo Finance](https://finance.yahoo.com/)
- **Ticker**: `AAPL`
- **Columns Used**: `date`, `close`

---

## 🧠 Model Architecture

This project uses a **sequence-to-sequence LSTM Autoencoder**, structured as:

- **Encoder**:
  - `LSTM(128)` + `Dropout(0.2)`
- **RepeatVector**: to repeat the encoded context
- **Decoder**:
  - `LSTM(128, return_sequences=True)` + `Dropout(0.2)`
- **Output**:
  - `TimeDistributed(Dense(1))`

Loss Function: `Mean Absolute Error (MAE)`  
Optimizer: `Adam`

---

## 🧪 Anomaly Detection Logic

1. Train LSTM Autoencoder on historical (normal) data.
2. Calculate **reconstruction error (MAE)** for test sequences.
3. Compute threshold:  
