import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, 'crypto.csv')

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"CSV file not found at {DATA_PATH}. Please place crypto.csv in {SCRIPT_DIR}.")

# Load data
raw = pd.read_csv(DATA_PATH)

# Use only Close column (named BTC-USD)
if 'BTC-USD' not in raw.columns:
    raise KeyError("Column 'BTC-USD' not found in CSV. Check column names.")

data = raw[['BTC-USD']].astype('float32')

# Scale data
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Create training and test data
sequence_length = 60
train_size = int(len(scaled_data) * 0.8)

if len(scaled_data) <= sequence_length * 2:
    raise ValueError(f"Not enough data to create sequences. Need > {sequence_length*2} rows.")

train_data = []
train_labels = []
test_data = []
test_labels = []

for i in range(sequence_length, train_size):
    train_data.append(scaled_data[i-sequence_length:i])
    train_labels.append(scaled_data[i])

for i in range(max(train_size, sequence_length), len(scaled_data)):
    test_data.append(scaled_data[i-sequence_length:i])
    test_labels.append(scaled_data[i])

train_data = np.array(train_data)
train_labels = np.array(train_labels)
test_data = np.array(test_data)
test_labels = np.array(test_labels)

train_data = np.reshape(train_data, (train_data.shape[0], train_data.shape[1], 1))
test_data = np.reshape(test_data, (test_data.shape[0], test_data.shape[1], 1))

# Build LSTM model
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(sequence_length, 1)),
    LSTM(50),
    Dense(1),
])

model.compile(optimizer='adam', loss='mean_squared_error')

# Train model
history = model.fit(
    train_data,
    train_labels,
    epochs=20,
    batch_size=32,
    validation_split=0.1,
    verbose=2,
)

# Predictions on test data
if len(test_data) == 0:
    raise ValueError("Test set is empty after sequence slicing. Check data size and split ratio.")

test_predictions = model.predict(test_data)
train_predictions = model.predict(train_data)

# Inverse scale
test_predictions = scaler.inverse_transform(test_predictions)
train_predictions = scaler.inverse_transform(train_predictions)
actual = scaler.inverse_transform(scaled_data)

# Plot results
plt.figure(figsize=(14, 7))
plt.plot(actual, label='Actual Price')
plt.plot(range(sequence_length, sequence_length + len(train_predictions)), train_predictions, label='Train Predictions')
plt.plot(range(train_size, train_size + len(test_predictions)), test_predictions, label='Test Predictions')
plt.legend()
plt.title('Crypto Price Prediction (LSTM)')
plt.xlabel('Days')
plt.ylabel('BTC-USD')
plt.grid(True)
plt.tight_layout()
output_path = os.path.join(SCRIPT_DIR, 'crypto_prediction.png')
plt.savefig(output_path)
print(f"Plot saved as {output_path}")
