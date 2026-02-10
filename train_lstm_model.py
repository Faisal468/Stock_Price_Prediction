"""
Stock Price Prediction using LSTM Neural Network
This script trains an LSTM model on NSE-TATA stock data to predict closing prices.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import os

# Configuration
SEQUENCE_LENGTH = 60  # Use last 60 days to predict next day
EPOCHS = 50
BATCH_SIZE = 32
TEST_SIZE = 0.2
VALIDATION_SPLIT = 0.1

def load_and_preprocess_data(filepath):
    """
    Load and preprocess the NSE-TATA stock dataset.
    
    Args:
        filepath: Path to the CSV file
        
    Returns:
        preprocessed DataFrame
    """
    print("Loading dataset...")
    df = pd.read_csv(filepath)
    
    # Convert Date column to datetime
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Sort by date
    df = df.sort_values('Date')
    
    # Reset index
    df.reset_index(drop=True, inplace=True)
    
    # Handle missing values
    print(f"Missing values before handling:\n{df.isnull().sum()}")
    df.fillna(method='ffill', inplace=True)  # Forward fill
    df.fillna(method='bfill', inplace=True)  # Backward fill for any remaining NaNs
    
    print(f"Dataset shape: {df.shape}")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    
    return df

def create_sequences(data, seq_length):
    """
    Create sequences for LSTM training.
    
    Args:
        data: Normalized closing price data
        seq_length: Number of time steps to use for prediction
        
    Returns:
        X: Input sequences
        y: Target values
    """
    X, y = [], []
    
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i, 0])
        y.append(data[i, 0])
    
    X = np.array(X)
    y = np.array(y)
    
    # Reshape X for LSTM [samples, time steps, features]
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    return X, y

def build_lstm_model(input_shape):
    """
    Build LSTM neural network architecture.
    
    Args:
        input_shape: Shape of input data (time_steps, features)
        
    Returns:
        Compiled LSTM model
    """
    model = Sequential([
        # First LSTM layer with 50 units and return sequences
        LSTM(units=50, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        
        # Second LSTM layer with 50 units
        LSTM(units=50, return_sequences=False),
        Dropout(0.2),
        
        # Dense output layer
        Dense(units=1)
    ])
    
    # Compile model
    model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
    
    return model

def plot_results(actual, predicted, title='Actual vs Predicted Stock Prices'):
    """
    Plot actual vs predicted stock prices.
    
    Args:
        actual: Actual closing prices
        predicted: Predicted closing prices
        title: Plot title
    """
    plt.figure(figsize=(14, 6))
    plt.plot(actual, label='Actual Price', color='blue', linewidth=2)
    plt.plot(predicted, label='Predicted Price', color='red', linestyle='--', linewidth=2)
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Time', fontsize=12)
    plt.ylabel('Stock Price', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('prediction_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Plot saved as 'prediction_results.png'")

def main():
    """Main training pipeline"""
    
    # Check if dataset exists
    dataset_path = 'NSE-TATA-Global-Beverages-Limited.csv'
    if not os.path.exists(dataset_path):
        print(f"Error: {dataset_path} not found!")
        print("Please ensure NSE-TATA-Global-Beverages-Limited.csv is in the same directory as this script.")
        return
    
    # Load and preprocess data
    df = load_and_preprocess_data(dataset_path)
    
    # Extract closing prices
    close_prices = df['Close'].values.reshape(-1, 1)
    
    # Normalize the data
    print("\nNormalizing data...")
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(close_prices)
    
    # Create sequences
    print(f"Creating sequences with length {SEQUENCE_LENGTH}...")
    X, y = create_sequences(scaled_data, SEQUENCE_LENGTH)
    print(f"Total sequences created: {len(X)}")
    
    # Split data into training and testing sets
    split_idx = int(len(X) * (1 - TEST_SIZE))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Build model
    print("\nBuilding LSTM model...")
    model = build_lstm_model(input_shape=(X_train.shape[1], 1))
    model.summary()
    
    # Early stopping callback
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    # Train model
    print(f"\nTraining model for {EPOCHS} epochs...")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        callbacks=[early_stop],
        verbose=1
    )
    
    # Evaluate model
    print("\nEvaluating model on test set...")
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss (MSE): {test_loss:.6f}")
    print(f"Test MAE: {test_mae:.6f}")
    
    # Make predictions
    print("\nMaking predictions...")
    predictions = model.predict(X_test, verbose=0)
    
    # Inverse transform to get actual prices
    predictions = scaler.inverse_transform(predictions)
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
    
    # Calculate metrics
    mse = np.mean((y_test_actual - predictions) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_test_actual - predictions))
    mape = np.mean(np.abs((y_test_actual - predictions) / y_test_actual)) * 100
    
    print("\n" + "="*50)
    print("MODEL PERFORMANCE METRICS")
    print("="*50)
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
    print("="*50)
    
    # Plot results
    print("\nGenerating visualization...")
    plot_results(y_test_actual, predictions)
    
    # Save model
    model_path = 'saved_model.h5'
    print(f"\nSaving model to {model_path}...")
    model.save(model_path)
    print("Model saved successfully!")
    
    # Save scaler for later use
    import pickle
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("Scaler saved as 'scaler.pkl'")
    
    # Save training history
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Training MAE')
    plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.title('Model MAE', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("Training history saved as 'training_history.png'")
    
    print("\n" + "="*50)
    print("TRAINING COMPLETE!")
    print("="*50)
    print(f"✓ Model saved: {model_path}")
    print("✓ Scaler saved: scaler.pkl")
    print("✓ Predictions plot: prediction_results.png")
    print("✓ Training history: training_history.png")

if __name__ == "__main__":
    main()
