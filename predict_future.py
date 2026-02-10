"""
Future Stock Price Prediction
Predict future stock prices using the trained LSTM model
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
import pickle
import os
from datetime import datetime, timedelta

# Configuration
SEQUENCE_LENGTH = 60  # Must match training configuration
DAYS_TO_PREDICT = 30  # Number of days to predict into the future

def load_model_and_scaler():
    """Load the trained model and scaler"""
    if not os.path.exists('saved_model.h5'):
        print("Error: saved_model.h5 not found!")
        print("Please train the model first using train_lstm_model.py")
        return None, None
    
    if not os.path.exists('scaler.pkl'):
        print("Error: scaler.pkl not found!")
        print("Please train the model first using train_lstm_model.py")
        return None, None
    
    model = load_model('saved_model.h5')
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    print("✓ Model and scaler loaded successfully")
    return model, scaler

def predict_future_prices(model, scaler, historical_data, days_ahead=30):
    """
    Predict future stock prices
    
    Args:
        model: Trained LSTM model
        scaler: Fitted MinMaxScaler
        historical_data: DataFrame with historical prices
        days_ahead: Number of days to predict into the future
        
    Returns:
        DataFrame with predicted future prices and dates
    """
    # Get the last SEQUENCE_LENGTH days of closing prices
    close_prices = historical_data['Close'].values[-SEQUENCE_LENGTH:].reshape(-1, 1)
    
    # Normalize the data
    scaled_data = scaler.transform(close_prices)
    
    # Prepare for prediction
    predictions = []
    current_sequence = scaled_data.copy()
    
    print(f"\nPredicting next {days_ahead} days...")
    
    # Predict day by day
    for day in range(days_ahead):
        # Reshape for LSTM input [samples, time steps, features]
        input_sequence = current_sequence[-SEQUENCE_LENGTH:].reshape(1, SEQUENCE_LENGTH, 1)
        
        # Predict next day
        next_price_scaled = model.predict(input_sequence, verbose=0)
        predictions.append(next_price_scaled[0, 0])
        
        # Update sequence: remove first value, add predicted value
        current_sequence = np.append(current_sequence[1:], next_price_scaled)
        current_sequence = current_sequence.reshape(-1, 1)
        
        if (day + 1) % 10 == 0:
            print(f"  Predicted {day + 1}/{days_ahead} days")
    
    # Inverse transform predictions to original scale
    predictions = np.array(predictions).reshape(-1, 1)
    predictions = scaler.inverse_transform(predictions)
    
    # Create future dates
    last_date = pd.to_datetime(historical_data['Date'].iloc[-1])
    future_dates = [last_date + timedelta(days=i+1) for i in range(days_ahead)]
    
    # Create DataFrame
    future_df = pd.DataFrame({
        'Date': future_dates,
        'Predicted_Close': predictions.flatten()
    })
    
    return future_df

def plot_future_predictions(historical_data, future_predictions, days_to_show=90):
    """
    Plot historical data and future predictions
    
    Args:
        historical_data: DataFrame with historical prices
        future_predictions: DataFrame with future predictions
        days_to_show: Number of recent historical days to show
    """
    # Get recent historical data
    recent_historical = historical_data.tail(days_to_show)
    
    plt.figure(figsize=(16, 8))
    
    # Plot historical prices
    plt.plot(recent_historical['Date'], 
             recent_historical['Close'], 
             label='Historical Prices', 
             color='#2E86C1', 
             linewidth=2.5,
             marker='o',
             markersize=3)
    
    # Plot future predictions
    plt.plot(future_predictions['Date'], 
             future_predictions['Predicted_Close'], 
             label='Future Predictions', 
             color='#E74C3C', 
             linewidth=2.5,
             linestyle='--',
             marker='s',
             markersize=4)
    
    # Add vertical line at prediction start
    plt.axvline(x=recent_historical['Date'].iloc[-1], 
                color='green', 
                linestyle=':', 
                linewidth=2,
                label='Prediction Start',
                alpha=0.7)
    
    plt.title('Stock Price: Historical Data & Future Predictions', 
              fontsize=18, 
              fontweight='bold',
              pad=20)
    plt.xlabel('Date', fontsize=14, fontweight='bold')
    plt.ylabel('Stock Price (₹)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=12, loc='best')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # Save plot
    plt.savefig('future_predictions.png', dpi=300, bbox_inches='tight')
    print("\n✓ Plot saved as 'future_predictions.png'")
    plt.show()

def save_predictions_to_csv(future_predictions, filename='future_predictions.csv'):
    """Save future predictions to CSV file"""
    future_predictions.to_csv(filename, index=False)
    print(f"✓ Predictions saved to {filename}")

def main():
    """Main prediction pipeline"""
    print("="*60)
    print("  FUTURE STOCK PRICE PREDICTION")
    print("="*60)
    
    # Check if dataset exists
    dataset_path = 'NSE-Tata-Global-Beverages-Limited.csv'
    if not os.path.exists(dataset_path):
        print(f"\nError: {dataset_path} not found!")
        return
    
    # Load model and scaler
    model, scaler = load_model_and_scaler()
    if model is None or scaler is None:
        return
    
    # Load historical data
    print(f"\nLoading historical data from {dataset_path}...")
    df = pd.read_csv(dataset_path)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')
    print(f"✓ Loaded {len(df)} historical records")
    print(f"  Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
    
    # Check if we have enough data
    if len(df) < SEQUENCE_LENGTH:
        print(f"\nError: Need at least {SEQUENCE_LENGTH} days of historical data")
        print(f"Currently have: {len(df)} days")
        return
    
    # Get user input for number of days to predict
    print(f"\n{'='*60}")
    try:
        days_input = input(f"Enter number of days to predict (default {DAYS_TO_PREDICT}): ").strip()
        days_to_predict = int(days_input) if days_input else DAYS_TO_PREDICT
        
        if days_to_predict < 1 or days_to_predict > 365:
            print("Using default value of 30 days (valid range: 1-365)")
            days_to_predict = DAYS_TO_PREDICT
    except ValueError:
        print(f"Invalid input. Using default: {DAYS_TO_PREDICT} days")
        days_to_predict = DAYS_TO_PREDICT
    
    print(f"{'='*60}")
    
    # Predict future prices
    future_predictions = predict_future_prices(model, scaler, df, days_to_predict)
    
    # Display predictions
    print(f"\n{'='*60}")
    print("FUTURE PRICE PREDICTIONS")
    print(f"{'='*60}")
    print(f"\nLast Historical Price: ₹{df['Close'].iloc[-1]:.2f} on {df['Date'].iloc[-1].date()}")
    print(f"\nPredicted Prices for Next {days_to_predict} Days:")
    print("-" * 60)
    
    # Show first 10, middle 5, and last 10 predictions
    if days_to_predict <= 20:
        print(future_predictions.to_string(index=False))
    else:
        print(future_predictions.head(10).to_string(index=False))
        print("\n... (showing first 10 and last 10) ...\n")
        print(future_predictions.tail(10).to_string(index=False))
    
    # Statistics
    print(f"\n{'='*60}")
    print("PREDICTION STATISTICS")
    print(f"{'='*60}")
    print(f"Predicted Lowest Price:  ₹{future_predictions['Predicted_Close'].min():.2f}")
    print(f"Predicted Highest Price: ₹{future_predictions['Predicted_Close'].max():.2f}")
    print(f"Predicted Average Price: ₹{future_predictions['Predicted_Close'].mean():.2f}")
    print(f"Expected Price Change:   ₹{future_predictions['Predicted_Close'].iloc[-1] - df['Close'].iloc[-1]:.2f}")
    
    change_percent = ((future_predictions['Predicted_Close'].iloc[-1] - df['Close'].iloc[-1]) / df['Close'].iloc[-1]) * 100
    print(f"Expected % Change:       {change_percent:+.2f}%")
    
    # Save predictions
    save_predictions_to_csv(future_predictions)
    
    # Plot predictions
    print(f"\n{'='*60}")
    print("Generating visualization...")
    plot_future_predictions(df, future_predictions, days_to_show=90)
    
    print(f"\n{'='*60}")
    print("PREDICTION COMPLETE!")
    print(f"{'='*60}")
    print("✓ Predictions saved: future_predictions.csv")
    print("✓ Visualization saved: future_predictions.png")
    print(f"{'='*60}\n")
    
    # Warning
    print("⚠️  DISCLAIMER:")
    print("These predictions are based on historical patterns and should")
    print("NOT be used as the sole basis for investment decisions.")
    print("Stock markets are influenced by many unpredictable factors.")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
