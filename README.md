# 📈 Stock Price Prediction Using LSTM with Interactive Dashboard







A comprehensive machine learning project that predicts stock closing prices using LSTM neural networks and visualizes predictions through an interactive Plotly Dash dashboard.

## 🎯 Project Overview

This project consists of two main components:

1. **LSTM Price Prediction Model**: Trains a deep learning model to predict NSE-TATA stock closing prices
2. **Interactive Dashboard**: Visualizes predictions and analyzes multiple stocks (Apple, Tesla, Facebook, Microsoft)

## 📁 Project Structure

```
Stock Price/
│
├── train_lstm_model.py          # LSTM model training script
├── dashboard.py                 # Interactive Dash dashboard
├── requirements.txt             # Python dependencies
├── README.md                    # This file
│
├── NSE-TATA.csv                # Single stock dataset (required)
├── stock_data.csv              # Multi-stock dataset (required)
│
└── Generated Files:
    ├── saved_model.h5          # Trained LSTM model
    ├── scaler.pkl              # MinMaxScaler for normalization
    ├── prediction_results.png  # Prediction visualization
    └── training_history.png    # Training metrics plot
```

## 🔧 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup Steps

1. **Clone or navigate to the project directory**

```bash
https://github.com/Faisal468/Stock_Price_Prediction.git

```

2. **Create a virtual environment (recommended)**

```bash
python -m venv venv
```

3. **Activate the virtual environment**

Windows:
```bash
venv\Scripts\activate
```

Linux/Mac:
```bash
source venv/bin/activate
```

4. **Install dependencies**

```bash
pip install -r requirements.txt
```

## 📊 Required Datasets

### 1. NSE-TATA.csv
Contains historical stock data for NSE-TATA with columns:
- Date
- Open
- High
- Low
- Close
- Volume

### 2. stock_data.csv
Contains multi-stock data with columns:
- Date
- Stock (AAPL, TSLA, FB, MSFT)
- Open
- High
- Low
- Close
- Volume

**Important**: Place both CSV files in the project root directory before running the scripts.

## 🚀 Usage

### Part 1: Train the LSTM Model

Run the training script to build and train the LSTM model:

```bash
python train_lstm_model.py
```

**What this does:**
- Loads and preprocesses NSE-TATA.csv
- Normalizes data using MinMaxScaler
- Creates 60-day sequences for training
- Builds LSTM architecture (2 LSTM layers + 1 Dense layer)
- Trains the model with early stopping
- Generates predictions and visualizations
- Saves the model as `saved_model.h5`
- Saves the scaler as `scaler.pkl`

**Expected Output:**
- `saved_model.h5` - Trained model
- `scaler.pkl` - Fitted scaler
- `prediction_results.png` - Actual vs Predicted prices
- `training_history.png` - Loss and MAE plots
- Console metrics: RMSE, MAE, MAPE

### Part 2: Launch the Dashboard

After training the model, launch the interactive dashboard:

```bash
python dashboard.py
```

**Access the dashboard at:** `http://127.0.0.1:8050/`

## 📊 Dashboard Features

### Tab 1: NSE TATA Stock Prediction

- **Actual vs Predicted Prices**: Line chart comparing LSTM predictions with actual closing prices
- **Date Range Selector**: Filter data by custom date ranges
- **Statistics Cards**:
  - Latest Actual Price
  - Latest Predicted Price
  - Prediction Error (MAE)
  - Model Accuracy

### Tab 2: Multi-Stock Market Analysis

- **Stock Selector**: Multi-select dropdown for AAPL, TSLA, FB, MSFT
- **High vs Low Prices**: Compare high and low prices over time
- **Trading Volume Analysis**: Bar chart showing trading volumes
- **Closing Price Comparison**: Line chart comparing closing prices
- **Date Range Selector**: Filter analysis period

## 🧠 Model Architecture

### LSTM Neural Network

```
Input Shape: (60, 1)  # 60 time steps, 1 feature

Layer 1: LSTM(50 units, return_sequences=True)
       + Dropout(0.2)

Layer 2: LSTM(50 units)
       + Dropout(0.2)

Output:  Dense(1 unit)

Optimizer: Adam
Loss: Mean Squared Error
```

### Training Configuration

- **Sequence Length**: 60 days
- **Epochs**: 50 (with early stopping)
- **Batch Size**: 32
- **Train/Test Split**: 80/20
- **Validation Split**: 10% of training data

## 📈 Model Performance Metrics

The model is evaluated using:

1. **RMSE** (Root Mean Squared Error): Measures average prediction error
2. **MAE** (Mean Absolute Error): Average absolute difference
3. **MAPE** (Mean Absolute Percentage Error): Percentage-based accuracy

## 🎨 Dashboard Technology Stack

- **Dash**: Web application framework
- **Plotly**: Interactive visualizations
- **Bootstrap**: Responsive UI components
- **Pandas**: Data manipulation
- **NumPy**: Numerical operations
- **TensorFlow/Keras**: Deep learning

## 🔍 Troubleshooting

### Issue: "NSE-TATA.csv not found"
**Solution**: Ensure the CSV file is in the project root directory

### Issue: "Model not loaded"
**Solution**: Run `train_lstm_model.py` first to generate `saved_model.h5`

### Issue: TensorFlow warnings
**Solution**: These are usually informational. The code will still run correctly.

### Issue: Dashboard not loading
**Solution**: 
- Check if port 8050 is available
- Ensure all dependencies are installed
- Verify both CSV files are present

## 📝 Notes

- The model uses the last 60 days of closing prices to predict the next day
- Normalization is crucial - always use the saved scaler for consistency
- The dashboard dynamically generates predictions on date range changes
- Training may take several minutes depending on your hardware

## 🎯 Future Enhancements

- Add more technical indicators (RSI, MACD, Bollinger Bands)
- Implement multi-step ahead predictions
- Add real-time stock data fetching
- Include sentiment analysis from news
- Deploy to cloud (Heroku, AWS, Google Cloud)

## 📄 License

This project is for educational purposes.

## 👤 Author

Created as part of a machine learning portfolio project.

---

**Happy Analyzing! 📊🚀**
