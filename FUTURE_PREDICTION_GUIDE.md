# Future Stock Price Prediction - User Guide

## 🔮 Overview

The future prediction feature allows you to predict upcoming stock prices based on historical patterns learned by the LSTM model. This guide explains how to use both the standalone script and the dashboard feature.

---

## 📊 Method 1: Using the predict_future.py Script

### Quick Start

```bash
python predict_future.py
```

### What It Does

1. **Loads the trained LSTM model** (saved_model.h5)
2. **Loads the data scaler** (scaler.pkl)
3. **Reads historical data** from NSE-Tata-Global-Beverages-Limited.csv
4. **Asks you** how many days to predict (default: 30 days)
5. **Generates predictions** day by day
6. **Saves results** to future_predictions.csv
7. **Creates visualization** saved as future_predictions.png

### Example Output

```
==============================================================
  FUTURE STOCK PRICE PREDICTION
==============================================================

✓ LSTM model loaded successfully
✓ Scaler loaded successfully
✓ Loaded 1235 historical records
  Date range: 2018-10-01 to 2023-09-29

==============================================================
Enter number of days to predict (default 30): 45
==============================================================

Predicting next 45 days...
  Predicted 10/45 days
  Predicted 20/45 days
  Predicted 30/45 days
  Predicted 40/45 days

==============================================================
FUTURE PRICE PREDICTIONS
==============================================================

Last Historical Price: ₹850.50 on 2023-09-29

Predicted Prices for Next 45 Days:
------------------------------------------------------------
        Date  Predicted_Close
  2023-09-30           852.30
  2023-10-01           854.10
  2023-10-02           855.90
  ...
  2023-11-13           875.20

==============================================================
PREDICTION STATISTICS
==============================================================
Predicted Lowest Price:  ₹850.20
Predicted Highest Price: ₹876.50
Predicted Average Price: ₹863.40
Expected Price Change:   ₹24.70
Expected % Change:       +2.90%

✓ Predictions saved: future_predictions.csv
✓ Visualization saved: future_predictions.png

==============================================================
PREDICTION COMPLETE!
==============================================================

⚠️  DISCLAIMER:
These predictions are based on historical patterns and should
NOT be used as the sole basis for investment decisions.
Stock markets are influenced by many unpredictable factors.
```

### Generated Files

After running the script, you'll find:

1. **future_predictions.csv** - Table of predicted prices with dates
2. **future_predictions.png** - Visual chart showing historical + predicted prices

---

## 🌐 Method 2: Using the Dashboard (Tab 3)

### How to Access

1. **Start the dashboard:**
   ```bash
   python dashboard.py
   ```

2. **Open browser:** http://127.0.0.1:8050/

3. **Navigate to Tab 3:** "🔮 Future Price Prediction"

### Dashboard Features

#### Controls

1. **Days Slider**
   - Range: 7 to 90 days
   - Pre-marked values: 7, 30, 60, 90 days
   - Drag to select any value in between
   - Tooltip shows current selection

2. **Generate Predictions Button**
   - Click to generate predictions
   - Uses the value from the slider
   - Updates chart and statistics instantly

#### Visualization

**Interactive Chart** showing:
- **Blue line**: Recent historical prices (last 90 days)
- **Red dashed line**: Future predictions
- **Green dotted line**: Marks where prediction starts
- **Shaded area**: Highlights the prediction zone
- **Hover tooltips**: Show exact dates and prices

#### Statistics Cards

Four cards display key metrics:

1. **Current Price** (Blue)
   - Latest historical closing price
   - From the most recent trading day

2. **Predicted Price** (Red)
   - Forecasted price at the end of prediction period
   - Based on selected number of days

3. **Expected Change** (Purple)
   - Absolute price difference
   - Shows +/- symbol

4. **Change %** (Green/Red)
   - Percentage change
   - Positive = green, Negative = red

#### Example Stats

```
Current Price:     ₹850.50
Predicted Price:   ₹875.20
Expected Change:   +₹24.70
Change %:          +2.90%
```

---

## 🧠 How It Works

### Prediction Process

1. **Takes last 60 days** of closing prices
2. **Normalizes** using the same scaler from training
3. **Feeds to LSTM model** for day 1 prediction
4. **Updates sequence** by removing day 1, adding prediction
5. **Repeats** for each subsequent day
6. **Inverse transforms** to get actual price values

### Key Points

- Each prediction builds on the previous one (recursive)
- Uses the same 60-day window throughout
- Model was trained on historical patterns
- Predictions become less certain further out

---

## ⚠️ Important Limitations

### What Affects Accuracy

1. **Time Horizon**
   - Short-term (7-14 days): More reliable
   - Medium-term (15-30 days): Moderate confidence
   - Long-term (60-90 days): Less certain

2. **Market Events**
   - Cannot predict unexpected news
   - Doesn't account for economic announcements
   - Ignores company-specific events
   - Misses regulatory changes

3. **Model Limitations**
   - Only learned from historical patterns
   - Assumes similar market conditions
   - Cannot adapt to structural changes

### Best Practices

✅ **DO:**
- Use predictions as **ONE** input among many
- Combine with fundamental analysis
- Consider market sentiment and news
- Update model regularly with new data
- Test predictions against actual outcomes

❌ **DON'T:**
- Make investment decisions based solely on predictions
- Ignore risk management
- Assume predictions will be exact
- Over-rely on long-term forecasts

---

## 📈 Interpretation Guide

### Trend Analysis

**Upward Trend (Prediction > Current)**
```
Current:    ₹850
Predicted:  ₹900 (+5.88%)
```
- Model sees bullish pattern
- Historical momentum positive
- Consider: Is this sustainable?

**Downward Trend (Prediction < Current)**
```
Current:    ₹850
Predicted:  ₹800 (-5.88%)
```
- Model sees bearish pattern
- Historical momentum negative
- Consider: Oversold opportunity?

**Sideways/Flat (Prediction ≈ Current)**
```
Current:    ₹850
Predicted:  ₹855 (+0.59%)
```
- Model sees consolidation
- Low volatility expected
- Consider: Wait for breakout?

---

## 🔧 Customization

### Modify Prediction Length

In `predict_future.py`, change:
```python
DAYS_TO_PREDICT = 30  # Change to your desired default
```

### Modify Sequence Length

**Warning:** Must match training configuration!

In both `predict_future.py` and `dashboard.py`:
```python
SEQUENCE_LENGTH = 60  # Must match train_lstm_model.py
```

### Dashboard Slider Range

In `dashboard.py`, find the slider configuration:
```python
dcc.Slider(
    id='days-slider',
    min=7,        # Minimum days
    max=90,       # Maximum days
    step=1,
    value=30,     # Default value
    marks={
        7: '7 days',
        30: '30 days',
        60: '60 days',
        90: '90 days'
    }
)
```

---

## 📊 Understanding the Visualization

### Color Coding

| Color | Meaning |
|-------|---------|
| **Blue solid** | Actual historical prices |
| **Red dashed** | Predicted future prices |
| **Green dot** | Prediction start point |
| **Light red shade** | Prediction zone |

### Interactive Features

- **Zoom**: Drag to select area
- **Pan**: Click and drag in zoom mode
- **Reset**: Double-click chart
- **Download**: Camera icon (top right)
- **Hover**: Shows exact values

---

## 🎯 Use Cases

### 1. Short-Term Trading (7-14 days)
```bash
python predict_future.py
# Enter: 14
```
Use for:
- Day trading strategies
- Week-ahead planning
- Short-term positions

### 2. Medium-Term Analysis (30-45 days)
```bash
python predict_future.py
# Enter: 30
```
Use for:
- Monthly trends
- Swing trading
- Position sizing

### 3. Long-Term Outlook (60-90 days)
```bash
python predict_future.py
# Enter: 90
```
Use for:
- Quarterly trends
- Investment planning
- Risk assessment

---

## 📝 Tips for Better Predictions

1. **Retrain Regularly**
   - Update model with latest data monthly
   - Keep training window relevant

2. **Validate Predictions**
   - Compare past predictions to actual outcomes
   - Track prediction accuracy over time

3. **Combine Methods**
   - Use technical indicators
   - Consider fundamental analysis
   - Factor in market sentiment

4. **Monitor Confidence**
   - Check model accuracy metrics
   - Be cautious if accuracy drops
   - Consider retraining

---

## 🔄 Workflow Example

### Complete Analysis Workflow

```bash
# Step 1: Train/update model with latest data
python train_lstm_model.py

# Step 2: Generate future predictions
python predict_future.py
# Enter desired days (e.g., 30)

# Step 3: Review predictions
# Open: future_predictions.png
# Review: future_predictions.csv

# Step 4: Interactive analysis (optional)
python dashboard.py
# Navigate to Tab 3
# Experiment with different time horizons

# Step 5: Make informed decision
# Combine predictions with other analysis
# Consider risks and market conditions
```

---

## 📁 Output Files Reference

### future_predictions.csv

```csv
Date,Predicted_Close
2023-09-30,852.30
2023-10-01,854.10
2023-10-02,855.90
...
```

**Columns:**
- `Date`: Future date
- `Predicted_Close`: Predicted closing price

### future_predictions.png

Visual chart with:
- Historical context (last 90 days)
- Future predictions
- Trend indicators
- Clearly marked prediction zone

---

## ❓ Troubleshooting

### "Model not loaded"
**Solution:** Train the model first
```bash
python train_lstm_model.py
```

### "Not enough data"
**Solution:** Ensure at least 60 days of historical data in the CSV

### Very different predictions
**Possible causes:**
- Model needs retraining
- Market conditions changed significantly
- Check data quality

---

## 📚 Additional Resources

- **LSTM Theory**: Understanding time series forecasting
- **Technical Analysis**: Combine with traditional methods
- **Risk Management**: Position sizing and stop losses
- **Market Analysis**: Fundamental and sentiment analysis

---

**Remember: Predictions are tools, not crystal balls! Always do your own research and consider multiple factors before making investment decisions. 📊🧠**
