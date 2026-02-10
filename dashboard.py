"""
Stock Price Analysis Dashboard
Interactive dashboard using Plotly Dash for stock market analysis and LSTM predictions
"""

import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objs as go
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model
import pickle
import os
from datetime import datetime, timedelta

# Initialize Dash app with Bootstrap theme
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Stock Price Analysis Dashboard"

# Global variables
SEQUENCE_LENGTH = 60
lstm_model = None
scaler = None
tata_df = None
multi_stock_df = None

def load_resources():
    """Load all required datasets and models"""
    global lstm_model, scaler, tata_df, multi_stock_df
    
    # Load LSTM model
    if os.path.exists('saved_model.h5'):
        try:
            lstm_model = load_model('saved_model.h5')
            print("✓ LSTM model loaded successfully")
        except Exception as e:
            print(f"Error loading LSTM model: {e}")
    else:
        print("Warning: saved_model.h5 not found. Please train the model first.")
    
    # Load scaler
    if os.path.exists('scaler.pkl'):
        try:
            with open('scaler.pkl', 'rb') as f:
                scaler = pickle.load(f)
            print("✓ Scaler loaded successfully")
        except Exception as e:
            print(f"Error loading scaler: {e}")
    else:
        print("Warning: scaler.pkl not found.")
    
    # Load NSE-TATA dataset
    if os.path.exists('NSE-Tata-Global-Beverages-Limited.csv'):
        tata_df = pd.read_csv('NSE-Tata-Global-Beverages-Limited.csv')
        tata_df['Date'] = pd.to_datetime(tata_df['Date'])
        tata_df = tata_df.sort_values('Date')
        print(f"✓ NSE-TATA dataset loaded: {len(tata_df)} records")
    else:
        print("Warning: NSE-Tata-Global-Beverages-Limited.csv not found.")
    
    # Load multi-stock dataset
    if os.path.exists('stock_data.csv'):
        multi_stock_df = pd.read_csv('stock_data.csv')
        multi_stock_df['Date'] = pd.to_datetime(multi_stock_df['Date'])
        multi_stock_df = multi_stock_df.sort_values('Date')
        print(f"✓ Multi-stock dataset loaded: {len(multi_stock_df)} records")
    else:
        print("Warning: stock_data.csv not found.")

def generate_lstm_predictions(data):
    """Generate LSTM predictions for the entire dataset"""
    if lstm_model is None or scaler is None:
        return None
    
    # Prepare data
    close_prices = data['Close'].values.reshape(-1, 1)
    scaled_data = scaler.transform(close_prices)
    
    # Create sequences and predictions
    predictions = []
    
    for i in range(SEQUENCE_LENGTH, len(scaled_data)):
        sequence = scaled_data[i-SEQUENCE_LENGTH:i]
        sequence = sequence.reshape(1, SEQUENCE_LENGTH, 1)
        pred = lstm_model.predict(sequence, verbose=0)
        predictions.append(pred[0, 0])
    
    # Inverse transform predictions
    predictions = np.array(predictions).reshape(-1, 1)
    predictions = scaler.inverse_transform(predictions)
    
    return predictions

def predict_future_prices(data, days_ahead=30):
    """Predict future stock prices"""
    if lstm_model is None or scaler is None or data is None:
        return None
    
    # Get the last SEQUENCE_LENGTH days
    close_prices = data['Close'].values[-SEQUENCE_LENGTH:].reshape(-1, 1)
    scaled_data = scaler.transform(close_prices)
    
    predictions = []
    current_sequence = scaled_data.copy()
    
    # Predict day by day
    for _ in range(days_ahead):
        input_sequence = current_sequence[-SEQUENCE_LENGTH:].reshape(1, SEQUENCE_LENGTH, 1)
        next_price = lstm_model.predict(input_sequence, verbose=0)
        predictions.append(next_price[0, 0])
        
        # Update sequence
        current_sequence = np.append(current_sequence[1:], next_price)
        current_sequence = current_sequence.reshape(-1, 1)
    
    # Inverse transform
    predictions = np.array(predictions).reshape(-1, 1)
    predictions = scaler.inverse_transform(predictions)
    
    # Create future dates
    last_date = pd.to_datetime(data['Date'].iloc[-1])
    future_dates = [last_date + timedelta(days=i+1) for i in range(days_ahead)]
    
    return pd.DataFrame({
        'Date': future_dates,
        'Predicted_Close': predictions.flatten()
    })


# Load all resources
load_resources()

# App Layout
app.layout = dbc.Container([
    # Header
    dbc.Row([
        dbc.Col([
            html.H1("📈 Stock Price Analysis Dashboard", 
                   className="text-center mb-4 mt-4",
                   style={'color': '#2c3e50', 'fontWeight': 'bold'})
        ])
    ]),
    
    # Tabs
    dbc.Tabs([
        # Tab 1: NSE TATA Stock Prediction
        dbc.Tab([
            dbc.Container([
                dbc.Row([
                    dbc.Col([
                        html.H3("NSE TATA Stock Price Prediction", 
                               className="text-center mt-4 mb-3",
                               style={'color': '#34495e'}),
                        html.P("LSTM Neural Network predictions vs Actual closing prices",
                              className="text-center text-muted mb-4")
                    ])
                ]),
                
                # Date range selector for TATA stock
                dbc.Row([
                    dbc.Col([
                        html.Label("Select Date Range:", style={'fontWeight': 'bold'}),
                        dcc.DatePickerRange(
                            id='tata-date-range',
                            start_date=tata_df['Date'].min() if tata_df is not None else None,
                            end_date=tata_df['Date'].max() if tata_df is not None else None,
                            display_format='YYYY-MM-DD',
                            className="mb-3"
                        )
                    ], width=12)
                ]),
                
                # Actual vs Predicted Price Chart
                dbc.Row([
                    dbc.Col([
                        dcc.Graph(id='tata-prediction-chart')
                    ], width=12)
                ]),
                
                # Statistics Cards
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H5("Latest Actual Price", className="text-muted"),
                                html.H3(id='latest-actual-price', style={'color': '#3498db'})
                            ])
                        ], className="shadow-sm")
                    ], width=3),
                    
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H5("Latest Predicted Price", className="text-muted"),
                                html.H3(id='latest-predicted-price', style={'color': '#e74c3c'})
                            ])
                        ], className="shadow-sm")
                    ], width=3),
                    
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H5("Prediction Error (MAE)", className="text-muted"),
                                html.H3(id='prediction-error', style={'color': '#9b59b6'})
                            ])
                        ], className="shadow-sm")
                    ], width=3),
                    
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H5("Model Accuracy", className="text-muted"),
                                html.H3(id='model-accuracy', style={'color': '#27ae60'})
                            ])
                        ], className="shadow-sm")
                    ], width=3),
                ], className="mt-4 mb-4")
                
            ], fluid=True)
        ], label="📊 NSE TATA Stock Prediction", tab_id="tab-1"),
        
        # Tab 2: Multi-Stock Market Analysis
        dbc.Tab([
            dbc.Container([
                dbc.Row([
                    dbc.Col([
                        html.H3("Multi-Stock Market Analysis", 
                               className="text-center mt-4 mb-3",
                               style={'color': '#34495e'}),
                        html.P("Compare and analyze multiple stocks: AAPL, TSLA, FB, MSFT",
                              className="text-center text-muted mb-4")
                    ])
                ]),
                
                # Stock selector and date range
                dbc.Row([
                    dbc.Col([
                        html.Label("Select Stocks:", style={'fontWeight': 'bold'}),
                        dcc.Dropdown(
                            id='stock-selector',
                            options=[
                                {'label': '🍎 Apple (AAPL)', 'value': 'AAPL'},
                                {'label': '🚗 Tesla (TSLA)', 'value': 'TSLA'},
                                {'label': '📘 Facebook (FB)', 'value': 'FB'},
                                {'label': '💻 Microsoft (MSFT)', 'value': 'MSFT'}
                            ],
                            value=['AAPL', 'TSLA'],
                            multi=True,
                            className="mb-3"
                        )
                    ], width=6),
                    
                    dbc.Col([
                        html.Label("Select Date Range:", style={'fontWeight': 'bold'}),
                        dcc.DatePickerRange(
                            id='multi-stock-date-range',
                            start_date=multi_stock_df['Date'].min() if multi_stock_df is not None else None,
                            end_date=multi_stock_df['Date'].max() if multi_stock_df is not None else None,
                            display_format='YYYY-MM-DD',
                            className="mb-3"
                        )
                    ], width=6)
                ]),
                
                # High vs Low Price Chart
                dbc.Row([
                    dbc.Col([
                        html.H5("High vs Low Prices Over Time", 
                               style={'fontWeight': 'bold', 'color': '#2c3e50'}),
                        dcc.Graph(id='high-low-chart')
                    ], width=12)
                ], className="mb-4"),
                
                # Trading Volume Chart
                dbc.Row([
                    dbc.Col([
                        html.H5("Trading Volume Analysis", 
                               style={'fontWeight': 'bold', 'color': '#2c3e50'}),
                        dcc.Graph(id='volume-chart')
                    ], width=12)
                ], className="mb-4"),
                
                # Closing Price Comparison
                dbc.Row([
                    dbc.Col([
                        html.H5("Closing Price Comparison", 
                               style={'fontWeight': 'bold', 'color': '#2c3e50'}),
                        dcc.Graph(id='closing-price-chart')
                    ], width=12)
                ], className="mb-4")
                
            ], fluid=True)
        ], label="📈 Multi-Stock Market Analysis", tab_id="tab-2"),
        
        # Tab 3: Future Price Prediction
        dbc.Tab([
            dbc.Container([
                dbc.Row([
                    dbc.Col([
                        html.H3("Future Stock Price Prediction", 
                               className="text-center mt-4 mb-3",
                               style={'color': '#34495e'}),
                        html.P("Predict future NSE TATA stock prices using the trained LSTM model",
                              className="text-center text-muted mb-4")
                    ])
                ]),
                
                # Controls
                dbc.Row([
                    dbc.Col([
                        html.Label("Days to Predict Ahead:", style={'fontWeight': 'bold'}),
                        dcc.Slider(
                            id='days-slider',
                            min=7,
                            max=90,
                            step=1,
                            value=30,
                            marks={
                                7: '7 days',
                                30: '30 days',
                                60: '60 days',
                                90: '90 days'
                            },
                            tooltip={"placement": "bottom", "always_visible": True}
                        )
                    ], width=8),
                    
                    dbc.Col([
                        html.Br(),
                        dbc.Button("Generate Predictions", 
                                  id='predict-button', 
                                  color="primary",
                                  size="lg",
                                  style={'width': '100%'})
                    ], width=4)
                ], className="mb-4 mt-3"),
                
                # Future prediction chart
                dbc.Row([
                    dbc.Col([
                        dcc.Graph(id='future-prediction-chart')
                    ], width=12)
                ], className="mb-4"),
                
                # Future prediction statistics
                dbc.Row([
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H5("Current Price", className="text-muted"),
                                html.H3(id='current-price', style={'color': '#3498db'})
                            ])
                        ], className="shadow-sm")
                    ], width=3),
                    
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H5("Predicted Price", className="text-muted"),
                                html.H3(id='future-price', style={'color': '#e74c3c'})
                            ])
                        ], className="shadow-sm")
                    ], width=3),
                    
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H5("Expected Change", className="text-muted"),
                                html.H3(id='price-change', style={'color': '#9b59b6'})
                            ])
                        ], className="shadow-sm")
                    ], width=3),
                    
                    dbc.Col([
                        dbc.Card([
                            dbc.CardBody([
                                html.H5("Change %", className="text-muted"),
                                html.H3(id='price-change-percent', style={'color': '#27ae60'})
                            ])
                        ], className="shadow-sm")
                    ], width=3),
                ], className="mb-4"),
                
                # Disclaimer
                dbc.Row([
                    dbc.Col([
                        dbc.Alert([
                            html.H5("⚠️ Disclaimer", className="alert-heading"),
                            html.P(
                                "These predictions are based on historical patterns and should NOT be used "
                                "as the sole basis for investment decisions. Stock markets are influenced by "
                                "many unpredictable factors including economic events, company news, and market sentiment.",
                                className="mb-0"
                            )
                        ], color="warning")
                    ], width=12)
                ])
                
            ], fluid=True)
        ], label="🔮 Future Price Prediction", tab_id="tab-3")

        
    ], id="tabs", active_tab="tab-1")
    
], fluid=True, style={'backgroundColor': '#f8f9fa'})

# Callbacks

# Tab 1: TATA Stock Prediction Updates
@app.callback(
    [Output('tata-prediction-chart', 'figure'),
     Output('latest-actual-price', 'children'),
     Output('latest-predicted-price', 'children'),
     Output('prediction-error', 'children'),
     Output('model-accuracy', 'children')],
    [Input('tata-date-range', 'start_date'),
     Input('tata-date-range', 'end_date')]
)
def update_tata_prediction(start_date, end_date):
    """Update TATA stock prediction chart and statistics"""
    
    if tata_df is None:
        empty_fig = go.Figure()
        empty_fig.add_annotation(
            text="NSE-TATA.csv not found. Please add the dataset.",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="red")
        )
        return empty_fig, "N/A", "N/A", "N/A", "N/A"
    
    # Filter data by date range
    mask = (tata_df['Date'] >= start_date) & (tata_df['Date'] <= end_date)
    filtered_df = tata_df[mask].copy()
    
    if len(filtered_df) < SEQUENCE_LENGTH:
        empty_fig = go.Figure()
        empty_fig.add_annotation(
            text="Not enough data points for prediction. Please select a larger date range.",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="orange")
        )
        return empty_fig, "N/A", "N/A", "N/A", "N/A"
    
    # Generate predictions
    predictions = generate_lstm_predictions(filtered_df)
    
    if predictions is None:
        empty_fig = go.Figure()
        empty_fig.add_annotation(
            text="Model not loaded. Please train the model first using train_lstm_model.py",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="red")
        )
        return empty_fig, "N/A", "N/A", "N/A", "N/A"
    
    # Prepare data for plotting
    plot_df = filtered_df.iloc[SEQUENCE_LENGTH:].copy()
    plot_df['Predicted'] = predictions
    
    # Create figure
    fig = go.Figure()
    
    # Actual prices
    fig.add_trace(go.Scatter(
        x=plot_df['Date'],
        y=plot_df['Close'],
        mode='lines',
        name='Actual Price',
        line=dict(color='#3498db', width=2)
    ))
    
    # Predicted prices
    fig.add_trace(go.Scatter(
        x=plot_df['Date'],
        y=plot_df['Predicted'],
        mode='lines',
        name='Predicted Price',
        line=dict(color='#e74c3c', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title='NSE TATA: Actual vs Predicted Closing Prices',
        xaxis_title='Date',
        yaxis_title='Price (INR)',
        hovermode='x unified',
        template='plotly_white',
        height=500
    )
    
    # Calculate statistics
    latest_actual = plot_df['Close'].iloc[-1]
    latest_predicted = plot_df['Predicted'].iloc[-1]
    mae = np.mean(np.abs(plot_df['Close'] - plot_df['Predicted']))
    mape = np.mean(np.abs((plot_df['Close'] - plot_df['Predicted']) / plot_df['Close'])) * 100
    accuracy = max(0, 100 - mape)
    
    return (
        fig,
        f"₹{latest_actual:.2f}",
        f"₹{latest_predicted:.2f}",
        f"₹{mae:.2f}",
        f"{accuracy:.2f}%"
    )

# Tab 2: Multi-Stock Analysis Updates
@app.callback(
    Output('high-low-chart', 'figure'),
    [Input('stock-selector', 'value'),
     Input('multi-stock-date-range', 'start_date'),
     Input('multi-stock-date-range', 'end_date')]
)
def update_high_low_chart(selected_stocks, start_date, end_date):
    """Update high vs low price chart"""
    
    if multi_stock_df is None or not selected_stocks:
        empty_fig = go.Figure()
        empty_fig.add_annotation(
            text="Please select stocks and ensure stock_data.csv is available.",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=14)
        )
        return empty_fig
    
    # Filter data
    mask = (multi_stock_df['Date'] >= start_date) & (multi_stock_df['Date'] <= end_date)
    filtered_df = multi_stock_df[mask]
    
    fig = go.Figure()
    
    colors = {'AAPL': '#A2AAAD', 'TSLA': '#E31937', 'FB': '#4267B2', 'MSFT': '#00A4EF'}
    
    for stock in selected_stocks:
        stock_data = filtered_df[filtered_df['Stock'] == stock]
        
        # High prices
        fig.add_trace(go.Scatter(
            x=stock_data['Date'],
            y=stock_data['High'],
            mode='lines',
            name=f'{stock} High',
            line=dict(color=colors.get(stock, '#000000'), width=2)
        ))
        
        # Low prices
        fig.add_trace(go.Scatter(
            x=stock_data['Date'],
            y=stock_data['Low'],
            mode='lines',
            name=f'{stock} Low',
            line=dict(color=colors.get(stock, '#000000'), width=2, dash='dot')
        ))
    
    fig.update_layout(
        xaxis_title='Date',
        yaxis_title='Price (USD)',
        hovermode='x unified',
        template='plotly_white',
        height=400
    )
    
    return fig

@app.callback(
    Output('volume-chart', 'figure'),
    [Input('stock-selector', 'value'),
     Input('multi-stock-date-range', 'start_date'),
     Input('multi-stock-date-range', 'end_date')]
)
def update_volume_chart(selected_stocks, start_date, end_date):
    """Update trading volume chart"""
    
    if multi_stock_df is None or not selected_stocks:
        return go.Figure()
    
    # Filter data
    mask = (multi_stock_df['Date'] >= start_date) & (multi_stock_df['Date'] <= end_date)
    filtered_df = multi_stock_df[mask]
    
    fig = go.Figure()
    
    colors = {'AAPL': '#A2AAAD', 'TSLA': '#E31937', 'FB': '#4267B2', 'MSFT': '#00A4EF'}
    
    for stock in selected_stocks:
        stock_data = filtered_df[filtered_df['Stock'] == stock]
        
        fig.add_trace(go.Bar(
            x=stock_data['Date'],
            y=stock_data['Volume'],
            name=stock,
            marker_color=colors.get(stock, '#000000')
        ))
    
    fig.update_layout(
        xaxis_title='Date',
        yaxis_title='Trading Volume',
        hovermode='x unified',
        barmode='group',
        template='plotly_white',
        height=400
    )
    
    return fig

@app.callback(
    Output('closing-price-chart', 'figure'),
    [Input('stock-selector', 'value'),
     Input('multi-stock-date-range', 'start_date'),
     Input('multi-stock-date-range', 'end_date')]
)
def update_closing_price_chart(selected_stocks, start_date, end_date):
    """Update closing price comparison chart"""
    
    if multi_stock_df is None or not selected_stocks:
        return go.Figure()
    
    # Filter data
    mask = (multi_stock_df['Date'] >= start_date) & (multi_stock_df['Date'] <= end_date)
    filtered_df = multi_stock_df[mask]
    
    fig = go.Figure()
    
    colors = {'AAPL': '#A2AAAD', 'TSLA': '#E31937', 'FB': '#4267B2', 'MSFT': '#00A4EF'}
    
    for stock in selected_stocks:
        stock_data = filtered_df[filtered_df['Stock'] == stock]
        
        fig.add_trace(go.Scatter(
            x=stock_data['Date'],
            y=stock_data['Close'],
            mode='lines+markers',
            name=stock,
            line=dict(color=colors.get(stock, '#000000'), width=2),
            marker=dict(size=4)
        ))
    
    fig.update_layout(
        xaxis_title='Date',
        yaxis_title='Closing Price (USD)',
        hovermode='x unified',
        template='plotly_white',
        height=400
    )
    
    return fig

# Tab 3: Future Prediction Updates
@app.callback(
    [Output('future-prediction-chart', 'figure'),
     Output('current-price', 'children'),
     Output('future-price', 'children'),
     Output('price-change', 'children'),
     Output('price-change-percent', 'children')],
    [Input('predict-button', 'n_clicks')],
    [State('days-slider', 'value')]
)
def update_future_prediction(n_clicks, days_ahead):
    """Update future prediction chart and statistics"""
    
    if tata_df is None:
        empty_fig = go.Figure()
        empty_fig.add_annotation(
            text="NSE-TATA dataset not found. Please add the dataset.",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="red")
        )
        return empty_fig, "N/A", "N/A", "N/A", "N/A"
    
    if lstm_model is None or scaler is None:
        empty_fig = go.Figure()
        empty_fig.add_annotation(
            text="Model not loaded. Please train the model first.",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="red")
        )
        return empty_fig, "N/A", "N/A", "N/A", "N/A"
    
    # Generate future predictions
    future_df = predict_future_prices(tata_df, days_ahead=days_ahead)
    
    if future_df is None:
        empty_fig = go.Figure()
        empty_fig.add_annotation(
            text="Error generating predictions. Please check your data.",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="red")
        )
        return empty_fig, "N/A", "N/A", "N/A", "N/A"
    
    # Get recent historical data for context (last 90 days)
    recent_historical = tata_df.tail(90).copy()
    
    # Create figure
    fig = go.Figure()
    
    # Historical prices
    fig.add_trace(go.Scatter(
        x=recent_historical['Date'],
        y=recent_historical['Close'],
        mode='lines',
        name='Historical Prices',
        line=dict(color='#2E86C1', width=2.5),
        hovertemplate='<b>Date:</b> %{x}<br><b>Price:</b> ₹%{y:.2f}<extra></extra>'
    ))
    
    # Future predictions
    fig.add_trace(go.Scatter(
        x=future_df['Date'],
        y=future_df['Predicted_Close'],
        mode='lines+markers',
        name='Future Predictions',
        line=dict(color='#E74C3C', width=2.5, dash='dash'),
        marker=dict(size=6, symbol='diamond'),
        hovertemplate='<b>Date:</b> %{x}<br><b>Predicted:</b> ₹%{y:.2f}<extra></extra>'
    ))
    
    # Add vertical line at prediction start
    fig.add_vline(
        x=recent_historical['Date'].iloc[-1].timestamp() * 1000,
        line_dash="dot",
        line_color="green",
        annotation_text="Prediction Starts",
        annotation_position="top"
    )
    
    # Add shaded area for prediction zone
    fig.add_vrect(
        x0=recent_historical['Date'].iloc[-1],
        x1=future_df['Date'].iloc[-1],
        fillcolor="rgba(231, 76, 60, 0.1)",
        layer="below",
        line_width=0,
    )
    
    fig.update_layout(
        title=f'NSE TATA: Historical Data & {days_ahead}-Day Future Prediction',
        xaxis_title='Date',
        yaxis_title='Price (₹)',
        hovermode='x unified',
        template='plotly_white',
        height=500,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01
        )
    )
    
    # Calculate statistics
    current_price = tata_df['Close'].iloc[-1]
    predicted_price = future_df['Predicted_Close'].iloc[-1]
    price_change = predicted_price - current_price
    price_change_pct = (price_change / current_price) * 100
    
    # Format price change with color
    change_symbol = '+' if price_change >= 0 else ''
    
    return (
        fig,
        f"₹{current_price:.2f}",
        f"₹{predicted_price:.2f}",
        f"{change_symbol}₹{price_change:.2f}",
        f"{change_symbol}{price_change_pct:.2f}%"
    )


# Run the app
if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 Starting Stock Price Analysis Dashboard")
    print("="*60)
    print("📊 Dashboard URL: http://127.0.0.1:8050/")
    print("="*60 + "\n")
    app.run_server(debug=True, port=8050)
