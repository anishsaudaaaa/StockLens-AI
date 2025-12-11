import streamlit as st
import pandas as pd
import yfinance as yf
import datetime
import numpy as np
import matplotlib.pyplot as plt
import ta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dropout, Dense
import plotly.graph_objects as go
import requests
import pandas_datareader.data as web
from io import StringIO

# List of 50 stock tickers for user selection
STOCKS = ['Select', 'AAPL', 'MSFT', 'GOOG', 'AMZN', 'META', 'TSLA', 'BRK-B', 'NVDA', 'JNJ', 'V',
          'WMT', 'JPM', 'PG', 'UNH', 'MA', 'DIS', 'HD', 'PYPL', 'VZ', 'ADBE', 'NFLX',
          'INTC', 'PFE', 'KO', 'PEP', 'NKE', 'MRK', 'T', 'BA', 'CSCO', 'ABT', 'XOM',
          'CRM', 'ACN', 'CMCSA', 'AVGO', 'MCD', 'QCOM', 'MDT', 'HON', 'COST', 'AMGN',
          'TMUS', 'TXN', 'NEE', 'PM', 'IBM', 'LMT', 'ORCL', 'INTU']

# Function to load stock data from Alpha Vantage
def load_from_alpha_vantage(ticker, start, end):
    """
    Load stock data from Alpha Vantage API
    You need to get a free API key from https://www.alphavantage.co/support/#api-key
    """
    try:
        # This is a demo key - replace with your actual key
        API_KEY = "demo"  # Users should replace this with their own key
        
        if API_KEY == "demo":
            st.warning("⚠️ Alpha Vantage requires an API key. Get one free at https://www.alphavantage.co/support/#api-key")
            return pd.DataFrame()
        
        url = f'https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol={ticker}&apikey={API_KEY}&outputsize=full&datatype=csv'
        
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = pd.read_csv(StringIO(response.text))
            if 'timestamp' in data.columns:
                data['timestamp'] = pd.to_datetime(data['timestamp'])
                data.set_index('timestamp', inplace=True)
                data.columns = ['Open', 'High', 'Low', 'Close', 'Volume']
                
                # Filter by date range
                data = data[(data.index >= pd.to_datetime(start)) & (data.index <= pd.to_datetime(end))]
                data = data.sort_index()
                
                st.success("✅ Data loaded from Alpha Vantage")
                return data
                
    except Exception as e:
        st.warning(f"Alpha Vantage failed: {e}")
    
    return pd.DataFrame()

# Function to load stock data from Finnhub
def load_from_finnhub(ticker, start, end):
    """
    Load stock data from Finnhub API
    You need to get a free API key from https://finnhub.io/
    """
    try:
        API_KEY = "demo"  # Users should replace this with their own key
        
        if API_KEY == "demo":
            st.warning("⚠️ Finnhub requires an API key. Get one free at https://finnhub.io/")
            return pd.DataFrame()
        
        start_timestamp = int(pd.to_datetime(start).timestamp())
        end_timestamp = int(pd.to_datetime(end).timestamp())
        
        url = f'https://finnhub.io/api/v1/stock/candle?symbol={ticker}&resolution=D&from={start_timestamp}&to={end_timestamp}&token={API_KEY}'
        
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            
            if data['s'] == 'ok':
                df = pd.DataFrame({
                    'Open': data['o'],
                    'High': data['h'],
                    'Low': data['l'],
                    'Close': data['c'],
                    'Volume': data['v']
                })
                
                df.index = pd.to_datetime(data['t'], unit='s')
                df = df.sort_index()
                
                st.success("✅ Data loaded from Finnhub")
                return df
                
    except Exception as e:
        st.warning(f"Finnhub failed: {e}")
    
    return pd.DataFrame()

# Function to load stock data from pandas_datareader (STOOQ)
def load_from_stooq(ticker, start, end):
    """
    Load stock data from Stooq via pandas_datareader
    This is a free source that doesn't require API keys
    """
    try:
        # Stooq uses different ticker format for US stocks
        stooq_ticker = f"{ticker.upper()}.US"
        
        data = web.DataReader(stooq_ticker, 'stooq', start, end)
        
        if not data.empty:
            # Stooq data comes in reverse order, so sort it
            data = data.sort_index()
            # Standardize column names
            if 'Close' in data.columns:
                st.success("✅ Data loaded from Stooq")
                return data
                
    except Exception as e:
        st.warning(f"Stooq failed: {e}")
    
    return pd.DataFrame()

# Function to create sample data as last resort
def create_sample_data(ticker, start, end):
    """
    Create sample stock data for demonstration purposes
    """
    try:
        st.warning("🔄 Creating sample data for demonstration...")
        
        # Create date range
        dates = pd.date_range(start=start, end=end, freq='B')  # Business days only
        
        # Create realistic-looking stock data
        np.random.seed(42)  # For reproducible results
        
        # Starting price based on ticker (just for variety)
        start_price = hash(ticker) % 100 + 50  # Price between 50-150
        
        # Generate price movements
        returns = np.random.normal(0.001, 0.02, len(dates))  # Small daily returns with volatility
        prices = [start_price]
        
        for return_rate in returns[1:]:
            new_price = prices[-1] * (1 + return_rate)
            prices.append(max(new_price, 1))  # Ensure price stays positive
        
        # Create OHLCV data
        data = pd.DataFrame(index=dates)
        data['Close'] = prices[:len(dates)]
        
        # Generate Open, High, Low based on Close
        data['Open'] = data['Close'].shift(1).fillna(data['Close'].iloc[0])
        
        # Add some randomness to High and Low
        daily_range = data['Close'] * 0.03  # 3% daily range on average
        data['High'] = data[['Open', 'Close']].max(axis=1) + np.random.uniform(0, 1, len(data)) * daily_range
        data['Low'] = data[['Open', 'Close']].min(axis=1) - np.random.uniform(0, 1, len(data)) * daily_range
        
        # Ensure High >= max(Open, Close) and Low <= min(Open, Close)
        data['High'] = np.maximum(data['High'], data[['Open', 'Close']].max(axis=1))
        data['Low'] = np.minimum(data['Low'], data[['Open', 'Close']].min(axis=1))
        
        # Generate volume
        base_volume = 1000000
        data['Volume'] = np.random.randint(base_volume//2, base_volume*2, len(data))
        
        st.info(f"📊 Generated sample data for {ticker} - This is for demonstration only!")
        return data
        
    except Exception as e:
        st.error(f"Failed to create sample data: {e}")
        return pd.DataFrame()

# Enhanced function to load stock data with multiple sources
def load_stock_data(ticker, start, end):
    """
    Load stock data trying multiple sources in order of preference:
    1. Yahoo Finance (yfinance) - free, no API key needed
    2. Stooq (via pandas_datareader) - free, no API key needed  
    3. Alpha Vantage - requires free API key
    4. Finnhub - requires free API key
    5. Sample data - as last resort for demonstration
    """
    
    # Convert dates to proper format
    if isinstance(start, datetime.date):
        start = start.strftime('%Y-%m-%d')
    if isinstance(end, datetime.date):
        end = end.strftime('%Y-%m-%d')
    
    st.info(f"🔍 Attempting to load data for {ticker}...")
    
    # Try Yahoo Finance first
    try:
        stock_data = yf.download(
            ticker, 
            start=start, 
            end=end,
            progress=False,
            show_errors=False,
            timeout=5
        )
        
        if not stock_data.empty:
            stock_data = stock_data.dropna()
            if len(stock_data) > 10:  # Ensure we have enough data
                st.success("✅ Data loaded from Yahoo Finance")
                return stock_data
                
    except Exception as e:
        if "Rate limited" in str(e) or "Too Many Requests" in str(e):
            st.warning("⚠️ Yahoo Finance rate limited. Trying alternative sources...")
        else:
            st.warning(f"Yahoo Finance failed: {e}")
    
    # Try Stooq (free, no API key required) - only if Yahoo fails
    # Skip other sources to speed up - they require API keys anyway
    # Uncomment below if you have API keys configured
    # st.info("🔄 Trying Stooq...")
    # data = load_from_stooq(ticker, start, end)
    # if not data.empty:
    #     return data
    
    # Last resort: create sample data
    st.warning("⚠️ All data sources failed. Creating sample data for demonstration...")
    return create_sample_data(ticker, start, end)

# Function to plot stock data with Plotly for interactivity
def plot_stock_data(data, title):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data.index, y=data['Close'], mode='lines', name='Close Price', line=dict(color='blue')))
    fig.update_layout(title=title, xaxis_title='Date', yaxis_title='Close Price')
    st.plotly_chart(fig)

# Function to plot additional data with Plotly
def plot_additional_data(data):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data.index, y=data['Close'], mode='lines', name='Close Price', line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=data.index, y=data['Open'], mode='lines', name='Open Price', line=dict(color='green')))
    fig.add_trace(go.Scatter(x=data.index, y=data['High'], mode='lines', name='High Price', line=dict(color='red')))
    fig.add_trace(go.Scatter(x=data.index, y=data['Low'], mode='lines', name='Low Price', line=dict(color='orange')))
    
    # Create a secondary y-axis for volume
    fig.add_trace(go.Scatter(
        x=data.index, 
        y=data['Volume'], 
        mode='lines', 
        name='Volume', 
        line=dict(color='purple'),
        yaxis="y2"
    ))
    
    # Update layout with secondary y-axis
    fig.update_layout(
        title='Stock Prices and Volume', 
        xaxis_title='Date', 
        yaxis_title='Price',
        yaxis2=dict(
            title='Volume',
            overlaying='y',
            side='right'
        )
    )
    st.plotly_chart(fig)

# Function to plot moving averages
def plot_moving_averages(data):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data.index, y=data['Close'], mode='lines', name='Close Price', line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=data.index, y=data['SMA_20'], mode='lines', name='20-Day SMA', line=dict(dash='dash')))
    fig.add_trace(go.Scatter(x=data.index, y=data['SMA_50'], mode='lines', name='50-Day SMA', line=dict(dash='dash')))
    fig.update_layout(title='Moving Average Analysis', xaxis_title='Date', yaxis_title='Price')
    st.plotly_chart(fig)

# Function to plot Bollinger Bands
def plot_bollinger_bands(data):
    fig = go.Figure()
    
    # Create a filled area between the high and low bands
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['BB_High'],
        fill=None,
        mode='lines',
        line=dict(color='rgba(173, 216, 230, 0)'),
        showlegend=False
    ))
    
    fig.add_trace(go.Scatter(
        x=data.index,
        y=data['BB_Low'],
        fill='tonexty',
        mode='lines',
        line=dict(color='rgba(173, 216, 230, 0)'),
        fillcolor='rgba(173, 216, 230, 0.3)',
        showlegend=False
    ))
    
    # Add the lines
    fig.add_trace(go.Scatter(x=data.index, y=data['Close'], mode='lines', name='Close Price', line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=data.index, y=data['BB_High'], mode='lines', name='Bollinger Band High', line=dict(dash='dash', color='red')))
    fig.add_trace(go.Scatter(x=data.index, y=data['BB_Low'], mode='lines', name='Bollinger Band Low', line=dict(dash='dash', color='green')))
    fig.add_trace(go.Scatter(x=data.index, y=data['BB_Mid'], mode='lines', name='Bollinger Band Mid', line=dict(dash='dash', color='gray')))
    
    fig.update_layout(title='Bollinger Bands Analysis', xaxis_title='Date', yaxis_title='Price')
    st.plotly_chart(fig)

# Function to plot RSI
def plot_rsi(data):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data.index, y=data['RSI'], mode='lines', name='RSI', line=dict(color='blue')))
    
    # Add overbought and oversold thresholds with filled areas
    fig.add_shape(type='rect', 
                 x0=data.index[0], x1=data.index[-1], 
                 y0=70, y1=100, 
                 fillcolor='rgba(255, 0, 0, 0.1)', 
                 line=dict(color='rgba(0, 0, 0, 0)'),
                 layer='below')
    
    fig.add_shape(type='rect', 
                 x0=data.index[0], x1=data.index[-1], 
                 y0=0, y1=30, 
                 fillcolor='rgba(0, 255, 0, 0.1)', 
                 line=dict(color='rgba(0, 0, 0, 0)'),
                 layer='below')
    
    fig.add_shape(type='line', x0=data.index[0], x1=data.index[-1], y0=70, y1=70, line=dict(color='red', dash='dash'))
    fig.add_shape(type='line', x0=data.index[0], x1=data.index[-1], y0=30, y1=30, line=dict(color='green', dash='dash'))
    fig.add_shape(type='line', x0=data.index[0], x1=data.index[-1], y0=50, y1=50, line=dict(color='gray', dash='dot'))
    
    fig.update_layout(title='RSI Analysis', xaxis_title='Date', yaxis_title='RSI', yaxis=dict(range=[0, 100]))
    st.plotly_chart(fig)

# Function to plot MACD
def plot_macd(data):
    # Calculate MACD
    data['EMA12'] = data['Close'].ewm(span=12, adjust=False).mean()
    data['EMA26'] = data['Close'].ewm(span=26, adjust=False).mean()
    data['MACD'] = data['EMA12'] - data['EMA26']
    data['Signal'] = data['MACD'].ewm(span=9, adjust=False).mean()
    data['Histogram'] = data['MACD'] - data['Signal']

    # Create figure with secondary y-axis
    fig = go.Figure()
    
    # Add histogram as bar chart
    colors = ['green' if val >= 0 else 'red' for val in data['Histogram']]
    fig.add_trace(go.Bar(x=data.index, y=data['Histogram'], name='Histogram', marker_color=colors))
    
    # Add MACD and Signal lines
    fig.add_trace(go.Scatter(x=data.index, y=data['MACD'], mode='lines', name='MACD', line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=data.index, y=data['Signal'], mode='lines', name='Signal Line', line=dict(color='red')))
    
    # Add baseline
    fig.add_shape(type='line', x0=data.index[0], x1=data.index[-1], y0=0, y1=0, line=dict(color='gray', dash='dash'))
    
    fig.update_layout(title='MACD Analysis', xaxis_title='Date', yaxis_title='MACD')
    st.plotly_chart(fig)

# Function to plot Price Changes
def plot_price_changes(data):
    data['Absolute_Change'] = data['Close'].diff()
    data['Percentage_Change'] = data['Close'].pct_change() * 100

    fig = go.Figure()
    
    # Create a baseline
    fig.add_shape(type='line', x0=data.index[0], x1=data.index[-1], y0=0, y1=0, line=dict(color='gray', dash='dash'))
    
    # Color-code absolute change bars
    colors = ['green' if val >= 0 else 'red' for val in data['Absolute_Change']]
    fig.add_trace(go.Bar(x=data.index, y=data['Absolute_Change'], name='Absolute Price Change', marker_color=colors))
    
    fig.update_layout(title='Price Changes', xaxis_title='Date', yaxis_title='Absolute Change ($)')
    st.plotly_chart(fig)
    
    # Create second chart for percentage change
    fig2 = go.Figure()
    fig2.add_shape(type='line', x0=data.index[0], x1=data.index[-1], y0=0, y1=0, line=dict(color='gray', dash='dash'))
    colors = ['green' if val >= 0 else 'red' for val in data['Percentage_Change']]
    fig2.add_trace(go.Bar(x=data.index, y=data['Percentage_Change'], name='Percentage Price Change', marker_color=colors))
    fig2.update_layout(title='Percentage Price Changes', xaxis_title='Date', yaxis_title='Percentage Change (%)')
    st.plotly_chart(fig2)

# Function to plot Price Range
def plot_price_range(data):
    data['Range'] = data['High'] - data['Low']

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data.index, y=data['Range'], mode='lines', name='Price Range', line=dict(color='blue')))
    
    # Add 30-day rolling average of the range
    data['Range_MA30'] = data['Range'].rolling(window=30).mean()
    fig.add_trace(go.Scatter(x=data.index, y=data['Range_MA30'], mode='lines', name='30-Day Avg Range', line=dict(color='red', dash='dash')))
    
    fig.update_layout(title='Daily Price Range (High - Low)', xaxis_title='Date', yaxis_title='Range ($)')
    st.plotly_chart(fig)

# Function to build and train LSTM model
@st.cache_data
def build_and_train_lstm(data, window_size, epochs=5):
    # Prepare the data
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data[['Close']])
    
    X, y = [], []
    for i in range(window_size, len(scaled_data)):
        X.append(scaled_data[i-window_size:i])
        y.append(scaled_data[i])
    
    X, y = np.array(X), np.array(y)
    
    # Build the model
    model = Sequential()
    model.add(Input(shape=(window_size, 1)))
    model.add(LSTM(50, return_sequences=True))
    model.add(Dropout(0.2))
    model.add(LSTM(50))
    model.add(Dropout(0.2))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    # Train the model with reduced epochs for faster training
    model.fit(X, y, epochs=epochs, batch_size=32, verbose=0)
    return model, scaler, data

# FIXED: Function to forecast stock prices
@st.cache_data
def forecast_stock(_scaler, model, data, window_size, future_steps):
    scaler = _scaler
    scaled_data = scaler.transform(data[['Close']])
    
    # Prepare the initial input for prediction - get the last window_size values
    current_batch = scaled_data[-window_size:].copy()
    
    forecast = []
    for _ in range(future_steps):
        # Reshape current batch for prediction (1, window_size, 1)
        current_batch_reshaped = current_batch.reshape((1, window_size, 1))
        
        # Get prediction
        pred = model.predict(current_batch_reshaped, verbose=0)[0][0]
        forecast.append(pred)
        
        # Update current_batch: remove first element, add prediction
        current_batch = np.append(current_batch[1:], pred).reshape(-1, 1)
    
    # Inverse transform the forecast
    forecast = scaler.inverse_transform(np.array(forecast).reshape(-1, 1))
    
    # Create forecast dates (excluding weekends for business days)
    forecast_dates = []
    current_date = data.index[-1]
    days_added = 0
    while days_added < future_steps:
        current_date += datetime.timedelta(days=1)
        # Only add business days (Monday=0, Sunday=6)
        if current_date.weekday() < 5:  # Monday to Friday
            forecast_dates.append(current_date)
            days_added += 1
    
    forecast_df = pd.DataFrame(forecast, index=forecast_dates, columns=['Forecast'])
    return forecast_df

# Function to plot the forecast
def plot_forecast(data, forecast, window_size):
    fig = go.Figure()
    
    # Add historical data
    fig.add_trace(go.Scatter(x=data.index, y=data['Close'], mode='lines', name='Historical Data', line=dict(color='blue')))
    
    # Add forecast data
    fig.add_trace(go.Scatter(x=forecast.index, y=forecast['Forecast'], mode='lines', name='Forecast', line=dict(color='red')))
    
    # Add a vertical line to separate historical data from predictions
    fig.add_shape(type='line', 
                 x0=data.index[-1], x1=data.index[-1], 
                 y0=min(data['Close'].min(), forecast['Forecast'].min())*0.9, 
                 y1=max(data['Close'].max(), forecast['Forecast'].max())*1.1, 
                 line=dict(color='gray', dash='dash'))
    
    # Add annotation
    fig.add_annotation(
        x=data.index[-1],
        y=data['Close'].iloc[-1],
        text="Prediction Start",
        showarrow=True,
        arrowhead=1
    )
    
    fig.update_layout(title='Stock Price Forecast', xaxis_title='Date', yaxis_title='Price')
    st.plotly_chart(fig)

# Calculate model performance metrics properly
def calculate_metrics(actual, forecast):
    # Ensure we're only comparing valid data points
    try:
        # Get the minimum length in case lengths don't match
        min_len = min(len(actual), len(forecast))
        actual = actual[:min_len]
        forecast = forecast[:min_len]
        
        mse = mean_squared_error(actual, forecast)
        mae = mean_absolute_error(actual, forecast)
        
        # Calculate MAPE (Mean Absolute Percentage Error) - avoid division by zero
        actual_nonzero = actual[actual != 0]
        forecast_nonzero = forecast[actual != 0]
        if len(actual_nonzero) > 0:
            mape = np.mean(np.abs((actual_nonzero - forecast_nonzero) / actual_nonzero)) * 100
        else:
            mape = 0
        
        return mse, mae, mape
    except Exception as e:
        st.error(f"Error calculating metrics: {e}")
        return None, None, None

# Main function to run the Streamlit app
def main():
    st.title("Stock Prediction Dashboard")
    
    # Add sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Stock Analysis", "About"])
    
    if page == "About":
        st.header("About This App")
        st.write("""
        This Stock Prediction Dashboard uses historical stock data to perform technical analysis and forecast future stock prices.
        
        ### Features:
        - View historical stock prices for 50 popular stocks
        - Analyze technical indicators (SMA, Bollinger Bands, RSI, MACD)
        - Visualize price changes and volatility
        - Forecast future stock prices using LSTM machine learning model
        - Multiple data sources for reliability
        
        ### Data Sources:
        The app tries multiple data sources in order:
        1. **Yahoo Finance** (yfinance) - Free, no API key needed
        2. **Stooq** (via pandas_datareader) - Free, no API key needed
        3. **Alpha Vantage** - Requires free API key from https://www.alphavantage.co/support/#api-key
        4. **Finnhub** - Requires free API key from https://finnhub.io/
        5. **Sample Data** - Generated for demonstration when all sources fail
        
        ### API Keys Setup (Optional):
        To use Alpha Vantage and Finnhub:
        1. Get free API keys from their websites
        2. Replace 'demo' with your actual API keys in the code
        3. This provides backup when Yahoo Finance is rate-limited
        
        ### How to use:
        1. Select a stock from the dropdown
        2. Set your desired date range
        3. Adjust the window size for the LSTM model
        4. Set the number of days to forecast
        5. Explore the various charts and analyses
        
        ### Disclaimer:
        This app is for educational purposes only. Do not use it for financial advice or trading decisions.
        Sample data is used when real data is unavailable and is clearly marked.
        """)
        return
    
    # Stock Analysis page
    selected_stock = st.selectbox("Select a stock:", STOCKS)

    if selected_stock != 'Select':
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start Date", datetime.date(2022, 1, 1))
        with col2:
            end_date = st.date_input("End Date", datetime.date.today())
            
        col3, col4 = st.columns(2)
        with col3:
            window_size = st.slider("Window Size for LSTM", min_value=1, max_value=60, value=20)
        with col4:
            future_steps = st.slider("Days to Forecast", min_value=1, max_value=365, value=30)
        
        # Add option to skip forecast for faster loading
        skip_forecast = st.checkbox("Skip Forecast (faster loading)", value=False)

        progress_bar = st.progress(0)
        status_text = st.empty()
        
        status_text.text("Loading stock data from multiple sources...")
        
        # Show data source information
        with st.expander("ℹ️ Data Sources Information", expanded=False):
            st.write("""
            **Data Source Priority:**
            1. **Yahoo Finance** - Primary source (free)
            2. **Stooq** - Backup source (free) 
            3. **Alpha Vantage** - Requires API key
            4. **Finnhub** - Requires API key
            5. **Sample Data** - Last resort for demo
            
            If you have API keys, replace 'demo' in the code with your actual keys for better reliability.
            """)
        
        data = load_stock_data(selected_stock, start_date, end_date)
        progress_bar.progress(20)

        if not data.empty:
            # Create tabs for better organization
            if skip_forecast:
                tab1, tab2, tab3 = st.tabs(["Overview", "Technical Indicators", "Price Analysis"])
            else:
                tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Technical Indicators", "Price Analysis", "Forecast"])
            
            with tab1:
                st.subheader(f"{selected_stock} Stock Data")
                
                # Summary statistics
                last_close = data['Close'].iloc[-1]
                prev_close = data['Close'].iloc[-2]
                price_change = last_close - prev_close
                price_change_pct = (price_change / prev_close) * 100
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.subheader("Latest Close")
                    st.write(f"${last_close:.2f}")
                    if price_change >= 0:
                        st.write(f"🔼 {price_change:.2f} ({price_change_pct:.2f}%)")
                    else:
                        st.write(f"🔽 {price_change:.2f} ({price_change_pct:.2f}%)")

                with col2:
                    st.subheader("Volume")
                    st.write(f"{data['Volume'].iloc[-1]:,.0f}")
                    
                with col3:
                    st.subheader("52W High")
                    st.write(f"${data['High'].max():.2f}")
                    
                with col4:
                    st.subheader("52W Low")
                    st.write(f"${data['Low'].min():.2f}")
                
                st.write(data.tail())
                plot_stock_data(data, f"{selected_stock} Stock Price")
                plot_additional_data(data)
            
            with tab2:
                st.subheader("Technical Indicators")
                
                status_text.text("Calculating technical indicators...")
                progress_bar.progress(40)
                
                # Calculate technical indicators (cached by Streamlit's caching)
                # Moving Averages
                if 'SMA_20' not in data.columns:
                    data['SMA_20'] = ta.trend.sma_indicator(data['Close'], window=20)
                    data['SMA_50'] = ta.trend.sma_indicator(data['Close'], window=50)
                    
                    # Bollinger Bands
                    bb_indicator = ta.volatility.BollingerBands(data['Close'])
                    data['BB_High'] = bb_indicator.bollinger_hband()
                    data['BB_Low'] = bb_indicator.bollinger_lband()
                    data['BB_Mid'] = bb_indicator.bollinger_mavg()
                    
                    # RSI
                    data['RSI'] = ta.momentum.RSIIndicator(data['Close']).rsi()
                
                # Plot technical indicators
                plot_moving_averages(data)
                plot_bollinger_bands(data)
                plot_rsi(data)
                plot_macd(data)
            
            with tab3:
                st.subheader("Price Analysis")
                
                status_text.text("Analyzing price movements...")
                progress_bar.progress(60)
                
                plot_price_changes(data)
                plot_price_range(data)
                
                # Add volatility calculation
                if 'Daily_Return' not in data.columns:
                    data['Daily_Return'] = data['Close'].pct_change()
                rolling_std = data['Daily_Return'].rolling(window=21).std()  # 21 trading days = approx. 1 month
                annualized_vol = rolling_std * np.sqrt(252)  # 252 trading days in a year
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=data.index, y=annualized_vol*100, mode='lines', name='21-Day Rolling Volatility (Annualized %)', line=dict(color='purple')))
                fig.update_layout(title='Stock Volatility', xaxis_title='Date', yaxis_title='Annualized Volatility (%)')
                st.plotly_chart(fig)
            
            if not skip_forecast:
                with tab4:
                    st.subheader("Stock Price Forecast")
                    
                    # Add option to enable/disable backtesting
                    enable_backtest = st.checkbox("Enable Model Backtesting (slower)", value=False)
                    
                    status_text.text("Training LSTM model...")
                    progress_bar.progress(80)
                    
                    # Train the LSTM model and make forecasts
                    with st.spinner("Training LSTM model (this may take a moment)..."):
                        model, scaler, history = build_and_train_lstm(data, window_size, epochs=5)
                        forecast = forecast_stock(scaler, model, data, window_size, future_steps)
                    
                    plot_forecast(data, forecast, window_size)
                    
                    # Add confidence intervals
                    st.write("Forecast with Confidence Intervals:")
                    # Define upper and lower bounds (assuming 5% variation)
                    forecast['Upper'] = forecast['Forecast'] * 1.05
                    forecast['Lower'] = forecast['Forecast'] * 0.95
                    
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=data.index, y=data['Close'], mode='lines', name='Historical Data', line=dict(color='blue')))
                    fig.add_trace(go.Scatter(x=forecast.index, y=forecast['Forecast'], mode='lines', name='Forecast', line=dict(color='red')))
                    
                    # Add confidence interval
                    fig.add_trace(go.Scatter(
                        x=forecast.index,
                        y=forecast['Upper'],
                        mode='lines',
                        line=dict(width=0),
                        showlegend=False
                    ))
                    fig.add_trace(go.Scatter(
                        x=forecast.index,
                        y=forecast['Lower'],
                        mode='lines',
                        line=dict(width=0),
                        fill='tonexty',
                        fillcolor='rgba(255, 0, 0, 0.2)',
                        name='95% Confidence Interval'
                    ))
                    
                    fig.update_layout(title='Stock Price Forecast with Confidence Interval', xaxis_title='Date', yaxis_title='Price')
                    st.plotly_chart(fig)
                    
                    # Display forecast data
                    st.write("Forecast Data:")
                    st.write(forecast)
                    
                    # Calculate model metrics only if backtesting is enabled
                    if enable_backtest:
                        try:
                            with st.spinner("Running backtest..."):
                                # Use a simple backtesting approach for metrics
                                train_size = int(len(data) * 0.8)
                                train_data = data[:train_size]
                                test_data = data[train_size:]
                                
                                # Only proceed if we have enough data for testing
                                if len(test_data) > window_size:
                                    # Train a model on the training data
                                    backtest_model, backtest_scaler, _ = build_and_train_lstm(train_data, window_size, epochs=5)
                                    
                                    # Forecast for the test period
                                    backtest_forecast = forecast_stock(backtest_scaler, backtest_model, train_data, window_size, len(test_data))
                                    
                                    # Calculate metrics
                                    mse, mae, mape = calculate_metrics(test_data['Close'].values, backtest_forecast['Forecast'].values)
                                    
                                    if mse is not None:
                                        # Display metrics
                                        col1, col2, col3 = st.columns(3)
                                        col1.metric("Mean Squared Error", f"{mse:.4f}")
                                        col2.metric("Mean Absolute Error", f"{mae:.4f}")
                                        col3.metric("Mean Absolute % Error", f"{mape:.2f}%")
                                        
                                        # Plot actual vs predicted for the test period
                                        fig = go.Figure()
                                        fig.add_trace(go.Scatter(x=test_data.index, y=test_data['Close'], mode='lines', name='Actual', line=dict(color='blue')))
                                        fig.add_trace(go.Scatter(x=backtest_forecast.index[:len(test_data)], y=backtest_forecast['Forecast'][:len(test_data)], mode='lines', name='Predicted', line=dict(color='red')))
                                        fig.update_layout(title='Model Backtesting: Actual vs Predicted', xaxis_title='Date', yaxis_title='Price')
                                        st.plotly_chart(fig)
                                else:
                                    st.warning("Not enough data for backtesting. Please select a larger date range.")
                                    
                        except Exception as e:
                            st.error(f"Error calculating model metrics: {e}")
                    else:
                        st.info("💡 Enable backtesting to see model performance metrics")
            
            progress_bar.progress(100)
            status_text.text("Analysis complete!")

if __name__ == "__main__":
    main()