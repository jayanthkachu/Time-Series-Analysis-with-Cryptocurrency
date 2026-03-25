import datetime
import traceback

import streamlit as st
import yfinance as yf
import plotly.express as px
import pandas as pd
import numpy as np

st.set_page_config(page_title="Crypto Time-Series Project", layout="wide")

st.title("Crypto Time-Series Analysis + LSTM Forecast")
st.markdown("""A dashboard showing historical crypto prices, technical insights, and optional LSTM prediction""")

quick = st.sidebar.checkbox("Quick mode (3 months)", value=True)
if quick:
    start_date = datetime.date.today() - datetime.timedelta(days=90)
else:
    start_date = st.sidebar.date_input("Start date", datetime.date(2022, 1, 1))

end_date = st.sidebar.date_input("End date", datetime.date.today())

crypto = st.sidebar.selectbox("Select Crypto", ["BTC-USD", "ETH-USD", "BNB-USD", "SOL-USD"])

if start_date >= end_date:
    st.sidebar.error("Start date must be before end date")
    st.stop()

if start_date >= end_date:
    st.sidebar.error("Start date must be before end date")
    st.stop()

@st.cache_data(show_spinner=False)
def load_price_data(symbol, start, end):
    df = yf.download(symbol, start=start, end=end)
    if df.empty:
        raise ValueError("No data returned for selected range")

    if isinstance(df.columns, pd.MultiIndex):
        # yfinance returns MultiIndex columns when using multiple assets; flatten
        df.columns = df.columns.get_level_values(0)

    result = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    return result

try:
    data = load_price_data(crypto, start_date, end_date)
except Exception as exc:
    st.error(f"Failed to load data: {exc}")
    st.stop()

st.subheader("Historical price overview")

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Latest Close", f"{data['Close'][-1]:.2f}")
with c2:
    if len(data) > 7:
        st.metric("7d Change", f"{((data['Close'][-1] / data['Close'][-8] - 1) * 100):.2f}%")
    else:
        st.metric("7d Change", "N/A")
with c3:
    if len(data) > 30:
        st.metric("30d Volatility", f"{data['Close'].pct_change().rolling(30).std().iloc[-1]:.4f}")
    else:
        st.metric("30d Volatility", "N/A")
with c4:
    st.metric("Data Points", f"{len(data)}")

# Multi-tab UI for charts and data
tabs = st.tabs(["Price Chart", "OHLC Candles", "Depth/Trend"])

import plotly.graph_objects as go

with tabs[0]:
    fig = px.line(data, x=data.index, y="Close", title=f"{crypto} Closing Price")
    fig.update_layout(template='plotly_dark', xaxis_title="Date", yaxis_title="Price")
    st.plotly_chart(fig, use_container_width=True)

with tabs[1]:
    data['SMA_20'] = data['Close'].rolling(window=20).mean()
    data['SMA_50'] = data['Close'].rolling(window=50).mean()

    ohlc_fig = go.Figure(
        data=[
            go.Candlestick(
                x=data.index,
                open=data['Open'],
                high=data['High'],
                low=data['Low'],
                close=data['Close'],
                name='OHLC'
            )
        ]
    )
    ohlc_fig.update_layout(title=f"{crypto} OHLC Candlestick", xaxis_title='Date', yaxis_title='Price', template='plotly_dark')
    st.plotly_chart(ohlc_fig, use_container_width=True)

    sma_fig = px.line(data, x=data.index, y=['Close', 'SMA_20', 'SMA_50'], title=f"{crypto} Moving Averages")
    st.plotly_chart(sma_fig, use_container_width=True)
    st.write("### Most recent rows")
    st.dataframe(data.tail(10))

with tabs[2]:
    st.subheader("Market Depth & Trend Metrics")

    data['20d_RSI'] = 100 - (100 / (1 + (data['Close'].diff().clip(lower=0).rolling(14).mean() / data['Close'].diff().clip(upper=0).abs().rolling(14).mean())))
    data['SMA_100'] = data['Close'].rolling(window=100).mean()
    data['EMA_20'] = data['Close'].ewm(span=20, adjust=False).mean()

    col_a, col_b = st.columns(2)
    with col_a:
        cleaned = data.dropna(subset=['Close','SMA_100','EMA_20']).reset_index()
        trend_fig = px.line(cleaned, x='Date', y=['Close', 'SMA_100', 'EMA_20'], title='Trend Indicators')
        trend_fig.update_layout(template='plotly_dark')
        st.plotly_chart(trend_fig, use_container_width=True)

    with col_b:
        rsi_cleaned = data.dropna(subset=['20d_RSI']).reset_index()
        rsi_fig = px.line(rsi_cleaned, x='Date', y='20d_RSI', title='14-day RSI')
        rsi_fig.update_layout(yaxis=dict(range=[0, 100]), shapes=[dict(type='line', x0=rsi_cleaned['Date'].min(), x1=rsi_cleaned['Date'].max(), y0=70, y1=70, line=dict(color='red', dash='dash')), dict(type='line', x0=rsi_cleaned['Date'].min(), x1=rsi_cleaned['Date'].max(), y0=30, y1=30, line=dict(color='green', dash='dash'))], template='plotly_dark')
        st.plotly_chart(rsi_fig, use_container_width=True)

    st.write("## Depth/Trend Summary")
    st.write("- SMA/EMA crossovers and RSI extremes help identify potential entry/exit." )
    st.write("- Pair this with full candles and close price analysis for higher confidence.")

st.markdown("---")

st.subheader("LSTM Forecast (Optional)")

can_use_tf = True
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    from sklearn.preprocessing import MinMaxScaler
except Exception:
    can_use_tf = False

if not can_use_tf:
    st.warning("TensorFlow/Keras is not installed. Install in venv310 then run: pip install tensorflow")
else:
    forecast_days = st.sidebar.slider("Forecast days", 1, 30, 7)
    train_epochs = st.sidebar.slider("Epochs", 10, 100, 20)

    if st.button("Run LSTM forecast"):
        with st.spinner("Training LSTM model..."):
            try:
                close_data = data[['Close']].values.astype('float32')
                scaler = MinMaxScaler(feature_range=(0, 1))
                scaled_close = scaler.fit_transform(close_data)

                seq_len = 60
                x = []
                y = []
                for i in range(seq_len, len(scaled_close)):
                    x.append(scaled_close[i-seq_len:i, 0])
                    y.append(scaled_close[i, 0])

                x, y = np.array(x), np.array(y)
                x = np.reshape(x, (x.shape[0], x.shape[1], 1))

                model = Sequential([
                    LSTM(50, return_sequences=True, input_shape=(seq_len, 1)),
                    LSTM(50),
                    Dense(1),
                ])
                model.compile(optimizer='adam', loss='mean_squared_error')
                model.fit(x, y, epochs=train_epochs, batch_size=32, verbose=0)

                last_window = scaled_close[-seq_len:].reshape(1, seq_len, 1)
                preds_scaled = []
                for _ in range(forecast_days):
                    p = model.predict(last_window, verbose=0)[0, 0]
                    preds_scaled.append(p)
                    last_window = np.concatenate((last_window[:, 1:, :], [[[p]]]), axis=1)

                preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
                forecast_index = pd.date_range(start=data.index[-1] + pd.Timedelta(days=1), periods=forecast_days, freq='B')
                forecast_df = pd.DataFrame({'Forecast': preds}, index=forecast_index)
                combined = pd.concat([data[['Close']], forecast_df], axis=0)

                fig2 = px.line(combined, x=combined.index, y=['Close', 'Forecast'], title='Actual vs Forecast')
                st.plotly_chart(fig2, use_container_width=True)
                st.success('LSTM forecast complete')

            except Exception as err:
                st.error('LSTM run failed: ' + str(err))
                st.text(traceback.format_exc())

st.markdown("---")
st.caption("Data source: Yahoo Finance via yfinance")
