import yfinance as yf

data = yf.download('BTC-USD', start='2020-01-01', end='2024-01-01')
data['Close'].to_csv("data/crypto.csv")

print("Data downloaded successfully")