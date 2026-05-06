import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential # pyright: ignore[reportMissingImports]
from tensorflow.keras.layers import Dense, LSTM # pyright: ignore[reportMissingImports]
from datetime import datetime

# ----------------------------
# 1. App Title
# ----------------------------
st.title("📈 Stock Price Prediction App")
st.write("Enter a stock ticker symbol (like **AAPL**, **MSFT**, **TSLA**) to forecast its price using an LSTM model.")

# ----------------------------
# 2. User Inputs
# ----------------------------
ticker = st.text_input("Enter Stock Ticker", "AAPL")
start_date = st.date_input("Start Date", datetime(2015, 1, 1))
end_date = st.date_input("End Date", datetime.today())

if st.button("Predict Stock Price"):

    # ----------------------------
    # 3. Download Stock Data
    # ----------------------------
    df = yf.download(ticker, start=start_date, end=end_date)

    if df.empty or "Close" not in df.columns or df["Close"].isnull().all():
        st.error("⚠️ No valid stock data found. Try another ticker or adjust the date range.")
        st.stop()

    st.subheader(f"Stock Data for {ticker}")
    st.line_chart(df["Close"])

    # ----------------------------
    # 4. Preprocessing
    # ----------------------------
    data = df.filter(["Close"])
    dataset = data.values

    training_data_len = int(np.ceil(len(dataset) * 0.8))

    # Scale the data
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(dataset)

    # ----------------------------
    # 5. Create Training Data
    # ----------------------------
    train_data = scaled_data[0:training_data_len, :]
    x_train, y_train = [], []

    for i in range(60, len(train_data)):
        x_train.append(train_data[i-60:i, 0])
        y_train.append(train_data[i, 0])

    if len(x_train) == 0:
        st.error("⚠️ Not enough data to train the model. Try selecting a larger date range.")
        st.stop()

    x_train, y_train = np.array(x_train), np.array(y_train)
    x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

    # ----------------------------
    # 6. Build LSTM Model
    # ----------------------------
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dense(25))
    model.add(Dense(1))

    model.compile(optimizer="adam", loss="mean_squared_error")

    # Train the model
    with st.spinner("Training the model... ⏳"):
        model.fit(x_train, y_train, batch_size=1, epochs=1)

    # ----------------------------
    # 7. Create Testing Data
    # ----------------------------
    test_data = scaled_data[training_data_len - 60:, :]
    x_test, y_test = [], dataset[training_data_len:, :]

    for i in range(60, len(test_data)):
        x_test.append(test_data[i-60:i, 0])

    x_test = np.array(x_test)
    x_test = np.reshape(x_test, (x_test.shape[0], x_test.shape[1], 1))

    # ----------------------------
    # 8. Predictions
    # ----------------------------
    predictions = model.predict(x_test)
    predictions = scaler.inverse_transform(predictions)

    # ----------------------------
    # 9. Plot Results
    # ----------------------------
    train = data[:training_data_len]
    valid = data[training_data_len:]
    valid["Predictions"] = predictions

    st.subheader("Predicted vs Actual Prices")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(train["Close"], label="Train")
    ax.plot(valid[["Close", "Predictions"]], label=["Actual", "Predicted"])
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    st.pyplot(fig)

    # ----------------------------
    # 10. Show Latest Prediction
    # ----------------------------
    st.subheader("Next Day Prediction")
    last_60_days = scaled_data[-60:]
    X_test = np.array([last_60_days])
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

    pred_price = model.predict(X_test)
    pred_price = scaler.inverse_transform(pred_price)
    st.success(f"Predicted closing price for next day: **${pred_price[0][0]:.2f}**")

