# 📈 Stock Price Prediction App (LSTM + Streamlit)

A machine learning-powered web application that predicts stock prices using **LSTM (Long Short-Term Memory) neural networks**. Built with **Python, Streamlit, TensorFlow, and yfinance**, this app provides an interactive UI for visualizing and forecasting stock trends.


## 🚀 Features

* 📊 Fetch real-time stock data using `yfinance`
* 📈 Interactive stock price visualization
* 🤖 LSTM-based deep learning model for prediction
* 📉 Compare actual vs predicted prices
* 🔮 Predict next-day stock price
* ⚡ Simple and clean UI using Streamlit
* 🛡️ Error handling for invalid tickers & insufficient data


## 🛠️ Tech Stack

* **Python**
* **Streamlit** – UI framework
* **TensorFlow / Keras** – Deep Learning
* **yfinance** – Stock data API
* **Pandas, NumPy** – Data processing
* **Matplotlib** – Visualization
* **Scikit-learn** – Data scaling


## 📂 Project Structure

```
stock-price-prediction/
│
├── stock_price_prediction_app.py   # Main Streamlit App
├── requirements.txt                # Dependencies
└── README.md                       # Project Documentation
```


## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/PrathamDodhiwala/stock-price-prediction.git
cd stock-price-prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install streamlit yfinance pandas numpy matplotlib scikit-learn tensorflow
```


## ▶️ Run the App

```bash
python -m streamlit run stock_price_prediction_app.py
```

Then open your browser at:

```
http://localhost:8501
```


## 🧠 How It Works

1. User enters a stock ticker (e.g., AAPL, TSLA)
2. Historical stock data is fetched using `yfinance`
3. Data is normalized using MinMaxScaler
4. LSTM model is trained on past 60-day sequences
5. Model predicts future stock prices
6. Results are visualized and displayed in the UI


## 📸 Screenshots (Optional)

*Add screenshots of your app here for better presentation*


## ⚠️ Limitations

* Predictions are based only on historical price data
* Does not consider news, market sentiment, or external factors
* Model accuracy improves with more training epochs and tuning


## 🔮 Future Improvements

* Add multiple ML models (Linear Regression, Random Forest)
* Hyperparameter tuning for better accuracy
* Deploy on cloud (Streamlit Cloud / AWS / Heroku)
* Add technical indicators (RSI, MACD, Moving Averages)
* Save trained models for faster predictions


## 🤝 Contributing

Contributions are welcome! Feel free to fork the repo and submit a pull request.


## 📜 License

This project is open-source and available under the MIT License.


## 👨‍💻 Author

Pratham Dodhiwala
GitHub: https://github.com/PrathamDodhiwala


## ⭐ If you like this project

Give it a star ⭐ and share it!
