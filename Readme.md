 📈 AI Stock Price Predictor (Time Series)

![Forecast Chart](forecast_chart.png)

 📖 Overview
This project is a Time Series Forecasting engine that predicts future stock prices using Machine Learning.

It connects to my Automated Financial Data Lake (SQL Server), trains a Facebook Prophet model on historical data, and generates interactive forecasts with Plotly.

 🛠️ Tech Stack
 Python: Core logic.
 Facebook Prophet: Additive regression model for time series forecasting.
 SQL Server: Source of historical financial data (ETL pipeline).
 Plotly: Interactive financial visualization.
 Pandas: Data manipulation.

 🤖 The Model
I used Prophet because it handles the unique challenges of financial data:
 Seasonality: Captures weekly and yearly trading patterns.
 Holidays: Can be tuned to ignore market closures.
 Trend Changes: Automatically detects shifts in the market trajectory.

 🚀 How it Works
1.  Data Fetch: The script (`forecast.py`) connects to the local SQL Server `finance_db`.
2.  Training: It fits the Prophet model on the historical closing prices of the target stock (e.g., AAPL).
3.  Forecasting: It generates a future dataframe for the next 30 days (excluding weekends).
4.  Visualization: It renders an interactive HTML chart showing:
     Actual Historical Data (Black dots)
     Predicted Trend (Blue line)
     Confidence Intervals (Shaded area)

 ⚙️ How to Run
1.  Ensure you have the `finance_db` SQL database populated (see my Finance Pipeline repo).
2.  Install dependencies: `pip install -r requirements.txt`
3.  Run the forecaster:
    ```bash
    python forecast.py
    ```