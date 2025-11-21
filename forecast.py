import pandas as pd
from sqlalchemy import create_engine
from prophet import Prophet
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import webbrowser
import os

# --- CONFIGURATION ---
SERVER_NAME = "localhost\\FYT"
DATABASE_NAME = "finance_db"
TARGET_STOCK = "AAPL" # Change this to MSFT, TSLA, etc.
FORECAST_DAYS = 30    # How many days into the future?

# --- 1. CONNECT & FETCH DATA ---
print(f"--- Fetching data for {TARGET_STOCK} from SQL Server ---")
connection_string = f"mssql+pyodbc://@{SERVER_NAME}/{DATABASE_NAME}?driver=ODBC+Driver+17+for+SQL+Server&Trusted_Connection=yes"
engine = create_engine(connection_string)

# We query the 'close_price' from your existing database
query = f"""
SELECT date, close_price 
FROM stock_prices 
WHERE symbol = '{TARGET_STOCK}' 
ORDER BY date ASC
"""
df = pd.read_sql(query, engine)

print(f"Loaded {len(df)} rows of historical data.")

# --- 2. PREPARE FOR PROPHET ---
# Prophet requires columns to be named exactly 'ds' (Date) and 'y' (Value)
df = df.rename(columns={'date': 'ds', 'close_price': 'y'})
df['ds'] = pd.to_datetime(df['ds'])

# --- 3. TRAIN THE MODEL ---
print("--- Training Prophet Model (This uses Bayesian Regression) ---")
# daily_seasonality=True helps the model understand market open/close patterns
model = Prophet(daily_seasonality=True) 
model.fit(df)

# --- 4. PREDICT THE FUTURE ---
print(f"--- Forecasting the next {FORECAST_DAYS} days ---")
# Create a dataframe that holds future dates
future = model.make_future_dataframe(periods=FORECAST_DAYS)
# Remove weekends (Stock market is closed)
future = future[future['ds'].dt.dayofweek < 5] 

forecast = model.predict(future)

# --- 5. VISUALIZE (PRO LEVEL) ---
print("--- Generating Interactive Chart ---")

# We create a figure with actual data (Black dots) and prediction (Blue line)
fig = go.Figure()

# Actual Data
fig.add_trace(go.Scatter(
    x=df['ds'], y=df['y'], 
    name='Actual Price', 
    mode='markers', 
    marker=dict(color='black', size=4)
))

# Predicted Data
fig.add_trace(go.Scatter(
    x=forecast['ds'], y=forecast['yhat'], 
    name='Predicted Price', 
    mode='lines', 
    line=dict(color='#007bff')
))

# Upper and Lower Confidence Intervals (The "Shaded Area")
fig.add_trace(go.Scatter(
    x=pd.concat([forecast['ds'], forecast['ds'][::-1]]), # x, then x reversed
    y=pd.concat([forecast['yhat_upper'], forecast['yhat_lower'][::-1]]), # upper, then lower reversed
    fill='toself',
    fillcolor='rgba(0,123,255,0.2)',
    line=dict(color='rgba(255,255,255,0)'),
    hoverinfo="skip",
    name='Confidence Interval'
))

# Add a vertical line separating History from Future
last_actual_date = df['ds'].max()
fig.add_vline(x=last_actual_date, line_width=1, line_dash="dash", line_color="gray")
fig.add_annotation(x=last_actual_date, y=df['y'].mean(), text="Forecast Starts Here", ax=20)

# Polish the layout
fig.update_layout(
    title=f"Stock Price Forecast: {TARGET_STOCK}",
    yaxis_title="Price ($)",
    xaxis_title="Date",
    template="plotly_white",
    hovermode="x"
)

# Save to HTML and open automatically
output_file = f"{TARGET_STOCK}_forecast.html"
fig.write_html(output_file)
print(f"Success! Chart saved to {output_file}")
print("Opening chart in browser...")
webbrowser.open('file://' + os.path.realpath(output_file))