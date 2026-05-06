import pandas as pd
import numpy as np
from prophet import Prophet
import holidays
from sklearn.metrics import mean_absolute_percentage_error
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI
import uvicorn
import requests

try:
    from pytrends.request import TrendReq
    pytrends = TrendReq()
    PYTRENDS_AVAILABLE = True
except Exception:
    PYTRENDS_AVAILABLE = False

API_KEY = "1e50a2976d1318fd9a7472ce88de8105"

WEATHER_SCALE = {
    "Clear":        0.0,  
    "Mist":         0.5,
    "Haze":         0.5,
    "Fog":          0.6,
    "Drizzle":      0.7,
    "Rain":         0.8,
    "Thunderstorm": 1.0,
    "Snow":         1.0,
}

CHENNAI_SEASONAL = {
    1: 0.1, 2: 0.1, 3: 0.2, 4: 0.3,
    5: 0.4, 6: 0.7, 7: 0.8, 8: 0.8,
    9: 0.7, 10: 0.6, 11: 0.5, 12: 0.3
}

def weather_to_numeric(weather_str: str) -> float:
    """Return 0.0-1.0 impact score. Unknown conditions default to 0.3."""
    return WEATHER_SCALE.get(weather_str, 0.3)

def get_weather(city: str):
    """Returns (weather_str, temp_float). On error returns ('Clear', 25.0)."""
    try:
        url = (
            f"http://api.openweathermap.org/data/2.5/weather"
            f"?q={city}&appid={API_KEY}&units=metric"
        )
        res = requests.get(url, timeout=5)
        data = res.json()
        weather = data["weather"][0]["main"]
        temp = data["main"]["temp"]
        return weather, temp
    except Exception as e:
        print(f"Weather API error: {e}")
        return "Clear", 25.0
    
def get_weather_forecast_5day(city: str) -> dict:
    """
    Fetch 5-day / 3-hour forecast (free tier).
    Aggregates to daily worst-case impact scores.
    Returns: { 'YYYY-MM-DD': float }
    """
    try:
        url = (
            f"http://api.openweathermap.org/data/2.5/forecast"
            f"?q={city}&appid={API_KEY}&units=metric"
        )
        res  = requests.get(url, timeout=5)
        data = res.json()
        daily = {}
        if "list" in data:
            for entry in data["list"]:
                date_str  = pd.Timestamp(entry["dt"], unit="s").strftime("%Y-%m-%d")
                condition = entry["weather"][0]["main"]
                score     = weather_to_numeric(condition)
                daily[date_str] = max(daily.get(date_str, 0.0), score)
        print(f"5-day forecast: got {len(daily)} days → {daily}")
        return daily
    except Exception as e:
        print(f"5-day forecast API error: {e}")
        return {}
def build_weather_30(dates_30: list, forecast_map: dict) -> list:
    """
    Build a 30-element weather impact list.
    - Uses real API data where available (days 1–5)
    - Falls back to Chennai seasonal average beyond that
    """
    result = []
    for d in dates_30:
        if d in forecast_map:
            result.append(round(forecast_map[d], 2))
        else:
            month = int(d[5:7])
            result.append(CHENNAI_SEASONAL.get(month, 0.3))
    return result
    
df = pd.read_csv("Shopify_data.csv")
df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
df.rename(columns={'date': 'ds', 'quantity': 'y'}, inplace=True)
df = df.groupby(['ds'])['y'].sum().reset_index()
df['y'] = df['y'].fillna(0)

print("Final rows:", len(df))
print(df.head())



# --- Holidays ---
india_holidays = holidays.India(years=[2026])
df['is_holiday'] = df['ds'].apply(lambda x: 1 if x in india_holidays else 0)





current_weather_str, current_temp = get_weather("Chennai")
current_weather_num = weather_to_numeric(current_weather_str)

df['weather'] = current_weather_num          
df['temp'] = current_temp


trend_data = pd.DataFrame()

if PYTRENDS_AVAILABLE:
    try:
        pytrends.build_payload(['shoes'], timeframe='today 3-m')
        raw_trend = pytrends.interest_over_time()
        if raw_trend is not None and not raw_trend.empty:
            raw_trend = raw_trend.reset_index()
            if 'shoes' in raw_trend.columns:
                trend_data = raw_trend[['date', 'shoes']].rename(
                    columns={'date': 'ds', 'shoes': 'google_trend'}
                )
                trend_data['ds'] = pd.to_datetime(trend_data['ds'])
    except Exception as e:
        print(f"Trend API failed: {e}")

df['ds'] = pd.to_datetime(df['ds'])

if not trend_data.empty:
    df = df.merge(trend_data, on='ds', how='left')

df['google_trend'] = df.get('google_trend', pd.Series(50, index=df.index)).fillna(50)

print("Final rows after merges:", len(df))
print(df.head())


split = int(len(df) * 0.8)
train = df[:split]
test  = df[split:]


model = Prophet()
model.add_regressor('is_holiday')
model.add_regressor('weather')        # numeric (0 or 1)
model.add_regressor('google_trend')
model.fit(train)


future_test = model.make_future_dataframe(periods=len(test))
future_test['is_holiday']   = future_test['ds'].apply(lambda x: 1 if x in india_holidays else 0)
future_test['weather']      = 0   # consistent dummy for evaluation
future_test['google_trend'] = df['google_trend'].mean()

forecast_test = model.predict(future_test)

y_true = test['y'].values
y_pred = forecast_test.tail(len(test))['yhat'].values

mape = mean_absolute_percentage_error(y_true, y_pred) * 100
if np.isnan(mape) or np.isinf(mape):
    mape = 0.0

accuracy = round(100 - mape, 2)
mape     = round(mape, 2)

print(f"MAPE: {mape:.2f}%  |  Accuracy: {accuracy:.2f}%")


future = model.make_future_dataframe(periods=30)
future['is_holiday']   = future['ds'].apply(lambda x: 1 if x in india_holidays else 0)
future['weather']      = current_weather_num
future['google_trend'] = df['google_trend'].mean()

forecast      = model.predict(future)
future_forecast = forecast.tail(30)
future_sales  = future_forecast['yhat'].clip(lower=0).tolist()   # no negative sales


if accuracy >= 80:
    decision = "Auto-Ordering Enabled"
    message  = "Stock handled automatically"
else:
    decision = "Manual Check Required"
    message  = "Check stock manually due to low accuracy"

avg_sales    = np.mean(future_sales)
demand_status = "High Demand" if avg_sales > df['y'].mean() else "Low Demand"
insight       = f"Expected avg sales: {round(avg_sales, 2)}"


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/predict")
def predict():
    
    weather_str, _ = get_weather("Chennai")
    weather_num     = weather_to_numeric(weather_str)

    fut = model.make_future_dataframe(periods=30)
    fut['is_holiday']   = fut['ds'].apply(lambda x: 1 if x in india_holidays else 0)
    fut['weather']      = weather_num
    fut['google_trend'] = df['google_trend'].mean()

    fc          = model.predict(fut)
    sales_30    = fc.tail(30)['yhat'].clip(lower=0).tolist()
    dates_30    = fc.tail(30)['ds'].dt.strftime('%Y-%m-%d').tolist()

  
    holiday_30  = [1 if pd.Timestamp(d) in india_holidays else 0 for d in dates_30]

    
    forecast_map = get_weather_forecast_5day("Chennai")
    weather_30   = []
    for d in dates_30:
        if d in forecast_map:
            # Real forecast available for this day
            weather_30.append(round(forecast_map[d], 2))
        else:
            # Beyond API range → use seasonal average for that month
            month = int(d[5:7])
            weather_30.append(CHENNAI_SEASONAL.get(month, 0.3))

    
    trend_vals  = df['google_trend'].tail(30).tolist()
    while len(trend_vals) < 30:
        trend_vals.append(df['google_trend'].mean())
    google_trend_30 = trend_vals[:30]

    return {
        "dates":    dates_30,
        "forecast": sales_30,
        "trend":    google_trend_30,
        "weather":  weather_30,         
        "holiday":  holiday_30,         
        "accuracy": accuracy,         
        "mape":     mape,                
        "decision": decision,
        "message":  message,
        "demand":   demand_status,
        "insight":  insight,
        "weather_label": weather_str,
    }

@app.get("/")
def home():
    return {"msg": "AI Forecast Running"}

# -----------------------------
# 9. RUN SERVER
# -----------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)