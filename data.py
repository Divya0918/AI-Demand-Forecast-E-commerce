import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta

from pytrends.request import TrendReq
import holidays

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from flask import Flask, jsonify
from flask_cors import CORS
import pandas as pd

app = Flask(__name__)
CORS(app)

# =========================
# 1. LOAD YOUR CSV
# =========================
df = pd.read_csv("Shopify_data.csv")
df.columns = df.columns.str.lower()

# adjust here depending on your file
df.rename(columns={'date': 'ds', 'sales': 'y'}, inplace=True)


# Expected columns:
# ds (date), product, y (sales)

df['ds'] = pd.to_datetime(df['ds'], dayfirst=True, errors='coerce')
df = df.dropna(subset=['ds'])

# =========================
# 2. WEATHER API (OpenWeather)
# =========================
API_KEY = "1e50a2976d1318fd9a7472ce88de8105"
CITY = "Chennai"

def get_weather(date):
    url = f"http://api.openweathermap.org/data/2.5/forecast?q=chennai&appid=1e50a2976d1318fd9a7472ce88de8105&units=metric"
    res = requests.get(url).json()

    # simple matching by date (demo logic)
    for item in res['list']:
        if date.strftime("%Y-%m-%d") in item['dt_txt']:
            return item['main']['temp']
    return np.nan

df['weather'] = df['ds'].apply(get_weather)


# =========================
# 3. HOLIDAYS (India)
# =========================
ind_holidays = holidays.India()

df['is_holiday'] = df['ds'].apply(lambda x: 1 if x in ind_holidays else 0)


# =========================
# 4. GOOGLE TRENDS (Shoes demand)
# =========================
pytrends = TrendReq()


pytrends.build_payload(['shoes'], timeframe='today 3-m')
trend_data = pytrends.interest_over_time()
   
trend_data = trend_data.reset_index()
trend_data = trend_data[['date', 'shoes']]
trend_data.columns = ['ds', 'trend']
df = df.merge(trend_data, on='ds', how='left')
df['trend'] = df['trend'].fillna(50)




# =========================
# 5. FEATURE ENGINEERING
# =========================
df['day'] = df['ds'].dt.day
df['month'] = df['ds'].dt.month
df['weekday'] = df['ds'].dt.weekday


features = ['weather', 'is_holiday', 'trend', 'day', 'month', 'weekday']
df = df.dropna()

X = df[features]
y = df['y']


# =========================
# 6. MODEL TRAINING
# =========================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)


# =========================
# 7. FUTURE 30 DAYS PREDICTION
# =========================
future_dates = [df['ds'].max() + timedelta(days=i) for i in range(1, 31)]

future_df = pd.DataFrame({'ds': future_dates})

future_df['weather'] = future_df['ds'].apply(get_weather)
future_df['is_holiday'] = future_df['ds'].apply(lambda x: 1 if x in ind_holidays else 0)
future_df['trend'] = 50  # fallback or reuse trends API

future_df['day'] = future_df['ds'].dt.day
future_df['month'] = future_df['ds'].dt.month
future_df['weekday'] = future_df['ds'].dt.weekday

X_future = future_df[features]

future_df['predicted_sales'] = model.predict(X_future)


# =========================
# 8. OUTPUT
# =========================
print(future_df[['ds', 'predicted_sales']])

future_df.to_csv("future_shoe_sales.csv", index=False)



@app.route("/api/predictions", methods=["GET"])
def get_predictions():
    df = pd.read_csv("future_shoe_sales.csv")

    return jsonify({
        "dates": df["ds"].tolist(),
        "predicted_sales": df["predicted_sales"].tolist(),
        "weather": df["weather"].tolist(),
        "trend": df["trend"].tolist(),
        "holiday": df["is_holiday"].tolist()
    })

if __name__ == "__main__":
    app.run(debug=True)