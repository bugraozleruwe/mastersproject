import pandas as pd
import numpy as np
import pyodbc
from datetime import datetime

DB_CONNECTION = ("DRIVER={ODBC Driver 17 for SQL Server};SERVER=(LocalDb)\\MSSQLLocalDB;DATABASE=ISGB_ISKAZASI_BUGRA;Trusted_Connection=yes")

# API parameters - Istanbul Tuzla
LATITUDE = 40.82
LONGITUDE = 29.30
DATE_START = "2023-04-01"
DATE_END = "2025-11-17"

# Working hours - shift hours only
WORK_HOUR_START = 8
WORK_HOUR_END = 16

# Threshold values for flags
TEMP_HOT_THRESHOLD = 30
TEMP_COLD_THRESHOLD = 5
WIND_HIGH_THRESHOLD = 15
HUMIDITY_HIGH_THRESHOLD = 80


def load_accident_data(connection):
    query = f"""
        SELECT KAZATARIHI, KAZASAATI FROM [dbo].[ISGB_ISKAZASI_BUGRA] 
        WHERE KAZATARIHI >= '{DATE_START}' AND KAZATARIHI <= '{DATE_END}'
    """
    df = pd.read_sql(query, connection)
    print(f"[DB] Loaded {len(df)} accident records")
    return df


def parse_accident_datetime(row):
    date_part = pd.to_datetime(row['KAZATARIHI'])
    time_part = row['KAZASAATI']
    
    if pd.notna(time_part) and str(time_part).strip():
        try:
            time_str = str(time_part).strip()
            date_str = date_part.strftime('%Y-%m-%d')
            return pd.to_datetime(f"{date_str} {time_str}", format='%Y-%m-%d %H:%M')
        except:
            pass
    
    if date_part.hour != 0 or date_part.minute != 0:
        return date_part
    
    return pd.NaT


def fetch_weather_data():
    import openmeteo_requests
    import requests_cache
    from retry_requests import retry
    
    cache = requests_cache.CachedSession('.cache', expire_after=-1)
    retry_session = retry(cache, retries=5, backoff_factor=0.2)
    client = openmeteo_requests.Client(session=retry_session)
    
    api_url = "https://archive-api.open-meteo.com/v1/archive"
    request_params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": DATE_START,
        "end_date": DATE_END,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m", 
            "precipitation",
            "wind_speed_10m"
        ],
    }
    
    print("[API] Fetching weather data from Open-Meteo...")
    response = client.weather_api(api_url, params=request_params)[0]
    hourly_data = response.Hourly()
    
    weather_df = pd.DataFrame({
        "datetime": pd.date_range(
            start=pd.to_datetime(hourly_data.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly_data.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly_data.Interval()),
            inclusive="left"
        ),
        "temperature": hourly_data.Variables(0).ValuesAsNumpy(),
        "humidity": hourly_data.Variables(1).ValuesAsNumpy(),
        "precipitation": hourly_data.Variables(2).ValuesAsNumpy(),
        "wind_speed": hourly_data.Variables(3).ValuesAsNumpy(),
    })
    
    weather_df['datetime'] = weather_df['datetime'].dt.tz_localize(None)
    weather_df = weather_df.dropna()
    
    print(f"[API] Retrieved {len(weather_df)} hourly records")
    return weather_df


def extract_accident_hours(accident_df):
    accident_df['parsed_dt'] = accident_df.apply(parse_accident_datetime, axis=1)
    accident_df = accident_df.dropna(subset=['parsed_dt'])
    accident_df['hour_floor'] = accident_df['parsed_dt'].dt.floor('h')
    
    hours_with_accidents = set()
    for dt in accident_df['hour_floor']:
        if WORK_HOUR_START <= dt.hour < WORK_HOUR_END:
            hours_with_accidents.add(dt)
    
    print(f"[PROCESS] Found {len(hours_with_accidents)} unique hours with accidents")
    return hours_with_accidents


def create_merged_dataset(weather_df, accident_hours):
    # Filter to working hours and exclude Sunday (dayofweek=6)
    mask = (weather_df['datetime'].dt.hour >= WORK_HOUR_START) & \
           (weather_df['datetime'].dt.hour < WORK_HOUR_END) & \
           (weather_df['datetime'].dt.dayofweek != 6)
    working_hours_df = weather_df[mask].copy()
    
    print(f"[PROCESS] Filtered to {len(working_hours_df)} working hour records (excl. Sunday)")
    
    working_hours_df['accident_occurred'] = working_hours_df['datetime'].apply(
        lambda x: 1 if x in accident_hours else 0
    )
    
    working_hours_df['is_hot'] = (working_hours_df['temperature'] > TEMP_HOT_THRESHOLD).astype(int)
    working_hours_df['is_cold'] = (working_hours_df['temperature'] < TEMP_COLD_THRESHOLD).astype(int)
    working_hours_df['is_windy'] = (working_hours_df['wind_speed'] > WIND_HIGH_THRESHOLD).astype(int)
    working_hours_df['is_rainy'] = (working_hours_df['precipitation'] > 0).astype(int)
    working_hours_df['is_humid'] = (working_hours_df['humidity'] > HUMIDITY_HIGH_THRESHOLD).astype(int)
    
    working_hours_df = working_hours_df.rename(columns={'datetime': 'accident_datetime'})
    
    return working_hours_df


def save_to_database(df, connection):
    cursor = connection.cursor()
    cursor.execute("DELETE FROM dbo.ISGB_PROCESSED_DATA")
    
    insert_sql = """
        INSERT INTO dbo.ISGB_PROCESSED_DATA 
        (accident_datetime, accident_occurred, temperature, humidity, 
         precipitation, wind_speed, is_hot, is_cold, is_windy, is_rainy, is_humid)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    
    record_count = 0
    for _, row in df.iterrows():
        cursor.execute(insert_sql, (
            row['accident_datetime'],
            int(row['accident_occurred']),
            float(row['temperature']),
            float(row['humidity']),
            float(row['precipitation']),
            float(row['wind_speed']),
            int(row['is_hot']),
            int(row['is_cold']),
            int(row['is_windy']),
            int(row['is_rainy']),
            int(row['is_humid'])
        ))
        record_count += 1
    
    connection.commit()
    print(f"[DB] Inserted {record_count} records to database")


def save_to_csv(df, filename='processed_data.csv'):
    df.to_csv(filename, index=False)
    print(f"[FILE] Saved to {filename}")


def main():
    print("="*60)
    print("PREPROCESSING PIPELINE")
    print(f"Period: {DATE_START} to {DATE_END}")
    print(f"Working hours: {WORK_HOUR_START}:00 - {WORK_HOUR_END}:00")
    print("="*60)
    
    print("\n[1/5] Connecting to database...")
    conn = pyodbc.connect(DB_CONNECTION)
    
    print("\n[2/5] Loading accident data...")
    accidents = load_accident_data(conn)
    accident_hours = extract_accident_hours(accidents)
    
    print("\n[3/5] Fetching weather data...")
    weather = fetch_weather_data()
    
    print("\n[4/5] Creating merged dataset...")
    final_df = create_merged_dataset(weather, accident_hours)
    
    print("\n[5/5] Saving results...")
    save_to_database(final_df, conn)
    save_to_csv(final_df)
    
    conn.close()
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Total records: {len(final_df)}")
    print(f"Accidents: {final_df['accident_occurred'].sum()}")
    print(f"No accidents: {(final_df['accident_occurred']==0).sum()}")
    print(f"Accident rate: {final_df['accident_occurred'].mean():.1%}")
    print("="*60)


if __name__ == "__main__":
    main()