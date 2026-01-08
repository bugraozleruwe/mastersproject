# Ismet Bugra Ozler - 25002059
# EDA script

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pyodbc
import os

conn = pyodbc.connect("DRIVER={ODBC Driver 17 for SQL Server};SERVER=(LocalDb)\\MSSQLLocalDB;DATABASE=ISGB_ISKAZASI_BUGRA;Trusted_Connection=yes")
accidents = pd.read_sql("SELECT * FROM dbo.ISGB_PROCESSED_DATA", conn)
conn.close()

print(f"Loaded {len(accidents)} records")

plt.style.use('seaborn-v0_8-whitegrid')
os.makedirs("figures/", exist_ok=True)


# target distribution
plt.figure(figsize=(6, 4))
accidents['accident_occurred'].value_counts().plot(kind='bar', color=['green', 'red'])
plt.title('Accident Distribution')
plt.xlabel('Accident Occurred')
plt.ylabel('Count')
plt.xticks([0, 1], ['No (0)', 'Yes (1)'], rotation=0)
plt.tight_layout()
plt.savefig('figures/target_distribution.png')
plt.close()


# temperature
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
accidents[accidents['accident_occurred']==0]['temperature'].hist(bins=30, alpha=0.7, label='No Accident', color='green')
accidents[accidents['accident_occurred']==1]['temperature'].hist(bins=30, alpha=0.7, label='Accident', color='red')
plt.xlabel('Temperature (C)')
plt.ylabel('Frequency')
plt.title('Temperature Distribution')
plt.legend()

plt.subplot(1, 2, 2)
accidents.boxplot(column='temperature', by='accident_occurred')
plt.title('Temperature by Accident')
plt.suptitle('')
plt.xlabel('Accident Occurred')
plt.ylabel('Temperature (C)')

plt.savefig('figures/temperature_analysis.png')
plt.close()


# humidity 
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
accidents[accidents['accident_occurred']==0]['humidity'].hist(bins=30, alpha=0.7, label='No Accident', color='green')
accidents[accidents['accident_occurred']==1]['humidity'].hist(bins=30, alpha=0.7, label='Accident', color='red')
plt.xlabel('Humidity (%)')
plt.ylabel('Frequency')
plt.title('Humidity Distribution')
plt.legend()

plt.subplot(1, 2, 2)
accidents.boxplot(column='humidity', by='accident_occurred')
plt.title('Humidity by Accident')
plt.suptitle('')
plt.xlabel('Accident Occurred')
plt.ylabel('Humidity (%)')
plt.tight_layout()
plt.savefig('figures/humidity_analysis.png')
plt.close()


#wind speed
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
accidents[accidents['accident_occurred']==0]['wind_speed'].hist(bins=30, alpha=0.7, label='No Accident', color='green')
accidents[accidents['accident_occurred']==1]['wind_speed'].hist(bins=30, alpha=0.7, label='Accident', color='red')
plt.xlabel('Wind Speed (km/h)')
plt.ylabel('Frequency')
plt.title('Wind Speed Distribution')
plt.legend()

plt.subplot(1, 2, 2)
accidents.boxplot(column='wind_speed', by='accident_occurred')
plt.title('Wind Speed by Accident')
plt.suptitle('')
plt.xlabel('Accident Occurred')
plt.ylabel('Wind Speed (km/h)')
plt.savefig('figures/wind_analysis.png')
plt.close()


# precipitation - checking if rain affects accidents
rainy = accidents[accidents['is_rainy']==1]['accident_occurred'].mean()
not_rainy = accidents[accidents['is_rainy']==0]['accident_occurred'].mean()

plt.figure(figsize=(6, 4))
plt.bar(['Not Rainy', 'Rainy'], [not_rainy, rainy])
plt.title('Accident Rate by Precipitation')
plt.ylabel('Accident Rate')
plt.ylim(0, 1)
plt.savefig('figures/precipitation.png')
plt.close()


# weather flags
flags = ['is_hot', 'is_cold', 'is_windy', 'is_rainy', 'is_humid']
flag_stats = []

for flag in flags:
    if (accidents[flag]==1).sum() > 0:
        rate_true = accidents[accidents[flag]==1]['accident_occurred'].mean()
    else:
        rate_true = 0
    rate_false = accidents[accidents[flag]==0]['accident_occurred'].mean()
    flag_stats.append({'flag': flag, 'rate_true': rate_true, 'rate_false': rate_false})

flag_df = pd.DataFrame(flag_stats)

plt.figure(figsize=(10, 5))
x = np.arange(len(flags))
width = 0.35
plt.bar(x - width/2, flag_df['rate_false'], width, label='Flag = 0', color='green', alpha=0.7)
plt.bar(x + width/2, flag_df['rate_true'], width, label='Flag = 1', color='red', alpha=0.7)
plt.xlabel('Weather Condition')
plt.ylabel('Accident Rate')
plt.title('Accident Rate by Weather Conditions')
plt.xticks(x, ['Hot (>30C)', 'Cold (<5C)', 'Windy (>15km/h)', 'Rainy', 'Humid (>80%)'])
plt.legend()
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig('figures/weather_flags.png')
plt.close()


# correlation
numeric_cols = ['temperature', 'humidity', 'precipitation', 'wind_speed', 
                'is_hot', 'is_cold', 'is_windy', 'is_rainy', 'is_humid', 'accident_occurred']
corr = accidents[numeric_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap='RdBu_r', center=0, fmt='.2f')
plt.title('Correlation Matrix')
plt.tight_layout()
plt.savefig('figures/correlation.png')
plt.close()


# time analysis
accidents['accident_datetime'] = pd.to_datetime(accidents['accident_datetime'])
accidents['hour'] = accidents['accident_datetime'].dt.hour
accidents['month'] = accidents['accident_datetime'].dt.month

hourly = accidents.groupby('hour')['accident_occurred'].mean()
monthly = accidents.groupby('month')['accident_occurred'].mean()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].bar(hourly.index, hourly.values)
axes[0].set_title('Accident Rate by Hour')
axes[0].set_xlabel('Hour')
axes[0].set_ylabel('Accident Rate')

axes[1].bar(monthly.index, monthly.values)
axes[1].set_title('Accident Rate by Month')
axes[1].set_xlabel('Month')
axes[1].set_ylabel('Accident Rate')

plt.savefig('figures/time_analysis.png')
plt.close()

print("Done")