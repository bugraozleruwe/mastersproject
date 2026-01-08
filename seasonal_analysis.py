# Ismet Bugra Ozler - 25002059
# Seasonal analysis

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pyodbc
import os

conn = pyodbc.connect("DRIVER={ODBC Driver 17 for SQL Server};SERVER=(LocalDb)\\MSSQLLocalDB;DATABASE=ISGB_ISKAZASI_BUGRA;Trusted_Connection=yes")
accidents = pd.read_sql("SELECT * FROM dbo.ISGB_PROCESSED_DATA", conn)
conn.close()

accidents['accident_datetime'] = pd.to_datetime(accidents['accident_datetime'])
accidents['month'] = accidents['accident_datetime'].dt.month

def get_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    else:
        return 'Fall'

accidents['season'] = accidents['month'].apply(get_season)

plt.style.use('seaborn-v0_8-whitegrid')
os.makedirs("seasonal_figures/", exist_ok=True)

seasons = ['Winter', 'Spring', 'Summer', 'Fall']


# accident rate by season
rates = [accidents[accidents['season']==s]['accident_occurred'].mean() for s in seasons]
plt.figure(figsize=(8, 5))
plt.bar(seasons, rates)
plt.title('Accident Rate by Season')
plt.ylabel('Accident Rate')
plt.ylim(0, 0.7)
for i, rate in enumerate(rates):
    plt.text(i, rate + 0.02, f'{rate:.1%}', ha='center')
plt.savefig('seasonal_figures/accident_rate_by_season.png')
plt.close()


# correlation heatmaps for each season
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
axes = axes.flatten()

variables = ['temperature', 'humidity', 'wind_speed', 'precipitation', 'accident_occurred']

for i, season in enumerate(seasons):
    season_df = accidents[accidents['season'] == season][variables]
    corr = season_df.corr()
    sns.heatmap(corr, annot=True, cmap='RdBu_r', center=0, fmt='.2f', ax=axes[i])
    axes[i].set_title(f'{season} (n={len(accidents[accidents["season"]==season])})')

plt.tight_layout()
plt.savefig('seasonal_figures/correlation_by_season.png')
plt.close()


# temperature by season
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for i, season in enumerate(seasons):
    season_df = accidents[accidents['season'] == season]
    
    no_acc = season_df[season_df['accident_occurred']==0]['temperature']
    acc = season_df[season_df['accident_occurred']==1]['temperature']
    
    axes[i].hist(no_acc, bins=20, alpha=0.6, label='No Accident', color='green')
    axes[i].hist(acc, bins=20, alpha=0.6, label='Accident', color='red')
    axes[i].set_title(f'{season} - Temperature')
    axes[i].set_xlabel('Temperature (C)')
    axes[i].set_ylabel('Frequency')
    axes[i].legend()
    
    r = season_df['temperature'].corr(season_df['accident_occurred'])
    axes[i].text(0.95, 0.95, f'r = {r:.3f}', transform=axes[i].transAxes, 
                 ha='right', va='top', bbox=dict(boxstyle='round', facecolor='wheat'))

plt.tight_layout()
plt.savefig('seasonal_figures/temperature_by_season.png')
plt.close()


#humidity by season
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for i, season in enumerate(seasons):
    season_df = accidents[accidents['season'] == season]
    
    no_acc = season_df[season_df['accident_occurred']==0]['humidity']
    acc = season_df[season_df['accident_occurred']==1]['humidity']
    
    axes[i].hist(no_acc, bins=20, alpha=0.6, label='No Accident', color='green')
    axes[i].hist(acc, bins=20, alpha=0.6, label='Accident', color='red')
    axes[i].set_title(f'{season} - Humidity')
    axes[i].set_xlabel('Humidity (%)')
    axes[i].set_ylabel('Frequency')
    axes[i].legend()
    
    r = season_df['humidity'].corr(season_df['accident_occurred'])
    axes[i].text(0.95, 0.95, f'r = {r:.3f}', transform=axes[i].transAxes,
                 ha='right', va='top', bbox=dict(boxstyle='round', facecolor='wheat'))

plt.tight_layout()
plt.savefig('seasonal_figures/humidity_by_season.png')
plt.close()


# wind speed by season
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for i, season in enumerate(seasons):
    season_df = accidents[accidents['season'] == season]
    
    no_acc = season_df[season_df['accident_occurred']==0]['wind_speed']
    acc = season_df[season_df['accident_occurred']==1]['wind_speed']
    
    axes[i].hist(no_acc, bins=20, alpha=0.6, label='No Accident', color='green')
    axes[i].hist(acc, bins=20, alpha=0.6, label='Accident', color='red')
    axes[i].set_title(f'{season} - Wind Speed')
    axes[i].set_xlabel('Wind Speed (km/h)')
    axes[i].set_ylabel('Frequency')
    axes[i].legend()
    
    r = season_df['wind_speed'].corr(season_df['accident_occurred'])
    axes[i].text(0.95, 0.95, f'r = {r:.3f}', transform=axes[i].transAxes,
                 ha='right', va='top', bbox=dict(boxstyle='round', facecolor='wheat'))

plt.tight_layout()
plt.savefig('seasonal_figures/wind_by_season.png')
plt.close()


# boxplots
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

accidents.boxplot(column='temperature', by=['season', 'accident_occurred'], ax=axes[0, 0])
axes[0, 0].set_title('Temperature')
axes[0, 0].set_xlabel('')

accidents.boxplot(column='humidity', by=['season', 'accident_occurred'], ax=axes[0, 1])
axes[0, 1].set_title('Humidity')
axes[0, 1].set_xlabel('')

accidents.boxplot(column='wind_speed', by=['season', 'accident_occurred'], ax=axes[1, 0])
axes[1, 0].set_title('Wind Speed')
axes[1, 0].set_xlabel('')

accidents.boxplot(column='precipitation', by=['season', 'accident_occurred'], ax=axes[1, 1])
axes[1, 1].set_title('Precipitation')
axes[1, 1].set_xlabel('')

plt.suptitle('')
plt.tight_layout()
plt.savefig('seasonal_figures/boxplots.png')
plt.close()


# correlation comparison
variables = ['temperature', 'humidity', 'wind_speed', 'precipitation']
corr_data = []

for season in seasons:
    season_df = accidents[accidents['season'] == season]
    for var in variables:
        c = season_df[var].corr(season_df['accident_occurred'])
        corr_data.append({'Season': season, 'Variable': var, 'Correlation': c})

corr_df = pd.DataFrame(corr_data)

plt.figure(figsize=(10, 6))
x = np.arange(len(variables))
width = 0.2

for i, season in enumerate(seasons):
    vals = corr_df[corr_df['Season'] == season]['Correlation'].values
    plt.bar(x + i*width, vals, width, label=season)

plt.xlabel('Variable')
plt.ylabel('Correlation with Accident')
plt.title('Correlation Comparison by Season')
plt.xticks(x + width*1.5, variables)
plt.legend()
plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
plt.tight_layout()
plt.savefig('seasonal_figures/correlation_comparison.png')
plt.close()


# monthly with season colors
monthly = accidents.groupby('month')['accident_occurred'].mean()

plt.figure(figsize=(10, 5))
plt.bar(monthly.index, monthly.values)
plt.title('Accident Rate by Month')
plt.xlabel('Month')
plt.ylabel('Accident Rate')
plt.xticks(range(1, 13), ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
plt.savefig('seasonal_figures/monthly_rate.png')
plt.close()


# summary table
summary_data = []
for season in seasons:
    season_df = accidents[accidents['season'] == season]
    summary_data.append({
        'Season': season,
        'N': len(season_df),
        'Accident Rate': f"{season_df['accident_occurred'].mean():.1%}",
        'Temp Corr': f"{season_df['temperature'].corr(season_df['accident_occurred']):.3f}",
        'Humidity Corr': f"{season_df['humidity'].corr(season_df['accident_occurred']):.3f}",
        'Wind Corr': f"{season_df['wind_speed'].corr(season_df['accident_occurred']):.3f}",
    })

summary_df = pd.DataFrame(summary_data)

fig, ax = plt.subplots(figsize=(10, 3))
ax.axis('off')
table = ax.table(cellText=summary_df.values, colLabels=summary_df.columns, 
                 cellLoc='center', loc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.5)
plt.title('Seasonal Summary', fontweight='bold', y=0.8)
plt.savefig('seasonal_figures/summary_table.png', bbox_inches='tight')
plt.close()

print("Done")