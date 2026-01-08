"""
Streamlit Dashboard for Workplace Safety Analysis
MSc Data Science Project - December 2024
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle
from datetime import datetime

try:
    import pyodbc
    HAS_PYODBC = True
except ImportError:
    HAS_PYODBC = False

st.set_page_config(
    page_title="Occupational Safety Dashboard",
    page_icon="shield",
    layout="wide"
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 600;
        color: #2c3e50;
        text-align: center;
        padding-bottom: 0.5rem;
    }
    .subtitle {
        font-size: 1rem;
        color: #7f8c8d;
        text-align: center;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)


# ========== DATA LOADING ==========

DB_CONN_STR = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=(LocalDb)\\MSSQLLocalDB;"
    "DATABASE=ISGB_ISKAZASI_BUGRA;"
    "Trusted_Connection=yes"
)

@st.cache_data(ttl=3600)
def get_data():
    if HAS_PYODBC:
        try:
            conn = pyodbc.connect(DB_CONN_STR)
            data = pd.read_sql("SELECT * FROM dbo.ISGB_PROCESSED_DATA", conn)
            conn.close()
            data['accident_datetime'] = pd.to_datetime(data['accident_datetime'])
            return data, "database"
        except Exception:
            pass
    
    try:
        data = pd.read_csv('processed_data.csv')
        data['accident_datetime'] = pd.to_datetime(data['accident_datetime'])
        return data, "csv"
    except FileNotFoundError:
        return None, None

@st.cache_resource
def get_model():
    try:
        with open('models/best_model.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        return None

df, source = get_data()
model_bundle = get_model()


# Sidebar
st.sidebar.title("Navigation")
current_page = st.sidebar.radio(
    "Select Page:",
    ["Data Visualisation", "Model Performance", "Risk Prediction"]
)


# Data Visualisation Page
if current_page == "Data Visualisation":
    st.markdown('<p class="main-title">Data Visualisation</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Environmental Factors and Workplace Accidents</p>', unsafe_allow_html=True)
    
    if df is None:
        st.error("Data not available. Check database or file connection.")
        st.stop()
    
    # Prepare time columns
    df['hour'] = df['accident_datetime'].dt.hour
    df['day_of_week'] = df['accident_datetime'].dt.dayofweek
    df['month'] = df['accident_datetime'].dt.month
    df['year_month'] = df['accident_datetime'].dt.to_period('M').astype(str)
    
    # ROW 1: Accident rates by Hour, Day, Month
    st.subheader("Accident Rates by Time")
    
    time_col1, time_col2, time_col3 = st.columns(3)
    
    with time_col1:
        hourly_rates = df.groupby('hour')['accident_occurred'].mean() * 100
        fig_hour = px.bar(
            x=hourly_rates.index,
            y=hourly_rates.values,
            labels={'x': 'Hour', 'y': 'Accident Rate (%)'},
            title='By Hour',
            color=hourly_rates.values,
            color_continuous_scale='RdYlGn_r'
        )
        fig_hour.update_layout(coloraxis_showscale=False, showlegend=False)
        st.plotly_chart(fig_hour, use_container_width=True)
    
    with time_col2:
        day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        daily_rates = df.groupby('day_of_week')['accident_occurred'].mean() * 100
        fig_day = px.bar(
            x=daily_rates.index,
            y=daily_rates.values,
            labels={'x': 'Day', 'y': 'Accident Rate (%)'},
            title='By Day of Week',
            color=daily_rates.values,
            color_continuous_scale='RdYlGn_r'
        )
        fig_day.update_layout(
            xaxis=dict(tickvals=list(range(7)), ticktext=day_names),
            coloraxis_showscale=False, showlegend=False
        )
        st.plotly_chart(fig_day, use_container_width=True)
    
    with time_col3:
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        monthly_rates = df.groupby('month')['accident_occurred'].mean() * 100
        fig_month = px.bar(
            x=monthly_rates.index,
            y=monthly_rates.values,
            labels={'x': 'Month', 'y': 'Accident Rate (%)'},
            title='By Month',
            color=monthly_rates.values,
            color_continuous_scale='RdYlGn_r'
        )
        fig_month.update_layout(
            xaxis=dict(tickvals=list(range(1,13)), ticktext=month_names),
            coloraxis_showscale=False, showlegend=False
        )
        st.plotly_chart(fig_month, use_container_width=True)
    
    st.divider()
    
    # ROW 2: Correlation by Month
    st.subheader("Correlation with Accidents by Month")
    
    month_names_full = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                        'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    weather_vars = ['temperature', 'humidity', 'wind_speed', 'precipitation']
    
    monthly_corrs = []
    for m in range(1, 13):
        month_subset = df[df['month'] == m]
        if len(month_subset) > 10:
            for var in weather_vars:
                r = month_subset[var].corr(month_subset['accident_occurred'].astype(int))
                monthly_corrs.append({'Month': month_names_full[m-1], 'Month_num': m, 'Variable': var, 'Correlation': r})
    
    monthly_corr_df = pd.DataFrame(monthly_corrs)
    
    corr_col1, corr_col2, corr_col3, corr_col4 = st.columns(4)
    
    for idx, var in enumerate(weather_vars):
        var_data = monthly_corr_df[monthly_corr_df['Variable'] == var].sort_values('Month_num')
        fig_corr = px.bar(
            var_data, x='Month', y='Correlation',
            title=var.replace('_', ' ').title(),
            color='Correlation',
            color_continuous_scale='RdBu_r',
            range_color=[-0.4, 0.4]
        )
        fig_corr.update_layout(coloraxis_showscale=False, showlegend=False)
        fig_corr.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
        
        if idx == 0:
            with corr_col1:
                st.plotly_chart(fig_corr, use_container_width=True)
        elif idx == 1:
            with corr_col2:
                st.plotly_chart(fig_corr, use_container_width=True)
        elif idx == 2:
            with corr_col3:
                st.plotly_chart(fig_corr, use_container_width=True)
        else:
            with corr_col4:
                st.plotly_chart(fig_corr, use_container_width=True)
    
    st.divider()
    
    # ROW 3: Chronological trends
    st.subheader("Chronological Trends")
    
    # Monthly averages over time
    monthly_trends = df.groupby('year_month').agg({
        'temperature': 'mean',
        'humidity': 'mean',
        'wind_speed': 'mean',
        'accident_occurred': 'mean'
    }).reset_index()
    monthly_trends['accident_rate'] = monthly_trends['accident_occurred'] * 100
    
    trend_col1, trend_col2 = st.columns(2)
    
    with trend_col1:
        fig_temp_trend = go.Figure()
        fig_temp_trend.add_trace(go.Scatter(
            x=monthly_trends['year_month'], y=monthly_trends['temperature'],
            mode='lines+markers', name='Temperature',
            line=dict(color='#e74c3c')
        ))
        fig_temp_trend.update_layout(
            title='Temperature Over Time',
            xaxis_title='Month', yaxis_title='Temperature (C)',
            xaxis_tickangle=-45
        )
        st.plotly_chart(fig_temp_trend, use_container_width=True)
    
    with trend_col2:
        fig_acc_trend = go.Figure()
        fig_acc_trend.add_trace(go.Scatter(
            x=monthly_trends['year_month'], y=monthly_trends['accident_rate'],
            mode='lines+markers', name='Accident Rate',
            line=dict(color='#3498db')
        ))
        fig_acc_trend.update_layout(
            title='Accident Rate Over Time',
            xaxis_title='Month', yaxis_title='Accident Rate (%)',
            xaxis_tickangle=-45
        )
        st.plotly_chart(fig_acc_trend, use_container_width=True)
    
    trend_col3, trend_col4 = st.columns(2)
    
    with trend_col3:
        fig_hum_trend = go.Figure()
        fig_hum_trend.add_trace(go.Scatter(
            x=monthly_trends['year_month'], y=monthly_trends['humidity'],
            mode='lines+markers', name='Humidity',
            line=dict(color='#2ecc71')
        ))
        fig_hum_trend.update_layout(
            title='Humidity Over Time',
            xaxis_title='Month', yaxis_title='Humidity (%)',
            xaxis_tickangle=-45
        )
        st.plotly_chart(fig_hum_trend, use_container_width=True)
    
    with trend_col4:
        fig_wind_trend = go.Figure()
        fig_wind_trend.add_trace(go.Scatter(
            x=monthly_trends['year_month'], y=monthly_trends['wind_speed'],
            mode='lines+markers', name='Wind Speed',
            line=dict(color='#9b59b6')
        ))
        fig_wind_trend.update_layout(
            title='Wind Speed Over Time',
            xaxis_title='Month', yaxis_title='Wind Speed (km/h)',
            xaxis_tickangle=-45
        )
        st.plotly_chart(fig_wind_trend, use_container_width=True)
    
    st.divider()
    
    # ROW 4: Distribution plots
    st.subheader("Variable Distributions")
    
    dist_col1, dist_col2, dist_col3 = st.columns(3)
    
    with dist_col1:
        fig_temp = px.histogram(
            df, x='temperature', color='accident_occurred',
            barmode='overlay', opacity=0.7,
            color_discrete_map={True: '#e74c3c', False: '#27ae60'},
            labels={'temperature': 'Temperature (C)', 'accident_occurred': 'Accident'},
            title='Temperature Distribution'
        )
        fig_temp.update_layout(legend_title_text='Accident')
        st.plotly_chart(fig_temp, use_container_width=True)
    
    with dist_col2:
        fig_hum = px.histogram(
            df, x='humidity', color='accident_occurred',
            barmode='overlay', opacity=0.7,
            color_discrete_map={True: '#e74c3c', False: '#27ae60'},
            labels={'humidity': 'Humidity (%)', 'accident_occurred': 'Accident'},
            title='Humidity Distribution'
        )
        fig_hum.update_layout(legend_title_text='Accident')
        st.plotly_chart(fig_hum, use_container_width=True)
    
    with dist_col3:
        fig_wind = px.histogram(
            df, x='wind_speed', color='accident_occurred',
            barmode='overlay', opacity=0.7,
            color_discrete_map={True: '#e74c3c', False: '#27ae60'},
            labels={'wind_speed': 'Wind Speed (km/h)', 'accident_occurred': 'Accident'},
            title='Wind Speed Distribution'
        )
        fig_wind.update_layout(legend_title_text='Accident')
        st.plotly_chart(fig_wind, use_container_width=True)


# ========== PAGE: MODEL PERFORMANCE ==========

elif current_page == "Model Performance":
    st.markdown('<p class="main-title">Model Performance</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Comparing Machine Learning Models</p>', unsafe_allow_html=True)
    
    if model_bundle is None:
        st.error("Model data not available. Please run training.py first.")
        st.stop()
    
    all_models_data = model_bundle.get('all_models', {})
    
    if all_models_data:
        all_models = pd.DataFrame([
            {'Model': name, 'F1': data['f1'], 'Recall': data['recall']}
            for name, data in all_models_data.items()
        ])
    else:
        st.warning("Model comparison data not found in pickle.")
        st.stop()
    
    st.subheader("Model Comparison")
    
    perf_col1, perf_col2 = st.columns(2)
    
    with perf_col1:
        fig_f1 = px.bar(
            all_models.sort_values('F1', ascending=True),
            y='Model', x='F1', orientation='h',
            title='F1 Score Comparison',
            color='F1', color_continuous_scale='Viridis'
        )
        fig_f1.update_layout(coloraxis_showscale=False, height=280, xaxis=dict(range=[0.5, 1]))
        st.plotly_chart(fig_f1, use_container_width=True)
    
    with perf_col2:
        fig_recall = px.bar(
            all_models.sort_values('Recall', ascending=True),
            y='Model', x='Recall', orientation='h',
            title='Recall Comparison',
            color='Recall', color_continuous_scale='Plasma'
        )
        fig_recall.update_layout(coloraxis_showscale=False, height=280, xaxis=dict(range=[0.5, 1]))
        st.plotly_chart(fig_recall, use_container_width=True)
    
    st.divider()
    
    best_model_name = model_bundle.get('best_model_name', 'XGBoost_Tuned')
    st.subheader(f"Best Model: {best_model_name}")
    
    metrics_col, cm_col = st.columns([1, 1])
    
    with metrics_col:
        metrics = model_bundle.get('metrics', {})
        
        m1, m2 = st.columns(2)
        m1.metric("Accuracy", f"{metrics.get('accuracy', 0):.1%}")
        m2.metric("Precision", f"{metrics.get('precision', 0):.1%}")
        
        m3, m4 = st.columns(2)
        m3.metric("Recall", f"{metrics.get('recall', 0):.1%}")
        m4.metric("F1 Score", f"{metrics.get('f1', 0):.1%}")
        
    with cm_col:
        cm = model_bundle.get('confusion_matrix', [[0,0],[0,0]])
        confusion = np.array(cm)
        threshold = model_bundle.get('threshold', 0.40)
        
        cm_fig = px.imshow(
            confusion,
            labels={'x': 'Predicted', 'y': 'Actual', 'color': 'Count'},
            x=['No Accident', 'Accident'],
            y=['No Accident', 'Accident'],
            color_continuous_scale='Blues',
            text_auto=True
        )
        cm_fig.update_layout(title=f'Confusion Matrix (threshold={threshold})', height=350)
        st.plotly_chart(cm_fig, use_container_width=True)
    
    st.divider()
    
    st.subheader("Feature Importance")
    
    feature_importance = model_bundle.get('feature_importance', None)
    
    if feature_importance:
        feat_imp = pd.DataFrame(feature_importance)
        feat_imp = feat_imp.sort_values('importance', ascending=True).tail(10)
        
        imp_chart = px.bar(
            feat_imp, y='feature', x='importance', orientation='h',
            color='importance', color_continuous_scale='Viridis',
            title='Top 10 Features by Importance'
        )
        imp_chart.update_layout(coloraxis_showscale=False, height=380)
        st.plotly_chart(imp_chart, use_container_width=True)
    else:
        st.warning("Feature importance data not found.")
    
    st.divider()
    
    # ROC and PR Curves
    st.subheader("ROC and Precision-Recall Curves")
    
    roc_data = model_bundle.get('roc_data', None)
    pr_data = model_bundle.get('pr_data', None)
    
    curve_col1, curve_col2 = st.columns(2)
    
    with curve_col1:
        if roc_data and best_model_name in roc_data:
            fig_roc = go.Figure()
            data = roc_data[best_model_name]
            auc_val = all_models_data.get(best_model_name, {}).get('auc', 0)
            fig_roc.add_trace(go.Scatter(
                x=data['fpr'], y=data['tpr'],
                mode='lines', name=f"{best_model_name} (AUC={auc_val:.3f})",
                line=dict(color='#3498db', width=2)
            ))
            fig_roc.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                mode='lines', name='Random',
                line=dict(color='gray', dash='dash')
            ))
            fig_roc.update_layout(
                title=f'ROC Curve - {best_model_name}',
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate',
                height=400
            )
            st.plotly_chart(fig_roc, use_container_width=True)
        else:
            st.warning("ROC data not found.")
    
    with curve_col2:
        if pr_data and best_model_name in pr_data:
            fig_pr = go.Figure()
            data = pr_data[best_model_name]
            fig_pr.add_trace(go.Scatter(
                x=data['recall'], y=data['precision'],
                mode='lines', name=best_model_name,
                line=dict(color='#e74c3c', width=2)
            ))
            fig_pr.update_layout(
                title=f'Precision-Recall Curve - {best_model_name}',
                xaxis_title='Recall',
                yaxis_title='Precision',
                height=400
            )
            st.plotly_chart(fig_pr, use_container_width=True)
        else:
            st.warning("PR data not found.")


# ========== PAGE: RISK PREDICTION ==========

elif current_page == "Risk Prediction":
    st.markdown('<p class="main-title">Risk Prediction</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Estimate Accident Probability Based on Current Conditions</p>', unsafe_allow_html=True)
    
    input_left, input_right = st.columns(2)
    
    with input_left:
        st.subheader("Weather Conditions")
        temp_input = st.slider("Temperature (C)", -10.0, 45.0, 20.0, step=0.5)
        humid_input = st.slider("Humidity (%)", 0.0, 100.0, 50.0, step=1.0)
        wind_input = st.slider("Wind Speed (km/h)", 0.0, 40.0, 10.0, step=0.5)
        precip_input = st.slider("Precipitation (mm)", 0.0, 10.0, 0.0, step=0.1)
    
    with input_right:
        st.subheader("Time Information")
        hour_input = st.slider("Hour of Day", 8, 15, 12)
        
        day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        dow_input = st.selectbox("Day of Week", range(7), format_func=lambda x: day_names[x])
        
        month_names = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
        month_input = st.selectbox("Month", range(1, 13), format_func=lambda x: month_names[x-1], index=5)
    
    st.divider()
    
    predict_clicked = st.button("Calculate Risk", type="primary", use_container_width=True)
    
    if predict_clicked:
        hot_flag = 1 if temp_input > 30 else 0
        cold_flag = 1 if temp_input < 5 else 0
        windy_flag = 1 if wind_input > 15 else 0
        rainy_flag = 1 if precip_input > 0 else 0
        humid_flag = 1 if humid_input > 80 else 0
        weekend_flag = 1 if dow_input >= 5 else 0
        
        risk_pct = None
        
        if model_bundle is not None:
            try:
                mdl = model_bundle['model']
                scaler = model_bundle['scaler']
                feature_names = model_bundle['features']
                
                input_dict = {
                    'temperature': temp_input,
                    'humidity': humid_input,
                    'precipitation': precip_input,
                    'wind_speed': wind_input,
                    'is_hot': hot_flag,
                    'is_cold': cold_flag,
                    'is_windy': windy_flag,
                    'is_rainy': rainy_flag,
                    'is_humid': humid_flag,
                    'hour': hour_input,
                    'day_of_week': dow_input,
                    'month': month_input,
                    'is_weekend': weekend_flag
                }
                
                input_df = pd.DataFrame([input_dict])
                
                for feat in feature_names:
                    if feat not in input_df.columns:
                        input_df[feat] = 0
                input_df = input_df[feature_names]
                
                scaled = scaler.transform(input_df)
                prob = mdl.predict_proba(scaled)[0][1]
                risk_pct = prob * 100
                
            except Exception as e:
                st.warning(f"Model prediction failed: {e}")
                risk_pct = None
        
        if risk_pct is None:
            # Fallback based on actual data patterns
            risk_pct = 60.0  # Base accident rate from data
            risk_pct += abs(temp_input - 20) * 0.5  # Distance from 20C matters (both hot and cold)
            if wind_input > 15:
                risk_pct += (wind_input - 15) * 1.0  # Wind above 15 km/h increases risk
            risk_pct -= (humid_input - 50) * 0.1  # Humidity slightly protective
            risk_pct = max(20, min(95, risk_pct))  # Keep in realistic range
        
        st.divider()
        st.subheader("Risk Assessment Result")
        
        _, gauge_col, _ = st.columns([1, 2, 1])
        
        with gauge_col:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_pct,
                number={'suffix': '%', 'font': {'size': 42}},
                title={'text': 'Risk Score'},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': '#2c3e50'},
                    'steps': [
                        {'range': [0, 50], 'color': '#27ae60'},
                        {'range': [50, 70], 'color': '#f39c12'},
                        {'range': [70, 100], 'color': '#e74c3c'}
                    ],
                    'threshold': {
                        'line': {'color': 'red', 'width': 3},
                        'thickness': 0.8,
                        'value': 70
                    }
                }
            ))
            gauge.update_layout(height=320)
            st.plotly_chart(gauge, use_container_width=True)
        
        if risk_pct < 50:
            st.success(f"**Low Risk ({risk_pct:.1f}%)**")
        elif risk_pct < 70:
            st.warning(f"**Moderate Risk ({risk_pct:.1f}%)**")
        else:
            st.error(f"**High Risk ({risk_pct:.1f}%)**")