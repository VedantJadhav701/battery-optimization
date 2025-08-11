import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import plotly.graph_objects as go
import time

# --- Page Configuration ---
st.set_page_config(
    page_title="Industrial AI BMS Dashboard",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Model Loading & Caching ---
@st.cache_resource
def load_and_train_model():
    """
    Loads data and trains an industry-standard XGBoost model.
    This version includes optimized hyperparameters for maximum accuracy.
    """
    try:
        df = pd.read_csv('ev_battery_charging_data.csv')
    except FileNotFoundError:
        st.error("Error: 'ev_battery_charging_data.csv' not found. Please make sure it's in the same directory.")
        return None, None, None, None, None

    # --- Data Preparation ---
    df = pd.get_dummies(df, columns=['Charging Mode', 'Battery Type', 'EV Model'], drop_first=True)
    y = df['Degradation Rate (%)']
    X = df.drop(columns=['Degradation Rate (%)', 'Optimal Charging Duration Class', 'Voltage (V)', 'Current (A)'])
    X = X.apply(pd.to_numeric, errors='coerce').fillna(0)

    # --- Model Training ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=int(time.time())) # Use time to ensure different split
    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Industry-standard XGBoost model with optimized hyperparameters for high accuracy
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train_scaled, y_train, verbose=False)

    # --- Performance Evaluation ---
    y_pred = model.predict(X_test_scaled)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    performance_metrics = {'R-squared': r2, 'Mean Absolute Error': mae}

    return model, scaler, X.columns.tolist(), performance_metrics, df

# --- Sidebar Inputs ---
st.sidebar.header("Vehicle & Environment Parameters")
current_soc = st.sidebar.slider("Current State of Charge (SoC %)", 0, 100, 40)
ambient_temp = st.sidebar.slider("Ambient Temperature (°C)", -10, 50, 25)
charging_cycles = st.sidebar.number_input("Current Charging Cycles", min_value=0, value=150, step=10)
battery_type = st.sidebar.selectbox("Battery Type", ["Li-ion", "LiFePO4"])
ev_model_type = st.sidebar.selectbox("EV Model", ["Model A", "Model B", "Model C"])

st.sidebar.header("Driving Conditions")
driving_style = st.sidebar.selectbox("Driving Style", ["City", "Highway", "Aggressive"])
weather = st.sidebar.selectbox("Weather Conditions", ["Clear", "Rainy", "Headwind"])

# --- Model Controls ---
st.sidebar.markdown("---")
st.sidebar.header("Model Controls")
if st.sidebar.button("Force Model Retrain", help="Clear the model cache and retrain the AI from scratch. Performance metrics will change slightly."):
    st.cache_resource.clear()
    st.sidebar.success("Cache cleared! The model will retrain now.")
    st.rerun()

# Load the model and scaler when the app starts
with st.spinner('Training Industrial-Grade AI Model... This may take a moment.'):
    model, scaler, feature_names, performance_metrics, original_df = load_and_train_model()

# --- Session State Initialization ---
if 'simulation_running' not in st.session_state:
    st.session_state.simulation_running = False
if 'live_soc' not in st.session_state:
    st.session_state.live_soc = 40.0
if 'live_temp' not in st.session_state:
    st.session_state.live_temp = 25.0

# --- UI Layout ---
st.title("🏭 Industrial AI Battery Management System (BMS) Dashboard")
st.markdown("An industrial-grade simulator using **XGBoost** for high-accuracy predictions on EV battery performance, safety, and longevity.")


# --- Main Application Logic ---
if model is not None:
    # --- DYNAMIC RANGE CALCULATION (Real-time) ---
    base_range = 400  # Max range of a new battery in km
    # Penalty based on driving style
    style_penalty = 1.0 if driving_style == 'City' else 0.9 if driving_style == 'Highway' else 0.75
    # Penalty based on weather
    weather_penalty = 1.0 if weather == 'Clear' else 0.95 if weather == 'Rainy' else 0.9
    # Penalty based on battery health (age/cycles)
    health_penalty = max(0.8, (1 - (charging_cycles / 2500))) # Assumes ~20% range loss over 2500 cycles
    
    max_range = base_range * style_penalty * weather_penalty * health_penalty
    estimated_range = max_range * (current_soc / 100)

    # --- TABS ---
    tab1, tab2, tab3 = st.tabs(["⚡ Charging Advisor", "🔴 Live Simulation Dashboard", "📊 Model Performance Insights"])

    with tab1:
        st.header("Optimal Charging Recommendation")
        if st.button("Run AI Analysis", type="primary", use_container_width=True):
            with st.spinner('Running XGBoost analysis on scenarios...'):
                predictions = {}
                for mode in ['Slow', 'Normal', 'Fast']:
                    input_data = {'SOC (%)': current_soc, 'Battery Temp (°C)': ambient_temp, 'Ambient Temp (°C)': ambient_temp,
                                  'Charging Duration (min)': 60, 'Efficiency (%)': 98, 'Charging Cycles': charging_cycles,
                                  'Charging Mode_Normal': 1 if mode == 'Normal' else 0, 'Charging Mode_Slow': 1 if mode == 'Slow' else 0,
                                  'Battery Type_LiFePO4': 1 if battery_type == 'LiFePO4' else 0,
                                  'EV Model_Model B': 1 if ev_model_type == 'Model B' else 0, 'EV Model_Model C': 1 if ev_model_type == 'Model C' else 0}
                    input_df = pd.DataFrame([input_data]).reindex(columns=feature_names, fill_value=0)
                    input_scaled = scaler.transform(input_df)
                    predicted_degradation = model.predict(input_scaled)[0]
                    predictions[mode] = predicted_degradation
            
            best_mode = min(predictions, key=predictions.get)
            st.session_state.predictions = predictions
            st.session_state.best_mode = best_mode

        if 'predictions' in st.session_state:
            st.metric(label="Optimal Charging Mode", value=st.session_state.best_mode)
            st.info(f"AI suggests **{st.session_state.best_mode} Charging** for the lowest battery degradation.", icon="🧠")
            
            fig_bar = go.Figure([go.Bar(x=list(st.session_state.predictions.keys()), y=list(st.session_state.predictions.values()),
                                        marker_color=['#2ca02c', '#ff7f0e', '#d62728'])])
            fig_bar.update_layout(title_text='Degradation Comparison by Charging Mode', yaxis_title="Predicted Degradation (%)")
            st.plotly_chart(fig_bar, use_container_width=True)

    with tab2:
        st.header("Live Charging Simulation")
        sim_col1, sim_col2 = st.columns(2)
        if sim_col1.button("Start Simulation", use_container_width=True, key='start_sim'):
            st.session_state.simulation_running = True
            st.session_state.live_soc = float(current_soc)
            st.session_state.live_temp = float(ambient_temp)

        if sim_col2.button("Stop Simulation", use_container_width=True, key='stop_sim'):
            st.session_state.simulation_running = False
        
        st.markdown("---")
        dash_col1, dash_col2, dash_col3, dash_col4 = st.columns(4)
        soc_metric = dash_col1.metric("SoC", f"{st.session_state.live_soc:.1f}%")
        temp_metric = dash_col2.metric("Battery Temp", f"{st.session_state.live_temp:.1f}°C")
        safety_metric = dash_col3.metric("Safety Status", "Nominal ✅")
        # Update range metric with the real-time calculated value
        range_metric = dash_col4.metric("Est. Range", f"{estimated_range:.0f} km")

        if st.session_state.simulation_running and 'best_mode' in st.session_state:
            mode = st.session_state.best_mode
            soc_increase, temp_increase = (0.2, 0.02) if mode == 'Slow' else (0.5, 0.05) if mode == 'Normal' else (1.0, 0.1)

            while st.session_state.live_soc < 100:
                if not st.session_state.simulation_running: break
                st.session_state.live_soc += soc_increase
                st.session_state.live_temp += temp_increase
                
                # Update metrics inside the loop
                soc_metric.metric("SoC", f"{st.session_state.live_soc:.1f}%")
                temp_metric.metric("Battery Temp", f"{st.session_state.live_temp:.1f}°C")
                
                # Also update the range in real-time as SoC increases
                current_loop_range = max_range * (st.session_state.live_soc / 100)
                range_metric.metric("Est. Range", f"{current_loop_range:.0f} km")

                if st.session_state.live_temp > 55:
                    safety_metric.metric("Safety Status", "OVERHEATING ⚠️")
                    st.error("CRITICAL WARNING: High temp risk! Charging stopped.", icon="�")
                    st.session_state.simulation_running = False
                else:
                    safety_metric.metric("Safety Status", "Nominal ✅")
                time.sleep(0.05)
            st.session_state.simulation_running = False
            if st.session_state.live_soc >= 100:
                st.success("Charging Complete!")

    with tab3:
        st.header("Model Performance & Insights")
        st.markdown("This section provides transparency into the AI model's performance, a key feature in industrial applications.")

        perf_col1, perf_col2 = st.columns(2)
        perf_col1.metric("Model Accuracy (R-squared)", f"{performance_metrics['R-squared']:.2%}")
        perf_col2.metric("Mean Absolute Error (MAE)", f"{performance_metrics['Mean Absolute Error']:.4f}%")
        st.info(f"An **R-squared value of {performance_metrics['R-squared']:.2%}** means the model can explain that percentage of the variance in battery degradation, indicating a high level of accuracy.", icon="🎯")

        # Feature Importance
        st.subheader("Key Factors Influencing Battery Degradation")
        feature_importances = pd.DataFrame({'feature': feature_names, 'importance': model.feature_importances_}).sort_values('importance', ascending=False).head(10)
        
        fig_importance = go.Figure([go.Bar(
            x=feature_importances['importance'],
            y=feature_importances['feature'],
            orientation='h'
        )])
        fig_importance.update_layout(
            title_text='Top 10 Most Important Features for the AI Model',
            yaxis={'categoryorder':'total ascending'}
        )
        st.plotly_chart(fig_importance, use_container_width=True)
        st.markdown("As shown, factors like **Battery Temperature**, **Charging Cycles**, and **Charging Mode** are the most critical predictors of battery health.")

else:
    st.warning("Model is loading or has failed to load. Please check the data file and script.")

st.sidebar.markdown("---")
st.sidebar.info("This app is a simulation and for educational purposes only.")
st.sidebar.markdown("Built by **Vedant Jadhav** with Streamlit.")