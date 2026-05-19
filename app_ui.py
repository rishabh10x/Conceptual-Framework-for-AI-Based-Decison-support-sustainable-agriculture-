import streamlit as st
import requests
import pandas as pd
import plotly.express as px # ADD THIS IMPORT AT THE TOP!

st.set_page_config(page_title="EcoAgri AI", page_icon="🌱", layout="wide")
BACKEND_URL = "http://127.0.0.1:8000"

st.title("🌱 EcoAgri: AI-Driven Precision Agriculture")
st.markdown("Enterprise-Grade Decision Support System Architecture")

# Create Three Tabs for our Three Modules
tab1, tab2, tab3, tab4 = st.tabs(["🚜 Crop Optimization", "🔬 Disease Diagnosis", "💧 Smart Irrigation", "📈 Corporate Analytics Dashboard"])

# ==========================================
# TAB 1: CROP OPTIMIZATION (Existing Code)
# ==========================================
with tab1:
    col1, col2 = st.columns([1, 2], gap="large")
    with col1:
        st.header("📍 Telemetry Inputs")
        city = st.text_input("Enter City Code/Name:", "Delhi")
        if st.button("Sync Weather API"):
            try:
                res = requests.get(f"{BACKEND_URL}/weather/{city}")
                if res.status_code == 200:
                    data = res.json()
                    st.session_state['temp'] = data['temp']
                    st.session_state['hum'] = data['humidity']
                    st.success(f"✅ Secure Sync: {data['temp']}°C")
                else:
                    st.error("City not found.")
            except:
                st.error("Backend Server Offline.")
        st.divider()
        N = st.slider('Nitrogen (N)', 0.0, 150.0, 70.0)
        P = st.slider('Phosphorus (P)', 0.0, 150.0, 50.0)
        K = st.slider('Potassium (K)', 0.0, 210.0, 40.0)
        pH = st.slider('pH Level', 0.0, 14.0, 6.5)

    with col2:
        st.header("📊 AI Diagnostic Engine")
        temp = st.number_input("Ambient Temperature (°C)", value=st.session_state.get('temp', 25.0))
        rain = st.number_input("Expected Rainfall (mm)", value=100.0)

        if st.button("🚀 Execute Neural Analysis", use_container_width=True):
            payload = {"N": N, "P": P, "K": K, "pH": pH, "rainfall": rain, "temperature": temp}
            
            with st.spinner("Processing telemetry..."):
                try:
                    res = requests.post(f"{BACKEND_URL}/predict", json=payload)
                    if res.status_code == 200:
                        result = res.json()
                        st.success(f"### Optimal Sustainable Crop: **{result['recommended_crop']}**")
                        
                        # Reverted back to the sleek enterprise metrics!
                        m1, m2, m3 = st.columns(3)
                        m1.metric("Model Confidence", result.get("confidence", "High"))
                        m2.metric("Sustainability Tier", result.get("sustainability_tier", "A+"))
                        m3.metric("System Latency", f"{res.elapsed.total_seconds() * 1000:.0f} ms")
                except requests.exceptions.ConnectionError:
                    st.error("Backend Engine Unreachable.")

# ==========================================
# TAB 2: COMPUTER VISION (New Code)
# ==========================================
with tab2:
    st.header("🔬 Computer Vision: Plant Pathology")
    st.markdown("Upload a high-resolution image of a plant leaf for immediate neural network analysis.")
    
    uploaded_file = st.file_uploader("Choose a leaf image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        # Display the uploaded image
        st.image(uploaded_file, caption="Uploaded Leaf Image", width=400)
        
        if st.button("🔍 Scan for Pathogens"):
            with st.spinner("Initializing Convolutional Neural Network..."):
                try:
                    # Send the image file securely to FastAPI
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    res = requests.post(f"{BACKEND_URL}/diagnose", files=files)
                    
                    if res.status_code == 200:
                        data = res.json()
                        st.error(f"**Detected Pathology:** {data['diagnosis']}")
                        st.success(f"**Recommended Action:** {data['treatment_plan']}")
                        st.info(f"**AI Confidence Score:** {data['ai_confidence']}")
                    else:
                        st.error("Error analyzing image.")
                except requests.exceptions.ConnectionError:
                    st.error("Backend Engine Unreachable.")

# ==========================================
# TAB 3: SMART IRRIGATION (HYBRID ET ENGINE)
# ==========================================
with tab3:
    st.header("💧 Resource Optimization: Smart Irrigation")
    st.markdown("Calculates Net Irrigation Requirement (NIR) via the **FAO-56 Penman-Monteith Equation**.")
    
    # NOVELTY: The Hybrid Toggle
    data_source = st.radio("Select Telemetry Source:", ["📡 Live API Satellite Data", "💾 Upload Physical Sensor Data (CSV)"], horizontal=True)
    
    col_ir1, col_ir2 = st.columns([1, 1], gap="large")
    
    with col_ir1:
        st.subheader("Current Field Telemetry")
        current_crop = st.selectbox("Active Crop", ["Wheat", "Rice", "Maize", "Cotton", "Tomato"])
        soil_moisture = st.slider("Current Soil Moisture (%)", 0.0, 100.0, 45.0)
        
        st.divider()
        
        if data_source == "📡 Live API Satellite Data":
            is_hardware = False
            st.subheader("📡 Live Satellite Forecast (24h)")
            city_irrigation = st.text_input("Farm Location:", "Delhi", key="irrigation_city")
            
            if st.button("Sync Satellite Forecast"):
                try:
                    res = requests.get(f"{BACKEND_URL}/forecast/{city_irrigation}")
                    if res.status_code == 200:
                        data = res.json()
                        st.session_state['forecast_rain'] = data['expected_rainfall_mm']
                        st.session_state['forecast_temp'] = data['forecast_max_temp']
                        st.session_state['forecast_hum'] = data['forecast_humidity']
                        st.session_state['forecast_wind'] = data['forecast_wind_speed']
                        st.success(f"✅ Weather Radar Synced!")
                    else:
                        st.error("Location not found.")
                except:
                    st.error("Backend Server Offline.")
            
            forecast_temp = st.number_input("Forecasted Max Temp (°C)", value=st.session_state.get('forecast_temp', 32.0))
            forecast_hum = st.number_input("Average Humidity (%)", value=st.session_state.get('forecast_hum', 60.0))
            forecast_wind = st.number_input("Wind Speed (m/s)", value=st.session_state.get('forecast_wind', 2.5))
            forecast_rain = st.number_input("Forecasted Rainfall (mm)", value=st.session_state.get('forecast_rain', 0.0))
            solar_rad = 15.0 # API Default Approximation for Radiation
            
        else:
            is_hardware = True
            st.subheader("💾 Hardware Sensor Override")
            st.info("Upload a CSV from physical farm sensors (Columns required: Temp, Humidity, WindSpeed, SolarRad, Rainfall)")
            uploaded_csv = st.file_uploader("Upload Sensor Logs", type=["csv"])
            
            if uploaded_csv is not None:
                # Simulating reading the CSV data
                df_sensors = pd.read_csv(uploaded_csv)
                st.success("✅ High-Precision Hardware Data Loaded!")
                # Grab the latest row of data
                forecast_temp = float(df_sensors['Temp'].iloc[-1]) if 'Temp' in df_sensors else 30.0
                forecast_hum = float(df_sensors['Humidity'].iloc[-1]) if 'Humidity' in df_sensors else 50.0
                forecast_wind = float(df_sensors['WindSpeed'].iloc[-1]) if 'WindSpeed' in df_sensors else 3.0
                solar_rad = float(df_sensors['SolarRad'].iloc[-1]) if 'SolarRad' in df_sensors else 20.0
                forecast_rain = float(df_sensors['Rainfall'].iloc[-1]) if 'Rainfall' in df_sensors else 0.0
                st.write(f"**Loaded Values:** Temp: {forecast_temp}°C | Wind: {forecast_wind}m/s | Solar: {solar_rad} MJ/m²")
            else:
                forecast_temp, forecast_hum, forecast_wind, forecast_rain, solar_rad = 30.0, 50.0, 3.0, 0.0, 20.0

    with col_ir2:
        st.subheader("💧 AI Irrigation Command")
        
        if st.button("Calculate Water Requirements", use_container_width=True):
            payload = {
                "soil_moisture": soil_moisture, "forecast_rain": forecast_rain, 
                "temperature": forecast_temp, "humidity": forecast_hum,
                "wind_speed": forecast_wind, "solar_rad": solar_rad,
                "crop_type": current_crop, "is_hardware_data": is_hardware
            }
            
            with st.spinner("Running FAO-56 Penman-Monteith Model..."):
                res = requests.post(f"{BACKEND_URL}/irrigate", json=payload)
                if res.status_code == 200:
                    data = res.json()
                    st.success(f"### **Command:** {data['action']}")
                    st.info(f"**Hydro-Dynamics:** {data['justification']}")
                    
                    st.markdown("#### 🔬 Thermodynamic ET Metrics")
                    e1, e2, e3 = st.columns(3)
                    e1.metric("Reference ET (ET0)", f"{data['et_metrics']['ET0']} mm/day")
                    e2.metric("Crop Req (ETc)", f"{data['et_metrics']['ETc']} mm/day")
                    e3.metric("Net Req (NIR)", f"{data['et_metrics']['NIR']} mm")
                    
                    st.metric(label="Estimated Resource Conservation", value=data['water_saved_estimate'], delta="Sustainable Target Achieved")

# ==========================================
# TAB 4: CORPORATE ANALYTICS DASHBOARD
# ==========================================
with tab4:
    st.header("📈 Enterprise Telemetry & Analytics")
    st.markdown("Real-time database visualization of global farming telemetry.")
    
    if st.button("🔄 Refresh Database Metrics"):
        try:
            res = requests.get(f"{BACKEND_URL}/analytics/history")
            if res.status_code == 200:
                history_data = res.json()
                
                if len(history_data) > 0:
                    # Convert database JSON into a Pandas DataFrame for easy graphing
                    df = pd.DataFrame(history_data)
                    # Clean up the timestamp for the corporate view
                    df['timestamp'] = pd.to_datetime(df['timestamp']).dt.strftime('%Y-%m-%d %H:%M')
                    
                    # --- TOP ROW: SAAS METRICS ---
                    st.subheader("System Usage Overview")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total AI Predictions Logged", len(df))
                    m2.metric("Most Recommended Crop", df['recommended_crop'].mode()[0])
                    m3.metric("Average Soil pH Processed", f"{df['ph_level'].mean():.2f}")
                    
                    st.divider()
                    
                    # --- MIDDLE ROW: INTERACTIVE GRAPHS (PLOTLY) ---
                    col_graph1, col_graph2 = st.columns(2)
                    
                    with col_graph1:
                        # Pie chart of all crops recommended
                        crop_counts = df['recommended_crop'].value_counts().reset_index()
                        crop_counts.columns = ['Crop', 'Count']
                        fig_pie = px.pie(crop_counts, names='Crop', values='Count', title="AI Crop Recommendation Distribution", hole=0.4)
                        st.plotly_chart(fig_pie, use_container_width=True)
                        
                    with col_graph2:
                        # Scatter plot showing NPK levels for different predictions
                        fig_scatter = px.scatter(df, x="nitrogen", y="ph_level", color="recommended_crop", 
                                                 title="Soil Profile Mapping (N vs pH)", size="potassium")
                        st.plotly_chart(fig_scatter, use_container_width=True)
                        
                    st.divider()
                    
                    # --- BOTTOM ROW: RAW DATABASE LOGS ---
                    st.subheader("Raw Database Logs (Secure)")
                    # Show the raw data table just like a SaaS admin panel
                    st.dataframe(df[['id', 'timestamp', 'recommended_crop', 'nitrogen', 'phosphorus', 'potassium', 'ph_level']], use_container_width=True)
                    
                else:
                    st.info("The database is currently empty. Go to Tab 1 and make some predictions to generate graphs!")
        except Exception as e:
            st.error(f"Failed to connect to Analytics Database: {e}")