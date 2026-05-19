from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from fastapi import Depends
from datetime import datetime

import tensorflow as tf
import numpy as np
from PIL import Image
import io
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
import pickle
import pandas as pd
import requests
import time
import math

app = FastAPI(title="EcoAgri AI DSS API", version="2.0")

# ==========================================
# --- ENTERPRISE DATABASE ARCHITECTURE ---
# ==========================================
SQLALCHEMY_DATABASE_URL = "sqlite:///./ecoagri_telemetry.db"

engine = create_engine(SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class PredictionLog(Base):
    __tablename__ = "telemetry_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    nitrogen = Column(Float)
    phosphorus = Column(Float)
    potassium = Column(Float)
    ph_level = Column(Float)
    recommended_crop = Column(String)

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# ==========================================
# --- LOAD MODULE 1: CROP RECOMMENDATION ---
# ==========================================
try:
    with open('crop_model.pkl', 'rb') as f:
        crop_model = pickle.load(f)
    print("✅ Crop Model Loaded Successfully!")
except FileNotFoundError:
    print("Warning: crop_model.pkl not found.")
    crop_model = None

class FarmData(BaseModel):
    N: float
    P: float
    K: float
    pH: float
    rainfall: float
    temperature: float

# Ideal NPK values (kg/ha) for crops (Expanded for your patentable database)
OPTIMAL_NPK = {
    "WHEAT": {"N": 120, "P": 60, "K": 40},
    "RICE": {"N": 100, "P": 50, "K": 50},
    "MAIZE": {"N": 150, "P": 75, "K": 75},
    "COTTON": {"N": 120, "P": 60, "K": 60},
    "TOMATO": {"N": 100, "P": 80, "K": 80},
    "MANGO": {"N": 100, "P": 50, "K": 100}
}

@app.get("/")
def read_root():
    return {"status": "EcoAgri Tri-Engine AI is Online"}

@app.get("/weather/{city}")
def get_weather(city: str):
    API_KEY = "31472cb3d0484e0938343661ab74a901"
    clean_city = city.split(',')[0].strip()
    url = f"http://api.openweathermap.org/data/2.5/weather?q={clean_city}&appid={API_KEY}&units=metric"
    res = requests.get(url)
    if res.status_code == 200:
        data = res.json()
        return {"temp": data['main']['temp'], "humidity": data['main']['humidity']}
    raise HTTPException(status_code=404, detail="City weather not found")

@app.post("/predict")
def predict_crop(data: FarmData, db: Session = Depends(get_db)):
    if crop_model is None:
        raise HTTPException(status_code=500, detail="Crop model not loaded.")
        
    input_df = pd.DataFrame([[data.N, data.P, data.K, data.pH, data.rainfall, data.temperature]], 
                            columns=['N', 'P', 'K', 'pH', 'rainfall', 'temperature'])
    
    prediction = crop_model.predict(input_df)[0].upper()
    
    # --- NOVELTY: COMMERCIAL FERTILIZER CALCULATION ---
    fertilizer_plan = {"Urea_kg_per_ha": 0, "SSP_kg_per_ha": 0, "MOP_kg_per_ha": 0, "warnings": []}
    
    if prediction in OPTIMAL_NPK:
        ideal = OPTIMAL_NPK[prediction]
        
        # Calculate deficits
        n_deficit = max(0, ideal["N"] - data.N)
        p_deficit = max(0, ideal["P"] - data.P)
        k_deficit = max(0, ideal["K"] - data.K)
        
        # Convert deficit to commercial fertilizer weights
        fertilizer_plan["Urea_kg_per_ha"] = round(n_deficit / 0.46, 2)  
        fertilizer_plan["SSP_kg_per_ha"] = round(p_deficit / 0.16, 2)   
        fertilizer_plan["MOP_kg_per_ha"] = round(k_deficit / 0.60, 2)   
        
        # Toxicity Warnings
        if data.N > ideal["N"] + 20: fertilizer_plan["warnings"].append("High Nitrogen Toxicity Risk. Do not apply Urea.")
        if data.P > ideal["P"] + 20: fertilizer_plan["warnings"].append("Phosphorus saturation. Risk of water runoff pollution.")

    # --- SAVE TO DATABASE ---
    db_log = PredictionLog(
        nitrogen=data.N,
        phosphorus=data.P,
        potassium=data.K,
        ph_level=data.pH,
        recommended_crop=prediction
    )
    db.add(db_log)
    db.commit()
    db.refresh(db_log)
    
    return {
        "recommended_crop": prediction, 
        "fertilizer_prescription": fertilizer_plan,
        "sustainability_tier": "A+" if not fertilizer_plan["warnings"] else "B-"
    }

@app.get("/analytics/history")
def get_history(db: Session = Depends(get_db)):
    logs = db.query(PredictionLog).order_by(PredictionLog.timestamp.desc()).all()
    return logs


# ==========================================
# --- LOAD MODULE 2: DISEASE DIAGNOSIS ---
# ==========================================
try:
    cnn_model = tf.keras.models.load_model('plant_disease_model.h5')
    print("✅ Real CNN Model Loaded Successfully!")
except Exception as e:
    print(f"Warning: CNN Model not loaded. Error: {e}")
    cnn_model = None

# FULL 38-CLASS MAPPING BASED ON PLANTVILLAGE DATASET
PLANT_CLASSES = {
    0: "Apple - Scab",
    1: "Apple - Black Rot",
    2: "Apple - Cedar Apple Rust",
    3: "Apple - Healthy",
    4: "Blueberry - Healthy",
    5: "Cherry - Powdery Mildew",
    6: "Cherry - Healthy",
    7: "Corn - Gray Leaf Spot",
    8: "Corn - Common Rust",
    9: "Corn - Northern Leaf Blight",
    10: "Corn - Healthy",
    11: "Grape - Black Rot",
    12: "Grape - Esca (Black Measles)",
    13: "Grape - Leaf Blight",
    14: "Grape - Healthy",
    15: "Orange - Citrus Greening",
    16: "Peach - Bacterial Spot",
    17: "Peach - Healthy",
    18: "Pepper Bell - Bacterial Spot",
    19: "Pepper Bell - Healthy",
    20: "Potato - Early Blight",
    21: "Potato - Late Blight",
    22: "Potato - Healthy",
    23: "Raspberry - Healthy",
    24: "Soybean - Healthy",
    25: "Squash - Powdery Mildew",
    26: "Strawberry - Leaf Scorch",
    27: "Strawberry - Healthy",
    28: "Tomato - Bacterial Spot",
    29: "Tomato - Early Blight",
    30: "Tomato - Late Blight",
    31: "Tomato - Leaf Mold",
    32: "Tomato - Septoria Leaf Spot",
    33: "Tomato - Spider Mites",
    34: "Tomato - Target Spot",
    35: "Tomato - Yellow Leaf Curl Virus",
    36: "Tomato - Mosaic Virus",
    37: "Tomato - Healthy"
}

@app.post("/diagnose")
async def diagnose_leaf(file: UploadFile = File(...)):
    if cnn_model is None:
        return {"diagnosis": "Error", "treatment_plan": "Model not found.", "ai_confidence": "0%"}
    
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    image = image.resize((224, 224))
    img_array = np.array(image)
    img_array = np.expand_dims(img_array, axis=0) 
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    
    predictions = cnn_model.predict(img_array)
    class_id = int(np.argmax(predictions[0]))
    confidence = float(np.max(predictions[0]) * 100)
    
    if confidence < 50.0:
        disease_name = "Unrecognized Anomaly"
        treatment = "Please upload a clearer image of the affected leaf."
    else:
        # Translate the number to English using our dictionary
        disease_name = PLANT_CLASSES.get(class_id, f"Detected Pathogen Class #{class_id}")
        
        # SMART LOGIC: If the plant is healthy, change the recommendation!
        if "Healthy" in disease_name:
            treatment = "Plant is optimal. No action needed. Continue standard watering and monitoring protocols."
        else:
            treatment = "Isolate plant. Apply targeted fungicide/bactericide based on local agricultural guidelines."

    return {
        "filename": file.filename,
        "diagnosis": disease_name,
        "treatment_plan": treatment,
        "ai_confidence": f"{confidence:.2f}%"
    }

# ==========================================
# --- LOAD MODULE 3: SMART IRRIGATION (HYBRID ET ENGINE) ---
# ==========================================
class IrrigationData(BaseModel):
    soil_moisture: float
    forecast_rain: float
    temperature: float
    humidity: float         # NEW: Added for PM Equation
    wind_speed: float       # NEW: Added for PM Equation
    solar_rad: float        # NEW: Added for PM Equation
    crop_type: str
    is_hardware_data: bool  # NEW: Tracks if data is from API or real sensors

@app.get("/forecast/{city}")
def get_rain_forecast(city: str):
    API_KEY = "31472cb3d0484e0938343661ab74a901"
    clean_city = city.split(',')[0].strip()
    url = f"http://api.openweathermap.org/data/2.5/forecast?q={clean_city}&appid={API_KEY}&units=metric"
    
    res = requests.get(url)
    if res.status_code == 200:
        data = res.json()
        
        total_rain = 0.0
        max_temp = 0.0
        avg_humidity = 0.0
        avg_wind = 0.0
        
        # Calculate 24-hour averages for the Penman-Monteith equation
        for item in data['list'][:8]: 
            if 'rain' in item and '3h' in item['rain']:
                total_rain += item['rain']['3h']
            if item['main']['temp_max'] > max_temp:
                max_temp = item['main']['temp_max']
            avg_humidity += item['main']['humidity']
            avg_wind += item['wind']['speed']
                
        return {
            "expected_rainfall_mm": round(total_rain, 2), 
            "forecast_max_temp": round(max_temp, 2),
            "forecast_humidity": round(avg_humidity / 8, 2),
            "forecast_wind_speed": round(avg_wind / 8, 2)
        }
    
    raise HTTPException(status_code=404, detail="City forecast not found")

@app.post("/irrigate")
def calculate_irrigation(data: IrrigationData):
    time.sleep(1) # Simulating processing time
    
    # ---------------------------------------------------------
    # FAO-56 PENMAN-MONTEITH THERMODYNAMIC EQUATION
    # ---------------------------------------------------------
    T = data.temperature
    RH = data.humidity
    u2 = data.wind_speed
    Rn = data.solar_rad # Net radiation at crop surface (MJ/m2/day)
    
    # Psychrometric calculations
    delta = (4098 * (0.6108 * math.exp((17.27 * T) / (T + 237.3)))) / ((T + 237.3) ** 2)
    gamma = 0.0665 # Psychrometric constant (kPa/°C)
    
    # Saturation vapor pressure (es) and Actual vapor pressure (ea)
    es = 0.6108 * math.exp((17.27 * T) / (T + 237.3))
    ea = es * (RH / 100)
    
    # Final ET0 Calculation (Penman-Monteith)
    numerator = (0.408 * delta * Rn) + (gamma * (900 / (T + 273)) * u2 * (es - ea))
    denominator = delta + gamma * (1 + 0.34 * u2)
    ET0 = numerator / denominator
    # ---------------------------------------------------------

    # Crop Coefficient (Kc)
    Kc_dict = {"Wheat": 1.15, "Rice": 1.20, "Maize": 1.15, "Cotton": 1.20, "Tomato": 1.10}
    Kc = Kc_dict.get(data.crop_type, 1.0)
    
    ETc = ET0 * Kc
    effective_rain = data.forecast_rain * 0.75
    NIR = ETc - effective_rain
    
    # Adjust logic based on whether the data is from real hardware or an API
    precision_tag = " [High-Precision Hardware Mode]" if data.is_hardware_data else " [API Approximation Mode]"
    
    if NIR <= 0:
        decision = f"SYSTEM HALT: Precipitation Sufficient{precision_tag}"
        reason = f"Effective rainfall ({effective_rain:.2f}mm) exceeds Crop Water Requirement ({ETc:.2f}mm/day)."
        water_saved = f"{(ETc * 10000):.0f} Liters/Hectare" 
    elif data.soil_moisture < 30.0:
        decision = f"CRITICAL: Apply {NIR:.2f}mm Irrigation{precision_tag}"
        reason = f"Soil depletion critical. Crop requires {ETc:.2f}mm/day to prevent wilting."
        water_saved = "0 Liters"
    else:
        decision = f"OPTIMAL: Apply {NIR:.2f}mm via Drip Lines{precision_tag}"
        reason = f"Maintaining field capacity. ETc is {ETc:.2f}mm, offsetting by {effective_rain:.2f}mm rain."
        water_saved = f"{(effective_rain * 10000):.0f} Liters/Hectare"

    return {
        "action": decision,
        "justification": reason,
        "water_saved_estimate": water_saved,
        "et_metrics": {"ET0": round(ET0, 2), "ETc": round(ETc, 2), "NIR": round(NIR, 2)}
    }