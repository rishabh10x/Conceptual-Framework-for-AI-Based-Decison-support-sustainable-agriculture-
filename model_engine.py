import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# 1. Load your actual file
try:
    # Use the name you saved it as in VS Code
    df = pd.read_csv('Train Dataset.csv') 
    print("✅ Dataset loaded successfully!")
except FileNotFoundError:
    print("❌ Error: File not found.")
    exit()

# 2. Update Features to match your Excel columns
# Note: I removed 'humidity' because it's not in your screenshot
X = df[['N', 'P', 'K', 'pH', 'rainfall', 'temperature']]

# 3. Update Target to match your Excel column 'Crop'
y = df['Crop']

# 4. Split and Train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100)
print("🧠 Training the AI Model on your specific data...")
model.fit(X_train, y_train)

# 5. Accuracy Check
accuracy = model.score(X_test, y_test)
print(f"🎯 Model Accuracy: {accuracy * 100:.2f}%")

# 6. Save the brain
with open('crop_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("💾 Model saved as 'crop_model.pkl'")