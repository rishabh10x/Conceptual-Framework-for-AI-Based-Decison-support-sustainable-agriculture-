import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

# 1. Load your existing dataset
try:
    df = pd.read_csv('Train Dataset.csv')
except FileNotFoundError:
    print("❌ Error: Dataset not found.")
    exit()

X = df[['N', 'P', 'K', 'pH', 'rainfall', 'temperature']]
y = df['Crop']

# 2. Encode strings ('rice', 'wheat') into numbers (0, 1) for XGBoost
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# 3. Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# 4. Train the XGBoost Model
print("🚀 Training XGBoost (Extreme Gradient Boosting)...")
# We use 'mlogloss' because we have multiple crop types, not just two
model = XGBClassifier(n_estimators=100, learning_rate=0.1, eval_metric='mlogloss')
model.fit(X_train, y_train)

# 5. Check the Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"🎯 XGBoost Accuracy: {accuracy * 100:.2f}%")
print("--------------------------------------------------")
print("Original Random Forest was: 93.61%")