import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

# 1. Ma'lumotlarni yuklash
data_path = 'Desktop/Datas/job_salary_prediction_dataset.csv'
print(f"Ma'lumotlar yuklanmoqda: {data_path}...")
df = pd.read_csv(data_path)

# 2. Ma'lumotlarni tayyorlash (Preprocessing)
print("Ma'lumotlar tayyorlanmoqda...")

# Kategorik ustunlarni aniqlash
cat_cols = ['job_title', 'education_level', 'industry', 'company_size', 'location', 'remote_work']
label_encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Xususiyatlar va Maqsadni ajratish
X = df.drop('salary', axis=1)
y = df['salary']

# Train/Test ga bo'lish
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Modelni yaratish va o'qitish
print("Model o'qitilmoqda (bu biroz vaqt olishi mumkin)...")
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 4. Baholash
print("Model baholanmoqda...")
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nNatijalar:")
print(f"O'rtacha mutloq xatolik (MAE): {mae:.2f}$")
print(f"R-squared (Aniqlik ko'rsatkichi): {r2:.4f}")

# 5. Saqlash
print("\nModel va encoderlar saqlanmoqda...")
os.makedirs('Desktop/ML/models', exist_ok=True)
joblib.dump(model, 'Desktop/ML/models/salary_model.pkl')
joblib.dump(label_encoders, 'Desktop/ML/models/label_encoders.pkl')

print("Barcha ishlar yakunlandi! Model 'Desktop/ML/models/' papkasida saqlandi.")
