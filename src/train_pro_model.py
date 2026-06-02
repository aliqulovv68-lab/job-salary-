import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

# 1. Ma'lumotlarni yuklash
data_path = 'Desktop/Datas/job_salary_prediction_dataset.csv'
print(f"[*] Professional Pipeline: Ma'lumotlar yuklanmoqda...")
df = pd.read_csv(data_path)

# 2. Ustunlarni turiga qarab ajratish
# Kategorik ustunlar (matnli)
cat_features = ['job_title', 'education_level', 'industry', 'company_size', 'location', 'remote_work']
# Raqamli ustunlar
num_features = ['experience_years', 'skills_count', 'certifications']

# 3. Preprocessing (Ma'lumotlarga ishlov berish zanjiri)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_features), # Raqamlarni standartlashtirish
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features) # Matnlarni raqamga o'tkazish
    ]
)

# 4. Professional Pipeline (Tayyorlov + Model)
pro_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
])

# Ma'lumotlarni ajratish
X = df.drop('salary', axis=1)
y = df['salary']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Modelni o'qitish
print("[*] Model o'qitilmoqda (Professional Pipeline)...")
pro_pipeline.fit(X_train, y_train)

# 6. Baholash
print("[*] Model sifatini tekshirish...")
y_pred = pro_pipeline.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\n--- Professional Model Natijalari ---")
print(f"R-squared (Aniqlik): {r2:.4f}")
print(f"O'rtacha xatolik (MAE): {mae:.2f}$")

# 7. Modelni saqlash (Barcha preprocessing bilan birga bitta faylda)
model_dir = 'Desktop/ML/models'
os.makedirs(model_dir, exist_ok=True)
joblib.dump(pro_pipeline, f'{model_dir}/pro_salary_pipeline.pkl')

print(f"\n[+] Professional model saqlandi: {model_dir}/pro_salary_pipeline.pkl")
print("[!] Endi ushbu modelni 'predict.py' orqali ishlatishingiz mumkin.")
