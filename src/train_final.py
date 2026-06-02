import pandas as pd
import numpy as np
import logging
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

from config import DATA_PATH, MODELS_DIR, REPORTS_DIR, CAT_FEATURES, NUM_FEATURES, TARGET, RANDOM_STATE, TEST_SIZE

# 1. Loggingni sozlash
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_and_evaluate():
    logger.info("Pipeline ishga tushdi...")

    # Papkalarni yaratish
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # 2. Ma'lumotlarni yuklash
    if not os.path.exists(DATA_PATH):
        logger.error(f"Ma'lumotlar fayli topilmadi: {DATA_PATH}")
        return

    df = pd.read_csv(DATA_PATH)
    logger.info(f"Ma'lumotlar yuklandi: {df.shape}")

    # 3. Preprocessing
    num_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_transformer, NUM_FEATURES),
            ('cat', cat_transformer, CAT_FEATURES)
        ]
    )

    # 4. Modellarni solishtirish
    X = df.drop(TARGET, axis=1)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    models = {
        'RandomForest': RandomForestRegressor(random_state=RANDOM_STATE),
        'GradientBoosting': GradientBoostingRegressor(random_state=RANDOM_STATE)
    }

    best_r2 = -1
    best_model_name = ""
    final_pipeline = None

    for name, model in models.items():
        logger.info(f"{name} modeli o'qitilmoqda...")
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', model)])
        
        # Soddalashtirilgan grid search (tezroq ishlashi uchun)
        param_grid = {'regressor__n_estimators': [100, 200]}
        grid = GridSearchCV(pipeline, param_grid, cv=3, scoring='r2')
        grid.fit(X_train, y_train)
        
        score = grid.best_score_
        logger.info(f"{name} R2 score: {score:.4f}")

        if score > best_r2:
            best_r2 = score
            best_model_name = name
            final_pipeline = grid.best_estimator_

    logger.info(f"Eng yaxshi model: {best_model_name}")

    # 5. Yakuniy baholash
    y_pred = final_pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    logger.info(f"Yakuniy MAE: ${mae:,.2f}, R2: {r2:.4f}")

    # 6. Feature Importance (Faqat RandomForest/GBM uchun)
    logger.info("Feature importance hisoblanmoqda...")
    regressor = final_pipeline.named_steps['regressor']
    ohe_features = list(final_pipeline.named_steps['preprocessor']
                        .named_transformers_['cat']
                        .named_steps['onehot']
                        .get_feature_names_out(CAT_FEATURES))
    all_features = NUM_FEATURES + ohe_features
    
    importances = regressor.feature_importances_
    feat_imp = pd.Series(importances, index=all_features).sort_values(ascending=False).head(10)

    plt.figure(figsize=(10, 6))
    sns.barplot(x=feat_imp.values, y=feat_imp.index)
    plt.title(f"Top 10 Muhim Faktorlar ({best_model_name})")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, 'feature_importance.png'))
    logger.info(f"Grafik saqlandi: {REPORTS_DIR}/feature_importance.png")

    # 7. Saqlash
    joblib.dump(final_pipeline, os.path.join(MODELS_DIR, 'salary_final_model.pkl'))
    logger.info("Model muvaffaqiyatli saqlandi!")

if __name__ == "__main__":
    train_and_evaluate()
