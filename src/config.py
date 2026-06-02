import os

# Loyiha ildiz papkasi
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Ma'lumotlar va Model yo'llari
DATA_PATH = 'C:/Users/user/Desktop/Datas/job_salary_prediction_dataset.csv'
MODELS_DIR = os.path.join(BASE_DIR, 'models')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')

# Model sozlamalari
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Ustunlar
CAT_FEATURES = ['job_title', 'education_level', 'industry', 'company_size', 'location', 'remote_work']
NUM_FEATURES = ['experience_years', 'skills_count', 'certifications']
TARGET = 'salary'
