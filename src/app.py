import streamlit as st
import pandas as pd
import joblib
import os
from config import MODELS_DIR, REPORTS_DIR

st.set_page_config(page_title="Pro AI Salary Predictor", page_icon="📈", layout="wide")

@st.cache_resource
def load_model():
    model_path = os.path.join(MODELS_DIR, 'salary_final_model.pkl')
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_model()

st.title("📈 Professional AI Salary Predictor")
st.markdown("""
Ushbu tizim ilg'or Machine Learning algoritmlari yordamida ish haqini bashorat qiladi. 
Ma'lumotlarni kiriting va model sizga kutilayotgan natijani hisoblab beradi.
""")

if model is None:
    st.error("Model topilmadi! Iltimos, `python src/train_final.py` buyrug'ini ishga tushiring.")
else:
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("📋 Mutaxassis Ma'lumotlari")
        with st.container(border=True):
            job_title = st.text_input("Ish nomi", "Senior Engineer")
            experience = st.slider("Tajriba (yillar)", 0, 40, 5)
            education = st.selectbox("Ma'lumot darajasi", ["Bachelor", "Master", "PhD", "High School"])
            industry = st.selectbox("Soha", ["Tech", "Finance", "Healthcare", "Manufacturing", "Energy"])
            
            sub_col1, sub_col2 = st.columns(2)
            with sub_col1:
                skills = st.number_input("Ko'nikmalar soni", 1, 100, 10)
                company_size = st.selectbox("Kompaniya hajmi", ["Small", "Medium", "Large"])
            with sub_col2:
                certs = st.number_input("Sertifikatlar soni", 0, 50, 2)
                remote = st.selectbox("Ish turi", ["Remote", "On-site", "Hybrid"])
            
            location = st.text_input("Manzil (Shahar/Davlat)", "Tashkent")

        submit = st.button("Ish haqini hisoblash", type="primary", use_container_width=True)

    with col2:
        st.subheader("📊 Natija va Tahlil")
        if submit:
            input_df = pd.DataFrame([{
                'job_title': job_title,
                'experience_years': experience,
                'education_level': education,
                'skills_count': skills,
                'industry': industry,
                'company_size': company_size,
                'location': location,
                'remote_work': remote,
                'certifications': certs
            }])

            with st.spinner('Hisoblanmoqda...'):
                prediction = model.predict(input_df)[0]

            st.balloons()
            st.success(f"### Bashorat qilingan yillik maosh: **${prediction:,.2f}**")
            
            # Feature Importance rasm ko'rsatish
            imp_path = os.path.join(REPORTS_DIR, 'feature_importance.png')
            if os.path.exists(imp_path):
                st.image(imp_path, caption="Maoshga eng ko'p ta'sir qiluvchi faktorlar (Model tahlili)")
        else:
            st.info("Ma'lumotlarni to'ldiring va 'Hisoblash' tugmasini bosing.")
            st.image("https://img.freepik.com/free-vector/growth-analytics-concept-illustration_114360-1011.jpg", width=400)

st.divider()
st.caption("Powered by Scikit-Learn | Developed for Professional ML Portfolio")
