import pandas as pd
import joblib
import sys

def predict_salary():
    model_path = 'Desktop/ML/models/pro_salary_pipeline.pkl'
    
    if not pd.io.common.file_exists(model_path):
        print("Xatolik: Model topilmadi! Avval train_pro_model.py ni ishga tushiring.")
        return

    # Modelni yuklash
    model = joblib.load(model_path)
    
    print("\n--- Ish haqi Bashorati Dasturi (Pro) ---")
    print("Iltimos, quyidagi ma'lumotlarni kiriting:")

    try:
        # Foydalanuvchidan ma'lumot olish
        job_title = input("Ish nomi (masalan: AI Engineer): ")
        experience = float(input("Tajriba yillari: "))
        education = input("Ma'lumoti (Bachelor/Master/PhD): ")
        skills = int(input("Ko'nikmalar soni (masalan: 5): "))
        industry = input("Sohasi (masalan: Tech): ")
        company_size = input("Kompaniya hajmi (Small/Medium/Large): ")
        location = input("Manzil (masalan: Remote): ")
        remote = input("Masofadan ishlash (Yes/No/Hybrid): ")
        certs = int(input("Sertifikatlar soni: "))

        # Ma'lumotni DataFrame-ga o'tkazish
        input_data = pd.DataFrame([{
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

        # Bashorat qilish
        prediction = model.predict(input_data)[0]
        
        print(f"\n[!] BASHORAT: Ushbu mutaxassis uchun kutilayotgan ish haqi: ${prediction:,.2f}")
        print("-" * 40)

    except ValueError:
        print("Xatolik: Iltimos raqamlarni to'g'ri kiriting.")
    except Exception as e:
        print(f"Kutilmagan xatolik: {e}")

if __name__ == "__main__":
    predict_salary()
