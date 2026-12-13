import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="wide")
st.title("🏠 House Price Prediction")
st.subheader("Prediksi Harga Properti Menggunakan Linear Regression")
st.write("Masukkan karakteristik properti untuk memperoleh estimasi harga dalam Indian Rupee (INR). Dataset model berasal dari listing properti India.")

MODEL_PATH = Path("models/linear_regression_pipeline.pkl")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Model belum ditemukan. Jalankan seluruh notebook Jupyter terlebih dahulu, lalu salin models/linear_regression_pipeline.pkl ke folder models/ proyek ini.")
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

st.markdown("### Input karakteristik properti")
st.caption("Luas menggunakan satuan sqft. Ground floor diisi 0.")
with st.form("prediction_form"):
    left, right = st.columns(2)
    with left:
        carpet_area = st.number_input("Carpet Area (sqft)", min_value=1.0, value=800.0, step=10.0)
        bathrooms = st.number_input("Jumlah Bathroom", min_value=0, value=2, step=1)
        balconies = st.number_input("Jumlah Balcony", min_value=0, value=1, step=1)
        floor = st.number_input("Floor (Ground = 0)", min_value=-5, value=2, step=1)
        location = st.text_input("Location", value="Mumbai")
    with right:
        furnishing = st.selectbox("Furnishing", ["Unfurnished", "Semi-Furnished", "Furnished", "Unknown"])
        transaction = st.selectbox("Transaction", ["Resale", "New Property", "Unknown"])
        facing = st.text_input("Facing", value="East")
        ownership = st.selectbox("Ownership", ["Freehold", "Leasehold", "Power of Attorney", "Co-operative Society", "Unknown"])
    submitted = st.form_submit_button("Prediksi Harga Properti", type="primary")

if submitted:
    features = pd.DataFrame([{
        "carpet_area_sqft": float(carpet_area),
        "bathroom_num": float(bathrooms),
        "balcony_num": float(balconies),
        "floor_num": float(floor),
        "location": location.strip() or None,
        "Furnishing": furnishing,
        "Transaction": transaction,
        "facing": facing.strip() or None,
        "Ownership": ownership
    }])
    try:
        prediction = float(model.predict(features)[0])
        st.markdown("---")
        st.markdown("### Hasil Prediksi")
        if prediction < 0:
            st.warning("Model menghasilkan prediksi negatif. Nilai ini tidak masuk akal untuk harga properti; model kurang sesuai untuk kombinasi input ini.")
        else:
            a, b = st.columns(2)
            a.metric("Estimasi harga (INR)", f"₹ {prediction:,.0f}")
            b.metric("Estimasi harga (Crore)", f"{prediction / 10_000_000:.3f} Cr")
            st.caption(f"Setara sekitar ₹ {prediction / 100_000:.2f} Lac.")
        with st.expander("Lihat data input"):
            st.dataframe(features, use_container_width=True)
    except Exception as e:
        st.error(f"Prediksi gagal: {e}")

st.divider()
st.caption("Week 03 – Basic Machine Learning Model | Python • Pandas • Scikit-Learn • Streamlit")
