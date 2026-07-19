import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

st.set_page_config(
    page_title="Prediction",
    page_icon="🤖",
    layout="wide"
)

# =========================
# CSS
# =========================
with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# =========================
# Load Model
# =========================
model = joblib.load("models/model.pkl")
scaler = joblib.load("models/scaler.pkl")

# =========================
# Banner
# =========================
st.image("assets/banner.png", use_container_width=True)

st.markdown("""
<div class="hero">
<h1>🤖 Diabetes Prediction</h1>
<p>Masukkan data pasien untuk memprediksi risiko diabetes.</p>
</div>
""", unsafe_allow_html=True)

st.subheader("👤 Patient Information")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", 0, 20, 0)
    glucose = st.number_input("Glucose", 0, 300, 120)
    blood = st.number_input("Blood Pressure", 0, 200, 70)
    skin = st.number_input("Skin Thickness", 0, 100, 20)

with col2:
    insulin = st.number_input("Insulin", 0, 900, 79)
    bmi = st.number_input("BMI", 0.0, 70.0, 28.5)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.47)
    age = st.number_input("Age", 1, 120, 30)

if st.button("🔵 Predict Diabetes", use_container_width=True):

    data = pd.DataFrame([[
        pregnancies,
        glucose,
        blood,
        skin,
        insulin,
        bmi,
        dpf,
        age
    ]], columns=[
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ])

    # Scaling
    data_scaled = scaler.transform(data)

    pred = model.predict(data_scaled)[0]
    prob = model.predict_proba(data_scaled)[0][1]

    st.markdown("---")

    if pred == 1:
        st.error("## 🔴 High Risk Diabetes")
    else:
        st.success("## 🟢 Low Risk Diabetes")

    st.metric("Probability", f"{prob*100:.2f}%")

    st.progress(float(prob))

    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob*100,
        title={"text":"Diabetes Probability"},
        gauge={
            "axis":{"range":[0,100]},
            "bar":{"color":"royalblue"},
            "steps":[
                {"range":[0,40],"color":"#D5F5E3"},
                {"range":[40,70],"color":"#FCF3CF"},
                {"range":[70,100],"color":"#FADBD8"}
            ]
        }
    ))

    st.plotly_chart(gauge, use_container_width=True)

    st.subheader("💡 Recommendation")

    if pred == 1:
        st.warning("""
- Konsultasikan dengan dokter.
- Kurangi konsumsi gula.
- Jaga pola makan.
- Rutin olahraga.
- Lakukan pemeriksaan berkala.
""")
    else:
        st.success("""
- Pertahankan pola hidup sehat.
- Rutin olahraga.
- Batasi makanan tinggi gula.
- Periksa kesehatan secara berkala.
""")
st.markdown("---")

st.markdown("""
<div style="text-align:center;padding:20px">

<h4>🩺 Diabetes Prediction AI</h4>

<p>
Developed with ❤️ using
<b>Python</b> •
<b>Streamlit</b> •
<b>Scikit-Learn</b> •
<b>Plotly</b>
</p>

<p>
© 2026 Universitas Dian Nuswantoro
</p>

</div>
""", unsafe_allow_html=True)