import streamlit as st

st.set_page_config(
    page_title="Diabetes Prediction AI",
    page_icon="🩺",
    layout="wide"
)
import time
# ==========================
# Loading Screen
# ==========================
placeholder = st.empty()

with placeholder.container():

    st.markdown(
        """
        <div style="text-align:center;padding-top:100px">
            <h1>🩺 Diabetes Prediction AI</h1>
            <h3>Loading Machine Learning Model...</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

    progress = st.progress(0)

    for i in range(101):
        time.sleep(0.015)
        progress.progress(i)

placeholder.empty()
placeholder = st.empty()

with placeholder.container():

    st.image("assets/logo.png", width=180)

    st.markdown(
        "<h1 style='text-align:center'>Diabetes Prediction AI</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<h4 style='text-align:center'>Initializing Machine Learning...</h4>",
        unsafe_allow_html=True
    )

    progress = st.progress(0)

    for i in range(101):
        time.sleep(0.02)
        progress.progress(i)



# ==========================
# CSS
# ==========================
with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ==========================
# Banner
# ==========================
st.image("assets/banner.png", use_container_width=True)

st.markdown("""
<div class="hero">

<h1>🩺 Diabetes Prediction AI</h1>

<h3>Machine Learning for Early Diabetes Detection</h3>

<p>
Memprediksi risiko diabetes menggunakan algoritma
<b>Random Forest</b> yang telah dioptimasi menggunakan
<b>GridSearchCV</b>.
</p>

</div>
""", unsafe_allow_html=True)

# ==========================
# Statistik
# ==========================
st.markdown("## 📊 Project Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("👥 Dataset", "768")
c2.metric("📑 Features", "8")
c3.metric("🎯 Accuracy", "75.97%")
c4.metric("🧠 ROC AUC", "81.42%")

st.markdown("---")

# ==========================
# Informasi
# ==========================
left, right = st.columns([2,1])

with left:

    st.subheader("🩺 Tentang Aplikasi")

    st.write("""
Aplikasi ini dikembangkan sebagai **Capstone Project**
untuk memprediksi kemungkinan seseorang mengalami
penyakit diabetes berdasarkan data medis pasien.

Model Machine Learning dibangun menggunakan algoritma
**Random Forest** dan dioptimasi menggunakan
**GridSearchCV** sehingga menghasilkan performa
yang baik dalam klasifikasi data.
""")

    st.success("""
✔ Prediksi Cepat

✔ Dashboard Interaktif

✔ Visualisasi Data

✔ Evaluasi Model

✔ Machine Learning
""")

with right:

    st.info("""
### 🤖 Model

Random Forest

Optimasi:
GridSearchCV
""")

    st.warning("""
### 📊 Dataset

Pima Indians Diabetes

768 Records
""")

st.markdown("---")

st.subheader("🚀 Fitur Utama")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
### 📈 Dashboard

- Visualisasi Dataset
- Feature Importance
- Correlation Heatmap
- Statistik Dataset
""")

with col2:
    st.markdown("""
### 🤖 Prediction

- Input Data Pasien
- Prediksi Diabetes
- Confidence Score
- Probability
""")

with col3:
    st.markdown("""
### 📋 Evaluation

- Accuracy
- Precision
- Recall
- Confusion Matrix
""")

st.markdown("---")

st.markdown("""
<div style="text-align:center">

## ❤️ Diabetes Prediction AI

Capstone Project

Universitas Dian Nuswantoro

2026

</div>
""", unsafe_allow_html=True)