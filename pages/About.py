import streamlit as st

st.set_page_config(
    page_title="About",
    page_icon="ℹ️",
    layout="wide"
)

# ===========================
# CSS
# ===========================
with open("assets/style.css") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

# ===========================
# Banner
# ===========================
st.image("assets/banner.png", use_container_width=True)

st.markdown("""
<div class="hero">

<h1>🩺 Diabetes Prediction AI</h1>

<h3>Machine Learning for Early Diabetes Detection</h3>

<p>
Capstone Project • Universitas Dian Nuswantoro
</p>

</div>
""", unsafe_allow_html=True)

st.markdown("## 📖 About Project")

left, right = st.columns([2, 1])

with left:

    st.markdown("""
### 🩺 Project Description

Aplikasi ini dibuat untuk membantu memprediksi kemungkinan
seseorang terkena diabetes menggunakan algoritma
**Random Forest**.

Model dilatih menggunakan **Pima Indians Diabetes Dataset**
dan dioptimasi menggunakan **GridSearchCV**.

---

### 📊 Dataset

- Total Data : **768**
- Target : **Outcome**
- Jumlah Fitur : **8**

---

### 🤖 Machine Learning

- Random Forest Classifier
- GridSearchCV
- StandardScaler
- Scikit-Learn

---

### 🛠 Technology

- Python
- Streamlit
- Plotly
- Pandas
- Scikit-Learn
- Joblib
""")

with right:

    st.info("""
### 👨‍💻 Developer

Parasdiva Putri Agustina

Universitas Dian Nuswantoro

Teknik Informatika
""")

    st.success("""
### 🎯 Model

Random Forest
""")

    st.warning("""
### 📈 Evaluation

Accuracy

75.97%

ROC AUC

81.42%
""")

st.markdown("---")

st.caption(
    "© 2026 Diabetes Prediction AI • Universitas Dian Nuswantoro"
)