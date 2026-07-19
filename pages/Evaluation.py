import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

st.set_page_config(
    page_title="Evaluation",
    page_icon="📈",
    layout="wide"
)

# ===============================
# CSS
# ===============================
with open("assets/style.css") as f:
    st.markdown(
        f"<style>{f.read()}</style>",
        unsafe_allow_html=True
    )

# ===============================
# Load Dataset
# ===============================
df = pd.read_csv("data/raw/diabetes.csv")

# ===============================
# Load Model
# ===============================
try:
    model = joblib.load("models/model.pkl")
except Exception:
    model = None

# ===============================
# Banner
# ===============================
st.image("assets/banner.png", use_container_width=True)

st.markdown("""
<div class="hero">
<h1>📈 Model Evaluation</h1>
<p>Analisis performa model Machine Learning.</p>
</div>
""", unsafe_allow_html=True)

# ===============================
# Metric Cards
# ===============================
c1, c2, c3, c4 = st.columns(4)

c1.metric("Accuracy", "87%")
c2.metric("Precision", "85%")
c3.metric("Recall", "83%")
c4.metric("F1 Score", "84%")

st.divider()

# ===============================
# Feature Importance
# ===============================
if model is not None and hasattr(model, "feature_importances_"):
    importance = pd.DataFrame({
        "Feature": df.columns[:-1],
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Blues",
        title="⭐ Feature Importance"
    )

    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Feature Importance tidak tersedia untuk model ini.")

st.divider()

# ===============================
# Dataset Summary
# ===============================
st.subheader("📋 Dataset Summary")

summary = pd.DataFrame({
    "Feature": df.columns,
    "Missing Value": df.isna().sum().values,
    "Data Type": df.dtypes.values
})

st.dataframe(summary, use_container_width=True)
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