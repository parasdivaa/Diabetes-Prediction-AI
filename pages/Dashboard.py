import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib

st.set_page_config(
    page_title="Dashboard",
    page_icon="📊",
    layout="wide"
)

# ==========================
# CSS
# ==========================
with open("assets/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ==========================
# Load Dataset
# ==========================
try:
    df = pd.read_csv("data/raw/diabetes.csv")
    metrics = joblib.load("models/metrics.pkl")

except FileNotFoundError:
    st.error("Dataset tidak ditemukan.")
    st.stop()

# ==========================
# Load Model
# ==========================
try:
    model = joblib.load("models/model.pkl")
except Exception:
    model = None

# ==========================
# Banner
# ==========================
st.image("assets/banner.png", use_container_width=True)

st.markdown("""
<div class="hero">
<h1> Dashboard Analytics</h1>
<p>Visualisasi Dataset dan Performa Model Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# ==========================
# Metric Cards
# ==========================
c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "👥 Patients",
    len(df)
)

c2.metric(
    "🎯 Accuracy",
    f"{metrics['accuracy']*100:.2f}%"
)

c3.metric(
    "📈 Precision",
    f"{metrics['precision']*100:.2f}%"
)

c4.metric(
    "🧠 ROC AUC",
    f"{metrics['roc_auc']:.3f}"
)
st.divider()

# ==========================
# Gauge + Pie
# ==========================
left, right = st.columns(2)

with left:
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=87,
        title={"text": "Model Accuracy"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#2563EB"},
            "steps": [
                {"range": [0, 50], "color": "#F8D7DA"},
                {"range": [50, 80], "color": "#FFF3CD"},
                {"range": [80, 100], "color": "#D1FAE5"},
            ],
        },
    ))
    st.plotly_chart(gauge, use_container_width=True)

with right:
    pie = px.pie(
        df,
        names="Outcome",
        hole=0.55,
        title="Outcome Distribution",
    )
    st.plotly_chart(pie, use_container_width=True)

st.divider()

# ==========================
# Histogram & Boxplot
# ==========================
col1, col2 = st.columns(2)

with col1:
    hist = px.histogram(
        df,
        x="Glucose",
        color="Outcome",
        title="Glucose Distribution",
        marginal="box",
    )
    st.plotly_chart(hist, use_container_width=True)

with col2:
    box = px.box(
        df,
        x="Outcome",
        y="BMI",
        color="Outcome",
        title="BMI Distribution",
    )
    st.plotly_chart(box, use_container_width=True)

st.divider()

# ==========================
# Feature Importance
# ==========================
if model is not None and hasattr(model, "feature_importances_"):
    importance = pd.DataFrame({
        "Feature": df.columns[:-1],
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=True)

    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title="🔥 Feature Importance",
        color="Importance",
        color_continuous_scale="Blues",
    )

    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ==========================
# Correlation
# ==========================
corr = px.imshow(
    df.corr(numeric_only=True),
    text_auto=True,
    aspect="auto",
    color_continuous_scale="Blues",
    title="🌡 Correlation Heatmap",
)

st.plotly_chart(corr, use_container_width=True)

st.divider()

# ==========================
# Dataset
# ==========================
st.subheader("📋 Dataset Preview")

st.dataframe(df, use_container_width=True)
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