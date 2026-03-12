# ==========================================
# Advanced Diabetes Prediction Dashboard
# ==========================================

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Diabetes AI Dashboard",
    page_icon="🩺",
    layout="wide"
)

# -----------------------------
# Custom Styling
# -----------------------------
st.markdown("""
<style>

body {
    background-color: #0E1117;
}

.big-title {
    font-size:40px !important;
    font-weight:700;
    text-align:center;
    color:#4CAF50;
}

.subtitle {
    text-align:center;
    color:gray;
    font-size:18px;
}

.metric-card {
    background-color:#1c1f26;
    padding:20px;
    border-radius:12px;
    text-align:center;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    return pd.read_csv("diabetes.csv")

df = load_data()

# -----------------------------
# Train Model
# -----------------------------
@st.cache_resource
def train_model(data):

    X = data.drop("Outcome", axis=1)
    y = data["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))

    return model, acc

model, accuracy = train_model(df)

# -----------------------------
# Header
# -----------------------------
st.markdown('<p class="big-title">🩺 AI Diabetes Risk Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Clinical Decision Support Dashboard</p>', unsafe_allow_html=True)

st.markdown("---")

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.title("Patient Information")

patient_name = st.sidebar.text_input("Patient Name")

preg = st.sidebar.slider("Pregnancies",0,20,1)
glu = st.sidebar.slider("Glucose",0,200,120)
bp = st.sidebar.slider("Blood Pressure",0,150,70)
skin = st.sidebar.slider("Skin Thickness",0,100,20)
ins = st.sidebar.slider("Insulin",0,900,80)
bmi = st.sidebar.slider("BMI",0.0,70.0,25.0)
dpf = st.sidebar.slider("Diabetes Pedigree Function",0.0,3.0,0.5)
age = st.sidebar.slider("Age",1,100,30)

# -----------------------------
# Tabs Layout
# -----------------------------
tab1, tab2, tab3 = st.tabs(["🔍 Prediction","📊 Data Explorer","📈 Insights"])

# ===================================
# TAB 1: Prediction
# ===================================

with tab1:

    col1, col2, col3 = st.columns(3)

    col1.metric("Model Accuracy",f"{round(accuracy*100,2)}%")
    col2.metric("Dataset Size",len(df))
    col3.metric("Features",8)

    st.markdown("---")

    if st.button("Predict Diabetes Risk"):

        input_data = np.array([[preg,glu,bp,skin,ins,bmi,dpf,age]])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]*100

        # Patient Summary
        st.subheader("🧾 Patient Summary")

        if patient_name:
            st.write(f"**Name:** {patient_name}")
        else:
            st.write("**Name:** Unknown")

        st.write(f"**Age:** {age}")
        st.write(f"**BMI:** {bmi}")
        st.write(f"**Glucose Level:** {glu}")

        st.markdown("---")

        # Prediction Result
        if prediction == 1:
            st.error("⚠ High Risk of Diabetes")
        else:
            st.success("✅ Low Risk of Diabetes")

        st.write(f"### Risk Probability: {round(probability,2)}%")

        # Gauge Chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability,
            title={'text':"Risk Level"},
            gauge={
                'axis':{'range':[0,100]},
                'bar':{'color':"red"},
                'steps':[
                    {'range':[0,40],'color':"green"},
                    {'range':[40,70],'color':"yellow"},
                    {'range':[70,100],'color':"red"},
                ]
            }
        ))

        st.plotly_chart(fig,use_container_width=True)

# ===================================
# TAB 2: Data Explorer
# ===================================

with tab2:

    st.subheader("Dataset Explorer")

    feature = st.selectbox("Select Feature",df.columns[:-1])

    fig = px.histogram(
        df,
        x=feature,
        color="Outcome",
        nbins=30,
        marginal="box",
        color_discrete_map={0:"green",1:"red"}
    )

    st.plotly_chart(fig,use_container_width=True)

    st.markdown("### Dataset Preview")

    st.dataframe(df)

# ===================================
# TAB 3: Insights
# ===================================

with tab3:

    st.subheader("Correlation Heatmap")

    corr = df.corr()

    fig2 = px.imshow(
        corr,
        text_auto=True,
        color_continuous_scale="RdBu_r"
    )

    st.plotly_chart(fig2,use_container_width=True)

st.markdown("---")
st.markdown("<p style='text-align:center;'>Deployed with Streamlit Cloud ☁</p>", unsafe_allow_html=True)