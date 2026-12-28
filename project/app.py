
import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="HeartCare AI | Stroke Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

/* Main Background */
.stApp {
    background: linear-gradient(135deg, #081426, #10243e);
    color: white;
}

/* Hide default header */
header[data-testid="stHeader"] {
    background: transparent;
}

/* Main title */
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #a9bdd4;
    font-size: 17px;
    margin-bottom: 35px;
}

/* Section headings */
.section-title {
    font-size: 23px;
    font-weight: 700;
    color: #55c8ff;
    margin-bottom: 15px;
}

/* Input containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.045);
    border: 1px solid rgba(100,180,255,0.18);
    border-radius: 18px;
    padding: 20px;
}

/* Labels */
label {
    color: #dcecff !important;
    font-weight: 600 !important;
}

/* Inputs */
.stNumberInput input {
    background-color: #162d49 !important;
    color: white !important;
    border-radius: 10px !important;
}

.stSelectbox div[data-baseweb="select"] {
    background-color: #162d49;
    border-radius: 10px;
}

/* Slider */
.stSlider {
    padding-top: 8px;
}

/* Predict button */
.stButton > button {
    width: 100%;
    height: 55px;
    border-radius: 12px;
    border: none;
    background: linear-gradient(90deg, #00a8ff, #0066ff);
    color: white;
    font-size: 19px;
    font-weight: 700;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #008cff, #004ecc);
    transform: scale(1.02);
    color: white;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #09182b;
    border-right: 1px solid #1d3a5b;
}

/* Result card */
.result-card {
    background: linear-gradient(135deg, #153859, #102b49);
    border: 1px solid #3274a8;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
    margin-top: 25px;
}

.result-heading {
    font-size: 28px;
    font-weight: 800;
    margin-bottom: 10px;
}

.result-text {
    color: #c7d9ec;
    font-size: 16px;
}

.footer {
    text-align: center;
    color: #7792ad;
    padding: 30px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

from pathlib import Path

# Get the directory where app.py is located
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_files():

    model = joblib.load(BASE_DIR / "KNN_heart.pkl")

    scaler = joblib.load(BASE_DIR / "scaler.pkl")

    expected_columns = joblib.load(BASE_DIR / "columns.pkl")

    return model, scaler, expected_columns


model, scaler, expected_columns = load_files()


# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.markdown("# ❤️ HeartCare AI")

    st.markdown("---")

    st.markdown("### About Project")

    st.write(
        "HeartCare AI is a Machine Learning-based "
        "prediction interface using the K-Nearest "
        "Neighbors (KNN) algorithm."
    )

    st.markdown("---")

    st.markdown("### Technology Stack")

    st.markdown("""
    - 🐍 Python
    - 🧠 Machine Learning
    - 📊 Pandas
    - ⚡ Streamlit
    - 📦 Scikit-learn
    """)

    st.markdown("---")

    st.caption("Developed by Rohan")


# ---------------- HEADER ----------------
st.markdown(
    '<div class="main-title">❤️ HeartCare AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Heart Disease Risk Prediction System'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Enter your health-related information below "
    "to get a machine learning model prediction."
)


# ---------------- INPUT FORM ----------------
with st.container(border=True):

    st.markdown(
        '<div class="section-title">👤 Personal Information</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 18, 100, 40)

    with col2:
        sex = st.selectbox("Sex", ["M", "F"])


with st.container(border=True):

    st.markdown(
        '<div class="section-title">🫀 Medical Information</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ATA", "NAP", "TA", "ASY"]
        )

        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            80, 200, 120
        )

        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            100, 600, 200
        )

        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            [0, 1]
        )

        resting_ecg = st.selectbox(
            "Resting ECG",
            ["Normal", "ST", "LVH"]
        )

    with col2:
        max_hr = st.slider(
            "Maximum Heart Rate",
            60, 220, 150
        )

        exercise_angina = st.selectbox(
            "Exercise-Induced Angina",
            ["Y", "N"]
        )

        oldpeak = st.slider(
            "Oldpeak (ST Depression)",
            0.0, 6.0, 1.0, 0.1
        )

        st_slope = st.selectbox(
            "ST Slope",
            ["Up", "Flat", "Down"]
        )


# ---------------- PREDICTION ----------------
st.markdown("<br>", unsafe_allow_html=True)

if st.button("🔍  Predict Heart Disease Risk"):

    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    try:
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]

        st.markdown("---")

        if prediction == 1:

            st.markdown("""
            <div class="result-card">
                <div class="result-heading" style="color:#ff6868;">
                    ⚠️ Higher Risk Prediction
                </div>
                <div class="result-text">
                    The machine learning model predicts a
                    higher likelihood of heart disease.
                    Please consult a qualified healthcare professional.
                </div>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-card">
                <div class="result-heading" style="color:#42e6a4;">
                    ✅ Lower Risk Prediction
                </div>
                <div class="result-text">
                    The machine learning model predicts a
                    lower likelihood of heart disease.
                    Continue maintaining healthy lifestyle habits.
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.caption(
            "This is an experimental ML prediction, not a medical "
            "diagnosis. It cannot rule out heart disease or replace "
            "professional medical evaluation."
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")


# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    ❤️ HeartCare AI | Machine Learning Project
    <br>
    Designed & Developed by Rohan
</div>
""", unsafe_allow_html=True)
