
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Multi-Disease CDSS",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Multi-Disease Clinical Decision Support System")

st.markdown("""
### Explainable AI and Ensemble Learning-Based Disease Risk Prediction

This research prototype supports prediction for:

- Diabetes
- Heart Disease
- Chronic Kidney Disease (CKD)

**Note:** This system is for research and educational purposes.
It is not a replacement for professional medical diagnosis.
""")

st.divider()


# ============================================================
# 2. LOAD TRAINED MODELS
# ============================================================

@st.cache_resource
def load_models():

    return joblib.load("multi_disease_stacking_models.pkl")


try:
    trained_models = load_models()

except Exception as e:

    st.error("Unable to load trained models.")
    st.code(str(e))
    st.stop()


# ============================================================
# 3. SIDEBAR
# ============================================================

st.sidebar.title("Navigation")

disease = st.sidebar.selectbox(
    "Select Disease",
    [
        "Diabetes",
        "Heart Disease",
        "Chronic Kidney Disease"
    ]
)

st.sidebar.info("""
M.Tech Research Project

Stacking Ensemble Learning

Explainable AI: SHAP and LIME
""")


# ============================================================
# 4. COMMON PREDICTION FUNCTION
# ============================================================

def make_prediction(disease_key, patient_data):

    model = trained_models[disease_key]["model"]

    feature_names = trained_models[disease_key]["feature_names"]

    # Create DataFrame with exact training feature order
    patient_df = pd.DataFrame(
        [patient_data]
    )

    patient_df = patient_df.reindex(
        columns=feature_names
    )

    # Diabetes preprocessing
    if disease_key == "Diabetes":

        zero_columns = [
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI"
        ]

        for col in zero_columns:

            patient_df[col] = pd.to_numeric(
                patient_df[col],
                errors="coerce"
            )

            patient_df[col] = patient_df[col].replace(
                0, np.nan
            )

    # Heart categorical conversion
    elif disease_key == "Heart":

        categorical_columns = [
            "gender",
            "cholesterol",
            "gluc",
            "smoke",
            "alco",
            "active"
        ]

        for col in categorical_columns:

            patient_df[col] = patient_df[col].astype("object")

    # CKD numeric conversion
    elif disease_key == "CKD":

        numeric_columns = [
            "age", "bp", "sg", "al", "su",
            "bgr", "bu", "sc", "sod", "pot",
            "hemo", "pcv", "wc", "rc"
        ]

        for col in numeric_columns:

            patient_df[col] = pd.to_numeric(
                patient_df[col],
                errors="coerce"
            )

    # Predict
    prediction = int(model.predict(patient_df)[0])

    # Positive class probability
    probabilities = model.predict_proba(patient_df)[0]

    positive_index = list(model.classes_).index(1)

    probability = float(probabilities[positive_index])

    return prediction, probability


# ============================================================
# 5. DISPLAY PREDICTION
# ============================================================

def show_prediction(disease_name, prediction, probability):

    st.divider()

    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Predicted Class",
            prediction
        )

    with col2:

        st.metric(
            "Positive Class Probability",
            f"{probability * 100:.2f}%"
        )

    st.progress(probability)

    if prediction == 1:

        st.warning(
            f"The model predicts a positive result for {disease_name}."
        )

    else:

        st.success(
            f"The model predicts a negative result for {disease_name}."
        )

    st.info(
        "This probability is the model's output, not a clinically "
        "validated estimate of an individual's actual disease risk."
    )

    st.caption(
        "A qualified healthcare professional must interpret clinical "
        "findings and make diagnostic decisions."
    )

# ============================================================
# 6. DISPLAY SHAP GLOBAL EXPLANATION
# ============================================================

def show_shap_explanation(disease_key):

    disease_folder = {
        "Diabetes": "Diabetes",
        "Heart": "Heart",
        "CKD": "CKD"
    }

    folder = disease_folder[disease_key]

    shap_folder = os.path.join(
        "SHAP_Results",
        folder
    )

    shap_image = os.path.join(
        shap_folder,
        "SHAP_Bar.png"
    )

    st.divider()

    st.subheader("🔍 SHAP Feature Importance")

    st.caption(
        "This chart shows which features were most influential "
        "across the evaluated sample. It is not an individual "
        "patient explanation."
    )

    if os.path.exists(shap_image):

        st.image(
            shap_image,
            caption=f"{disease_key} - SHAP Global Feature Importance",
            use_container_width=True
        )

    else:

        st.warning(
            f"SHAP image not found: {shap_image}"
        )
# ============================================================
# 6. DIABETES MODULE
# ============================================================

if disease == "Diabetes":

    st.header("🩸 Diabetes Risk Prediction")

    st.write("Enter patient clinical information.")

    with st.form("diabetes_form"):

        col1, col2 = st.columns(2)

        with col1:

            pregnancies = st.number_input(
                "Pregnancies",
                min_value=0,
                max_value=20,
                value=1
            )

            glucose = st.number_input(
                "Glucose",
                min_value=0.0,
                value=120.0
            )

            blood_pressure = st.number_input(
                "Blood Pressure",
                min_value=0.0,
                value=70.0
            )

            skin_thickness = st.number_input(
                "Skin Thickness",
                min_value=0.0,
                value=20.0
            )

        with col2:

            insulin = st.number_input(
                "Insulin",
                min_value=0.0,
                value=80.0
            )

            bmi = st.number_input(
                "BMI",
                min_value=0.0,
                value=25.0
            )

            dpf = st.number_input(
                "Diabetes Pedigree Function",
                min_value=0.0,
                value=0.5
            )

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=30
            )

        submitted = st.form_submit_button(
            "Predict Diabetes",
            type="primary"
        )

    if submitted:

        patient_data = {

            "Pregnancies": pregnancies,
            "Glucose": glucose,
            "BloodPressure": blood_pressure,
            "SkinThickness": skin_thickness,
            "Insulin": insulin,
            "BMI": bmi,
            "DiabetesPedigreeFunction": dpf,
            "Age": age

        }

        try:

            prediction, probability = make_prediction(
                "Diabetes",
                patient_data
            )

            show_prediction(
                "Diabetes",
                prediction,
                probability
            )

        except Exception as e:

            st.error("Prediction failed.")
            st.exception(e)


# ============================================================
# 7. HEART DISEASE MODULE
# ============================================================

elif disease == "Heart Disease":

    st.header("❤️ Heart Disease Risk Prediction")

    st.write("Enter patient cardiovascular information.")

    with st.form("heart_form"):

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox(
                "Gender",
                [1, 2],
                format_func=lambda x:
                "Female (1)" if x == 1 else "Male (2)"
            )

            height = st.number_input(
                "Height (cm)",
                min_value=50.0,
                value=165.0
            )

            weight = st.number_input(
                "Weight (kg)",
                min_value=10.0,
                value=65.0
            )

            ap_hi = st.number_input(
                "Systolic Blood Pressure",
                min_value=1,
                value=120
            )

            ap_lo = st.number_input(
                "Diastolic Blood Pressure",
                min_value=1,
                value=80
            )

            age_years = st.number_input(
                "Age (years)",
                min_value=1,
                max_value=120,
                value=40
            )

        with col2:

            cholesterol = st.selectbox(
                "Cholesterol Level",
                [1, 2, 3],
                format_func=lambda x: {
                    1: "Normal",
                    2: "Above Normal",
                    3: "Well Above Normal"
                }[x]
            )

            gluc = st.selectbox(
                "Glucose Level",
                [1, 2, 3],
                format_func=lambda x: {
                    1: "Normal",
                    2: "Above Normal",
                    3: "Well Above Normal"
                }[x]
            )

            smoke = st.selectbox(
                "Smoking",
                [0, 1],
                format_func=lambda x:
                "No" if x == 0 else "Yes"
            )

            alco = st.selectbox(
                "Alcohol Intake",
                [0, 1],
                format_func=lambda x:
                "No" if x == 0 else "Yes"
            )

            active = st.selectbox(
                "Physical Activity",
                [0, 1],
                format_func=lambda x:
                "No" if x == 0 else "Yes"
            )

        submitted = st.form_submit_button(
            "Predict Heart Disease",
            type="primary"
        )

    if submitted:

        patient_data = {

            "gender": gender,
            "height": height,
            "weight": weight,
            "ap_hi": ap_hi,
            "ap_lo": ap_lo,
            "cholesterol": cholesterol,
            "gluc": gluc,
            "smoke": smoke,
            "alco": alco,
            "active": active,
            "age_years": age_years

        }

        try:

            prediction, probability = make_prediction(
                "Heart",
                patient_data
            )

            show_prediction(
                "Heart Disease",
                prediction,
                probability
            )

        except Exception as e:

            st.error("Prediction failed.")
            st.exception(e)


# ============================================================
# 8. CKD MODULE
# ============================================================

elif disease == "Chronic Kidney Disease":

    st.header("🫘 Chronic Kidney Disease Prediction")

    st.write("Enter patient kidney-related information.")

    with st.form("ckd_form"):

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=1,
                value=45
            )

            bp = st.number_input(
                "Blood Pressure",
                value=80.0
            )

            sg = st.number_input(
                "Specific Gravity",
                value=1.020,
                format="%.3f"
            )

            al = st.number_input(
                "Albumin (0-5)",
                min_value=0,
                max_value=5,
                value=0
            )

            su = st.number_input(
                "Sugar (0-5)",
                min_value=0,
                max_value=5,
                value=0
            )

            rbc = st.selectbox(
                "Red Blood Cells",
                ["normal", "abnormal"]
            )

            pc = st.selectbox(
                "Pus Cell",
                ["normal", "abnormal"]
            )

            pcc = st.selectbox(
                "Pus Cell Clumps",
                ["notpresent", "present"]
            )

            ba = st.selectbox(
                "Bacteria",
                ["notpresent", "present"]
            )

            bgr = st.number_input(
                "Blood Glucose Random",
                value=121.0
            )

            bu = st.number_input(
                "Blood Urea",
                value=36.0
            )

            sc = st.number_input(
                "Serum Creatinine",
                value=1.2
            )

        with col2:

            sod = st.number_input(
                "Sodium",
                value=138.0
            )

            pot = st.number_input(
                "Potassium",
                value=4.5
            )

            hemo = st.number_input(
                "Hemoglobin",
                value=13.0
            )

            pcv = st.number_input(
                "Packed Cell Volume",
                value=40.0
            )

            wc = st.number_input(
                "White Blood Cell Count",
                value=8000.0
            )

            rc = st.number_input(
                "Red Blood Cell Count",
                value=4.5
            )

            htn = st.selectbox(
                "Hypertension",
                ["no", "yes"]
            )

            dm = st.selectbox(
                "Diabetes Mellitus",
                ["no", "yes"]
            )

            cad = st.selectbox(
                "Coronary Artery Disease",
                ["no", "yes"]
            )

            appet = st.selectbox(
                "Appetite",
                ["good", "poor"]
            )

            pe = st.selectbox(
                "Pedal Edema",
                ["no", "yes"]
            )

            ane = st.selectbox(
                "Anemia",
                ["no", "yes"]
            )

        submitted = st.form_submit_button(
            "Predict CKD",
            type="primary"
        )

    if submitted:

        patient_data = {

            "age": age,
            "bp": bp,
            "sg": sg,
            "al": al,
            "su": su,
            "rbc": rbc,
            "pc": pc,
            "pcc": pcc,
            "ba": ba,
            "bgr": bgr,
            "bu": bu,
            "sc": sc,
            "sod": sod,
            "pot": pot,
            "hemo": hemo,
            "pcv": pcv,
            "wc": wc,
            "rc": rc,
            "htn": htn,
            "dm": dm,
            "cad": cad,
            "appet": appet,
            "pe": pe,
            "ane": ane

        }

        try:

            prediction, probability = make_prediction(
                "CKD",
                patient_data
            )

            show_prediction(
                "Chronic Kidney Disease",
                prediction,
                probability
            )

        except Exception as e:

            st.error("Prediction failed.")
            st.exception(e)


# ============================================================
# 9. FOOTER
# ============================================================

st.divider()

st.caption(
    "M.Tech Research Prototype | Multi-Disease Risk Prediction | "
    "Stacking Ensemble Learning | SHAP + LIME"
)
