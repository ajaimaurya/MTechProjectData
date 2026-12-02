
import streamlit as st
import joblib
import pandas as pd

# Load trained stacking models
models = joblib.load("multi_disease_stacking_models.pkl")

st.set_page_config(
    page_title="Multi-Disease CDSS",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Multi-Disease Clinical Decision Support System")

st.write(
    "Explainable AI and Machine Learning-Based "
    "Multi-Disease Risk Prediction"
)

st.divider()

disease = st.selectbox(
    "Select Disease",
    ["Diabetes", "Heart", "CKD"]
)

model_data = models[disease]
model = model_data["model"]
features = model_data["feature_names"]

st.subheader(f"{disease} Risk Prediction")
st.write("### Patient Information")

input_data = {}
submitted = False


# ================= DIABETES FORM =================

if disease == "Diabetes":

    with st.form("diabetes_form"):

        col1, col2 = st.columns(2)

        with col1:

            input_data["Pregnancies"] = st.number_input(
                "Pregnancies", min_value=0, value=0
            )

            input_data["Glucose"] = st.number_input(
                "Glucose", min_value=0.0, value=120.0
            )

            input_data["BloodPressure"] = st.number_input(
                "Blood Pressure", min_value=0.0, value=70.0
            )

            input_data["SkinThickness"] = st.number_input(
                "Skin Thickness", min_value=0.0, value=20.0
            )

        with col2:

            input_data["Insulin"] = st.number_input(
                "Insulin", min_value=0.0, value=80.0
            )

            input_data["BMI"] = st.number_input(
                "BMI", min_value=0.0, value=25.0
            )

            input_data["DiabetesPedigreeFunction"] = st.number_input(
                "Diabetes Pedigree Function",
                min_value=0.0, value=0.5
            )

            input_data["Age"] = st.number_input(
                "Age", min_value=1, value=30
            )

        submitted = st.form_submit_button(
            "Predict Diabetes Risk"
        )


# ================= HEART FORM =================

elif disease == "Heart":

    with st.form("heart_form"):

        col1, col2 = st.columns(2)

        with col1:

            input_data["gender"] = st.selectbox(
                "Gender",
                [1, 2],
                format_func=lambda x:
                "Female (1)" if x == 1 else "Male (2)"
            )

            input_data["height"] = st.number_input(
                "Height (cm)", min_value=1, value=165
            )

            input_data["weight"] = st.number_input(
                "Weight (kg)", min_value=1.0, value=70.0
            )

            input_data["ap_hi"] = st.number_input(
                "Systolic Blood Pressure",
                min_value=1, value=120
            )

            input_data["ap_lo"] = st.number_input(
                "Diastolic Blood Pressure",
                min_value=1, value=80
            )

            input_data["cholesterol"] = st.selectbox(
                "Cholesterol Level", [1, 2, 3]
            )

        with col2:

            input_data["gluc"] = st.selectbox(
                "Glucose Level", [1, 2, 3]
            )

            input_data["smoke"] = st.selectbox(
                "Smoking",
                [0, 1],
                format_func=lambda x:
                "No" if x == 0 else "Yes"
            )

            input_data["alco"] = st.selectbox(
                "Alcohol Intake",
                [0, 1],
                format_func=lambda x:
                "No" if x == 0 else "Yes"
            )

            input_data["active"] = st.selectbox(
                "Physical Activity",
                [0, 1],
                format_func=lambda x:
                "No" if x == 0 else "Yes"
            )

            input_data["age_years"] = st.number_input(
                "Age (Years)", min_value=1.0, value=40.0
            )

        submitted = st.form_submit_button(
            "Predict Heart Disease Risk"
        )


# ================= CKD FORM =================

else:

    with st.form("ckd_form"):

        col1, col2 = st.columns(2)

        with col1:

            input_data["age"] = st.number_input(
                "Age", min_value=1.0, value=45.0
            )

            input_data["bp"] = st.number_input(
                "Blood Pressure", min_value=1.0, value=80.0
            )

            input_data["sg"] = st.number_input(
                "Specific Gravity",
                min_value=1.0,
                max_value=1.1,
                value=1.020,
                format="%.3f"
            )

            input_data["al"] = st.selectbox(
                "Albumin", [0, 1, 2, 3, 4, 5]
            )

            input_data["su"] = st.selectbox(
                "Sugar", [0, 1, 2, 3, 4, 5]
            )

            input_data["rbc"] = st.selectbox(
                "Red Blood Cells",
                ["normal", "abnormal"]
            )

            input_data["pc"] = st.selectbox(
                "Pus Cell",
                ["normal", "abnormal"]
            )

            input_data["pcc"] = st.selectbox(
                "Pus Cell Clumps",
                ["notpresent", "present"]
            )

            input_data["ba"] = st.selectbox(
                "Bacteria",
                ["notpresent", "present"]
            )

            input_data["bgr"] = st.number_input(
                "Blood Glucose Random",
                min_value=0.0, value=121.0
            )

            input_data["bu"] = st.number_input(
                "Blood Urea",
                min_value=0.0, value=36.0
            )

            input_data["sc"] = st.number_input(
                "Serum Creatinine",
                min_value=0.0, value=1.2
            )

        with col2:

            input_data["sod"] = st.number_input(
                "Sodium", min_value=0.0, value=138.0
            )

            input_data["pot"] = st.number_input(
                "Potassium", min_value=0.0, value=4.5
            )

            input_data["hemo"] = st.number_input(
                "Hemoglobin", min_value=0.0, value=15.0
            )

            input_data["pcv"] = st.number_input(
                "Packed Cell Volume",
                min_value=0.0, value=44.0
            )

            input_data["wc"] = st.number_input(
                "White Blood Cell Count",
                min_value=0.0, value=8000.0
            )

            input_data["rc"] = st.number_input(
                "Red Blood Cell Count",
                min_value=0.0, value=5.0
            )

            input_data["htn"] = st.selectbox(
                "Hypertension", ["no", "yes"]
            )

            input_data["dm"] = st.selectbox(
                "Diabetes Mellitus", ["no", "yes"]
            )

            input_data["cad"] = st.selectbox(
                "Coronary Artery Disease", ["no", "yes"]
            )

            input_data["appet"] = st.selectbox(
                "Appetite", ["good", "poor"]
            )

            input_data["pe"] = st.selectbox(
                "Pedal Edema", ["no", "yes"]
            )

            input_data["ane"] = st.selectbox(
                "Anemia", ["no", "yes"]
            )

        submitted = st.form_submit_button(
            "Predict CKD Risk"
        )


# ================= PREDICTION =================

if submitted:

    try:

        # Arrange inputs in exact training feature order
        input_df = pd.DataFrame(
            [[input_data[f] for f in features]],
            columns=features
        )

        prediction = model.predict(input_df)[0]

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:

            st.error(
                "Model Prediction: Positive Class (1)"
            )

        else:

            st.success(
                "Model Prediction: Negative Class (0)"
            )

        # Display probability
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            positive_index = list(model.classes_).index(1)

            risk_probability = (
                probabilities[positive_index] * 100
            )

            st.metric(
                "Positive Class Probability",
                f"{risk_probability:.2f}%"
            )

        st.warning(
            "This is an academic research prototype, "
            "not a medical diagnosis. Consult a qualified doctor."
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")
