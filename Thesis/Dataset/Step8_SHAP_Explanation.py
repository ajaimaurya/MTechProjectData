
# ============================================================
# STEP 8.5: LIME EXPLANATION FOR MULTI-DISEASE STACKING MODEL
# ============================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer


# ============================================================
# 1. LOAD SAVED STACKING MODELS
# ============================================================

models = joblib.load("multi_disease_stacking_models.pkl")

os.makedirs("LIME_Results", exist_ok=True)

TRAIN_FILES = {
    "Diabetes": "diabetes_train.csv",
    "Heart": "heart_train.csv",
    "CKD": "ckd_train.csv"
}

TEST_FILES = {
    "Diabetes": "diabetes_test.csv",
    "Heart": "heart_test.csv",
    "CKD": "ckd_test.csv"
}


# ============================================================
# 2. DATA CLEANING
# ============================================================

def clean_data(df):

    df = df.copy()

    missing_values = [
        "", "?", "nan", "NaN", "NA",
        "N/A", "None", "null"
    ]

    for col in df.columns:

        if df[col].dtype == "object":

            df[col] = df[col].map(
                lambda x: x.strip() if isinstance(x, str) else x
            )

            df[col] = df[col].replace(
                missing_values, np.nan
            )

    return df


# ============================================================
# 3. PREPARE FEATURES
# ============================================================

def prepare_features(dataset_name, df, feature_names):

    X = df[feature_names].copy()

    if dataset_name == "Diabetes":

        zero_columns = [
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI"
        ]

        for col in zero_columns:

            X[col] = pd.to_numeric(
                X[col], errors="coerce"
            )

            X[col] = X[col].replace(0, np.nan)

    elif dataset_name == "Heart":

        categorical_columns = [
            "gender",
            "cholesterol",
            "gluc",
            "smoke",
            "alco",
            "active"
        ]

        for col in categorical_columns:
            X[col] = X[col].astype("object")

        numeric_columns = [
            col for col in feature_names
            if col not in categorical_columns
        ]

        for col in numeric_columns:

            X[col] = pd.to_numeric(
                X[col], errors="coerce"
            )

    elif dataset_name == "CKD":

        numeric_columns = [
            "age", "bp", "sg", "al", "su",
            "bgr", "bu", "sc", "sod", "pot",
            "hemo", "pcv", "wc", "rc"
        ]

        for col in numeric_columns:

            X[col] = pd.to_numeric(
                X[col], errors="coerce"
            )

        categorical_columns = [
            col for col in feature_names
            if col not in numeric_columns
        ]

        for col in categorical_columns:
            X[col] = X[col].astype("object")

    return X


# ============================================================
# 4. GENERATE LIME EXPLANATIONS
# ============================================================

def generate_lime(dataset_name, details):

    print("\n" + "=" * 65)
    print("LIME EXPLANATION:", dataset_name.upper())
    print("=" * 65)

    model = details["model"]
    feature_names = details["feature_names"]

    # --------------------------------------------------------
    # LOAD TRAINING DATA
    # --------------------------------------------------------

    train_df = pd.read_csv(
        TRAIN_FILES[dataset_name]
    )

    train_df = clean_data(train_df)

    X_train = prepare_features(
        dataset_name,
        train_df,
        feature_names
    )

    # --------------------------------------------------------
    # LOAD TEST DATA
    # --------------------------------------------------------

    test_df = pd.read_csv(
        TEST_FILES[dataset_name]
    )

    test_df = clean_data(test_df)

    X_test = prepare_features(
        dataset_name,
        test_df,
        feature_names
    )

    # --------------------------------------------------------
    # IDENTIFY CATEGORICAL FEATURES
    # --------------------------------------------------------

    categorical_columns = X_train.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    categorical_indices = [
        feature_names.index(col)
        for col in categorical_columns
    ]

    print("Categorical features:", categorical_columns)

    # --------------------------------------------------------
    # ENCODE CATEGORICAL FEATURES
    # --------------------------------------------------------

    category_maps = {}
    category_names = {}

    MISSING_CATEGORY = "__MISSING__"

    for col in categorical_columns:

        categories = (
            X_train[col]
            .dropna()
            .unique()
            .tolist()
        )

        categories.append(MISSING_CATEGORY)

        category_maps[col] = {
            value: index
            for index, value in enumerate(categories)
        }

        category_names[
            feature_names.index(col)
        ] = [
            str(value) for value in categories
        ]

    def encode_data(data):

        encoded = data.copy()

        for col in categorical_columns:

            encoded[col] = encoded[col].map(
                category_maps[col]
            )

            missing_code = category_maps[col][
                MISSING_CATEGORY
            ]

            encoded[col] = encoded[col].fillna(
                missing_code
            )

        return encoded

    # --------------------------------------------------------
    # DECODE CATEGORICAL FEATURES
    # --------------------------------------------------------

    def decode_data(data):

        decoded = pd.DataFrame(
            data,
            columns=feature_names
        )

        for col in categorical_columns:

            reverse_map = {
                index: value
                for value, index in category_maps[col].items()
            }

            decoded[col] = (
                decoded[col]
                .round()
                .map(reverse_map)
            )

            decoded[col] = decoded[col].replace(
                MISSING_CATEGORY, np.nan
            )

        return decoded

    X_train_encoded = encode_data(X_train)

    X_test_encoded = encode_data(X_test)

    # --------------------------------------------------------
    # HANDLE MISSING NUMERIC VALUES
    # --------------------------------------------------------

    numeric_columns = [
        col for col in feature_names
        if col not in categorical_columns
    ]

    for col in numeric_columns:

        median_value = X_train[col].median()

        if pd.isna(median_value):
            median_value = 0

        X_train_encoded[col] = (
            X_train_encoded[col].fillna(median_value)
        )

        X_test_encoded[col] = (
            X_test_encoded[col].fillna(median_value)
        )

    # --------------------------------------------------------
    # CONVERT TO NUMPY ARRAYS
    # --------------------------------------------------------

    training_data = X_train_encoded[
        feature_names
    ].to_numpy(dtype=float)

    test_data = X_test_encoded[
        feature_names
    ].to_numpy(dtype=float)

    print("Training records:", len(training_data))
    print("Test records:", len(test_data))
    print("Total features:", len(feature_names))

    # --------------------------------------------------------
    # MODEL PREDICTION FUNCTION
    # --------------------------------------------------------

    def predict_probability(data):

        input_df = pd.DataFrame(
            data,
            columns=feature_names
        )

        input_df = decode_data(input_df)

        probabilities = model.predict_proba(
            input_df
        )

        # Ensure columns follow class order [0, 1]
        class_order = list(model.classes_)

        probabilities = probabilities[
            :,
            [class_order.index(0), class_order.index(1)]
        ]

        return probabilities

    # --------------------------------------------------------
    # CREATE LIME EXPLAINER
    # --------------------------------------------------------

    print("\nCreating LIME explainer...")

    explainer = LimeTabularExplainer(

        training_data=training_data,

        feature_names=feature_names,

        class_names=[
            "Negative",
            "Positive"
        ],

        categorical_features=categorical_indices,

        categorical_names=category_names,

        mode="classification",

        discretize_continuous=True,

        random_state=42

    )

    # --------------------------------------------------------
    # OUTPUT DIRECTORY
    # --------------------------------------------------------

    output_dir = os.path.join(
        "LIME_Results",
        dataset_name
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    # --------------------------------------------------------
    # EXPLAIN FIVE TEST RECORDS
    # --------------------------------------------------------

    number_of_records = min(
        5,
        len(test_data)
    )

    all_explanations = []

    print("\nGenerating individual explanations...")

    for i in range(number_of_records):

        print("\nExplaining patient:", i + 1)

        # ----------------------------------------------------
        # GENERATE EXPLANATION FOR BOTH CLASSES
        # ----------------------------------------------------

        explanation = explainer.explain_instance(

            data_row=test_data[i],

            predict_fn=predict_probability,

            labels=(0, 1),

            num_features=len(feature_names),

            num_samples=1000

        )

        # ----------------------------------------------------
        # PREDICT PATIENT RISK
        # ----------------------------------------------------

        prediction = predict_probability(
            test_data[i].reshape(1, -1)
        )[0]

        predicted_class = int(
            np.argmax(prediction)
        )

        positive_probability = prediction[1]

        print(
            "Predicted class:",
            predicted_class
        )

        print(
            "Positive class probability:",
            round(positive_probability, 4)
        )

        # ----------------------------------------------------
        # SAVE HTML EXPLANATION
        # ----------------------------------------------------

        html_path = os.path.join(
            output_dir,
            f"LIME_Patient_{i + 1}.html"
        )

        explanation.save_to_file(
            html_path,
            labels=(predicted_class,)
        )

        # ----------------------------------------------------
        # SAVE LIME PLOT
        # ----------------------------------------------------

        fig = explanation.as_pyplot_figure(
            label=predicted_class
        )

        plt.title(
            dataset_name
            + " - LIME Patient "
            + str(i + 1)
        )

        plt.tight_layout()

        fig.savefig(
            os.path.join(
                output_dir,
                f"LIME_Patient_{i + 1}.png"
            ),
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        # ----------------------------------------------------
        # SAVE FEATURE CONTRIBUTIONS
        # ----------------------------------------------------

        local_explanation = explanation.as_list(
            label=predicted_class
        )

        for feature, contribution in local_explanation:

            all_explanations.append({

                "Patient": i + 1,

                "Predicted_Class": predicted_class,

                "Positive_Probability": positive_probability,

                "Feature": feature,

                "LIME_Contribution": contribution

            })

    # --------------------------------------------------------
    # SAVE ALL EXPLANATIONS IN CSV
    # --------------------------------------------------------

    explanation_df = pd.DataFrame(
        all_explanations
    )

    explanation_df.to_csv(
        os.path.join(
            output_dir,
            "LIME_Explanations.csv"
        ),
        index=False
    )

    print("\nLIME explanations saved.")

    print(
        "Output directory:",
        output_dir
    )

    print(
        "\nLIME explanation completed for:",
        dataset_name
    )


# ============================================================
# 5. MAIN PROGRAM
# ============================================================

def main():

    print("=" * 65)
    print("MULTI-DISEASE LIME EXPLANATION")
    print("=" * 65)

    for dataset_name, details in models.items():

        try:

            generate_lime(
                dataset_name,
                details
            )

        except Exception as error:

            print("\nERROR in", dataset_name)

            print(
                type(error).__name__,
                ":",
                error
            )

            raise

    print("\n" + "=" * 65)

    print("ALL LIME EXPLANATIONS COMPLETED")

    print("=" * 65)

    print(
        "Results saved in: LIME_Results folder"
    )


# ============================================================
# 6. RUN MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
