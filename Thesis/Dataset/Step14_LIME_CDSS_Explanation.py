
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer

print("=" * 65)
print("STEP 14 - LIME CDSS EXPLAINABILITY")
print("=" * 65)

# Load trained stacking models
models = joblib.load("multi_disease_stacking_models.pkl")

output_folder = "Step14_LIME_Results"
os.makedirs(output_folder, exist_ok=True)

# Categorical columns used during model training
categorical_features = {
    "Diabetes": [],
    "Heart": [
        "gender", "cholesterol", "gluc",
        "smoke", "alco", "active"
    ],
    "CKD": [
        "rbc", "pc", "pcc", "ba", "htn",
        "dm", "cad", "appet", "pe", "ane"
    ]
}

for disease, data in models.items():

    print("\nDisease:", disease)
    print("-" * 65)

    model = data["model"]
    features = data["feature_names"]

    # Load train and test datasets
    train_file = {
        "Diabetes": "diabetes_train.csv",
        "Heart": "heart_train.csv",
        "CKD": "ckd_train.csv"
    }[disease]

    test_file = {
        "Diabetes": "diabetes_test.csv",
        "Heart": "heart_test.csv",
        "CKD": "ckd_test.csv"
    }[disease]

    train_data = pd.read_csv(train_file)
    test_data = pd.read_csv(test_file)

    X_train = train_data[features].copy()
    X_test = test_data[features].copy()

    cat_cols = categorical_features[disease]

    # Prepare data for LIME
    X_train_encoded = X_train.copy()
    X_test_encoded = X_test.copy()

    category_maps = {}
    categorical_indices = []
    categorical_names = {}

    for col in features:

        if col in cat_cols:

            categories = list(
                pd.concat(
                    [X_train[col], X_test[col]]
                ).dropna().unique()
            )

            category_maps[col] = categories

            mode_value = X_train[col].mode()

            if len(mode_value) > 0:
                fill_value = mode_value.iloc[0]
            else:
                fill_value = categories[0]

            X_train_encoded[col] = X_train[col].fillna(fill_value)
            X_test_encoded[col] = X_test[col].fillna(fill_value)

            X_train_encoded[col] = (
                X_train_encoded[col].map(
                    {value: i for i, value in enumerate(categories)}
                )
            )

            X_test_encoded[col] = (
                X_test_encoded[col].map(
                    {value: i for i, value in enumerate(categories)}
                )
            )

            index = features.index(col)
            categorical_indices.append(index)

            categorical_names[index] = [
                str(value) for value in categories
            ]

        else:

            X_train_encoded[col] = pd.to_numeric(
                X_train_encoded[col], errors="coerce"
            )

            X_test_encoded[col] = pd.to_numeric(
                X_test_encoded[col], errors="coerce"
            )

            median_value = X_train_encoded[col].median()

            X_train_encoded[col] = (
                X_train_encoded[col].fillna(median_value)
            )

            X_test_encoded[col] = (
                X_test_encoded[col].fillna(median_value)
            )

    X_train_array = X_train_encoded.to_numpy(dtype=float)
    X_test_array = X_test_encoded.to_numpy(dtype=float)

    # Convert LIME encoded input back to original model input
    def predict_function(values):

        input_df = pd.DataFrame(
            values,
            columns=features
        )

        for col, categories in category_maps.items():

            def decode(value):
                index = int(round(value))

                if 0 <= index < len(categories):
                    return categories[index]

                return categories[0]

            input_df[col] = input_df[col].apply(decode)

        return model.predict_proba(input_df)

    # Create LIME explainer
    explainer = LimeTabularExplainer(
        training_data=X_train_array,
        feature_names=features,
        categorical_features=categorical_indices,
        categorical_names=categorical_names,
        class_names=["Class 0", "Class 1"],
        mode="classification",
        discretize_continuous=True,
        random_state=42
    )

    disease_folder = os.path.join(
        output_folder, disease
    )
    os.makedirs(disease_folder, exist_ok=True)

    print("Training Records:", len(X_train))
    print("Testing Records:", len(X_test))
    print("Total Features:", len(features))

    print("\nGenerating 5 Individual Explanations...")

    results = []

    sample_count = min(5, len(X_test))

    for i in range(sample_count):

        instance = X_test_array[i]

        probabilities = predict_function(
            instance.reshape(1, -1)
        )[0]

        prediction = int(np.argmax(probabilities))

        explanation = explainer.explain_instance(
            data_row=instance,
            predict_fn=predict_function,
            num_features=len(features),
            labels=(0, 1),
            num_samples=1000
        )

        # Save HTML explanation
        html_file = os.path.join(
            disease_folder,
            f"LIME_Explanation_{i+1}.html"
        )

        explanation.save_to_file(html_file)

        # Save PNG explanation
        fig = explanation.as_pyplot_figure(
            label=prediction
        )

        plt.tight_layout()

        fig.savefig(
            os.path.join(
                disease_folder,
                f"LIME_Explanation_{i+1}.png"
            ),
            bbox_inches="tight"
        )

        plt.close(fig)

        # Save feature contributions
        for feature, contribution in explanation.as_list(
            label=prediction
        ):

            results.append({
                "Sample": i + 1,
                "Predicted_Class": prediction,
                "Positive_Class_Probability": probabilities[1],
                "Feature_Contribution": feature,
                "LIME_Weight": contribution
            })

        print(
            f"Sample {i+1}: "
            f"Predicted Class = {prediction}, "
            f"Class 1 Probability = {probabilities[1]:.4f}"
        )

    # Save CSV
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        os.path.join(
            disease_folder,
            "LIME_Explanations.csv"
        ),
        index=False
    )

    print("\nLIME Results Saved:", disease_folder)

print("\n" + "=" * 65)
print("STEP 14 LIME ANALYSIS COMPLETED")
print("=" * 65)
