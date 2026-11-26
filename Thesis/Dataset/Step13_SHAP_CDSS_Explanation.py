
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
import os

print("=" * 65)
print("STEP 13 - SHAP CDSS EXPLAINABILITY")
print("=" * 65)

# Load trained models
models = joblib.load("multi_disease_stacking_models.pkl")

# Output folder
output_folder = "Step13_SHAP_Results"
os.makedirs(output_folder, exist_ok=True)

for disease, data in models.items():

    print("\nDisease:", disease)
    print("-" * 65)

    model = data["model"]
    features = data["feature_names"]

    # Load corresponding test dataset
    if disease == "Diabetes":
        test_data = pd.read_csv("diabetes_test.csv")
        target = "Outcome"

    elif disease == "Heart":
        test_data = pd.read_csv("heart_test.csv")
        target = "cardio"

    else:
        test_data = pd.read_csv("ckd_test.csv")
        target = "classification"

    X_test = test_data[features].copy()

    # Use a small sample for SHAP
    X_sample = X_test.head(20)

    print("Test Records:", len(X_test))
    print("SHAP Sample Records:", len(X_sample))
    print("Features:", len(features))

    # Prediction probability function
    def predict_function(X):
        X_df = pd.DataFrame(X, columns=features)
        return model.predict_proba(X_df)[:, 1]

    # SHAP Permutation Explainer
    background = X_test.head(20)

    explainer = shap.PermutationExplainer(
        predict_function,
        shap.maskers.Independent(background)
    )

    shap_values = explainer(
        X_sample,
        max_evals=2 * len(features) + 1
    )

    # Disease folder
    disease_folder = os.path.join(output_folder, disease)
    os.makedirs(disease_folder, exist_ok=True)

    # Save SHAP values
    values = shap_values.values

    shap_df = pd.DataFrame(
        values,
        columns=features
    )

    shap_df.to_csv(
        os.path.join(disease_folder, "SHAP_Values.csv"),
        index=False
    )

    # Feature importance
    importance = pd.DataFrame({
        "Feature": features,
        "SHAP_Importance": abs(values).mean(axis=0)
    })

    importance = importance.sort_values(
        by="SHAP_Importance",
        ascending=False
    )

    importance.to_csv(
        os.path.join(disease_folder, "SHAP_Feature_Importance.csv"),
        index=False
    )

    print("\nTop 5 Important Features:")
    print(importance.head(5).to_string(index=False))

    # SHAP Summary Plot
    plt.figure()
    shap.summary_plot(
        shap_values,
        X_sample,
        show=False
    )

    plt.savefig(
        os.path.join(disease_folder, "SHAP_Summary.png"),
        bbox_inches="tight"
    )
    plt.close()

    # SHAP Bar Plot
    plt.figure()
    shap.summary_plot(
        shap_values,
        X_sample,
        plot_type="bar",
        show=False
    )

    plt.savefig(
        os.path.join(disease_folder, "SHAP_Bar.png"),
        bbox_inches="tight"
    )
    plt.close()

    print("\nSHAP Results Saved:", disease_folder)

print("\n" + "=" * 65)
print("STEP 13 SHAP ANALYSIS COMPLETED")
print("=" * 65)
