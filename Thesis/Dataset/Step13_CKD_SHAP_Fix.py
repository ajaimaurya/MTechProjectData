
import os
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 65)
print("STEP 13 - CKD SHAP EXPLANATION")
print("=" * 65)

# Load CKD model
models = joblib.load("multi_disease_stacking_models.pkl")
model = models["CKD"]["model"]
features = models["CKD"]["feature_names"]

# Load CKD test data
test_data = pd.read_csv("ckd_test.csv")
X_test = test_data[features].copy()

# Convert categorical features into numeric codes
# Keep mapping so original values can be restored for prediction
category_maps = {}
X_encoded = X_test.copy()

for col in features:

    if (
        X_test[col].dtype == "object"
        or isinstance(X_test[col].dtype, pd.CategoricalDtype)
    ):
        categories = pd.Index(
            X_test[col].dropna().unique()
        )

        category_maps[col] = list(categories)

        X_encoded[col] = pd.Categorical(
            X_test[col],
            categories=categories
        ).codes.astype(float)

        # -1 represents missing values
        X_encoded.loc[X_encoded[col] == -1, col] = np.nan

    else:
        X_encoded[col] = pd.to_numeric(
            X_encoded[col], errors="coerce"
        )

# Restore original categories before model prediction
def predict_function(values):

    encoded_df = pd.DataFrame(
        values,
        columns=features
    )

    original_df = encoded_df.copy()

    for col, categories in category_maps.items():

        def decode(value):
            if pd.isna(value):
                return np.nan

            index = int(round(value))

            if 0 <= index < len(categories):
                return categories[index]

            return np.nan

        original_df[col] = encoded_df[col].apply(decode)

    return model.predict_proba(original_df)[:, 1]


# Select 20 records
X_sample = X_encoded.head(20)
background = X_encoded.head(20)

print("Test Records:", len(X_test))
print("SHAP Sample Records:", len(X_sample))
print("Total Features:", len(features))
print("Categorical Features:", list(category_maps.keys()))

# SHAP Explainer
explainer = shap.PermutationExplainer(
    predict_function,
    shap.maskers.Independent(background)
)

shap_values = explainer(
    X_sample,
    max_evals=2 * len(features) + 1
)

# Output folder
output_folder = "Step13_SHAP_Results/CKD"
os.makedirs(output_folder, exist_ok=True)

values = shap_values.values

# Save SHAP values
shap_df = pd.DataFrame(
    values,
    columns=features
)

shap_df.to_csv(
    os.path.join(output_folder, "SHAP_Values.csv"),
    index=False
)

# Feature importance
importance = pd.DataFrame({
    "Feature": features,
    "SHAP_Importance": np.abs(values).mean(axis=0)
})

importance = importance.sort_values(
    "SHAP_Importance",
    ascending=False
)

importance.to_csv(
    os.path.join(output_folder, "SHAP_Feature_Importance.csv"),
    index=False
)

print("\nTop 5 Important Features:")
print(importance.head(5).to_string(index=False))

# Summary plot
plt.figure()
shap.summary_plot(
    shap_values,
    X_encoded.head(20),
    show=False
)

plt.savefig(
    os.path.join(output_folder, "SHAP_Summary.png"),
    bbox_inches="tight"
)
plt.close()

# Bar plot
plt.figure()
shap.summary_plot(
    shap_values,
    X_encoded.head(20),
    plot_type="bar",
    show=False
)

plt.savefig(
    os.path.join(output_folder, "SHAP_Bar.png"),
    bbox_inches="tight"
)
plt.close()

print("\nCKD SHAP Results Saved Successfully!")
print("Output Folder:", output_folder)

print("\n" + "=" * 65)
print("CKD SHAP ANALYSIS COMPLETED")
print("=" * 65)
