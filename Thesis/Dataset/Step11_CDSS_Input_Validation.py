
import joblib
import pandas as pd

# Load trained stacking models
models = joblib.load("multi_disease_stacking_models.pkl")

print("=" * 65)
print("CDSS INPUT VALIDATION")
print("=" * 65)

for disease, data in models.items():

    model = data["model"]
    feature_names = data["feature_names"]

    print("\nDisease:", disease)
    print("-" * 65)

    print("Target Column:", data["target_column"])
    print("Total Input Features:", len(feature_names))

    print("\nRequired Input Features:")

    for i, feature in enumerate(feature_names, start=1):
        print(f"{i}. {feature}")

    print("\nModel Classes:")

    print(model.classes_)

    print("\nInput Validation:")

    if len(feature_names) > 0:
        print("Status: Input features available")
    else:
        print("Status: Input features missing")

print("\n" + "=" * 65)
print("INPUT VALIDATION INSPECTION COMPLETED")
print("=" * 65)
