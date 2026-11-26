
# ============================================================
# STEP 3: TRAIN TEST SPLIT
# Diabetes + Heart Disease + CKD
# ============================================================

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ============================================================
# COMMON FUNCTION: TRAIN TEST SPLIT
# ============================================================

def split_dataset(df, target, dataset_name):

    print("\nProcessing", dataset_name, "Dataset...")

    # Check target column
    if target not in df.columns:
        raise ValueError(
            f"{dataset_name}: Target column '{target}' not found."
        )

    # Remove rows having missing target
    df = df.dropna(subset=[target]).copy()

    # Separate features and target
    X = df.drop(columns=[target])
    y = df[target]

    # Check target classes
    if y.nunique() != 2:
        raise ValueError(
            f"{dataset_name}: Expected 2 target classes, "
            f"but found {y.unique().tolist()}"
        )

    # Check missing target
    if y.isna().any():
        raise ValueError(
            f"{dataset_name}: Target contains missing values."
        )

    print("\nTarget distribution:")
    print(y.value_counts())

    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Add target as last column
    train_df = X_train.copy()
    train_df[target] = y_train

    test_df = X_test.copy()
    test_df[target] = y_test

    # Save CSV files
    train_df.to_csv(
        f"{dataset_name.lower()}_train.csv",
        index=False
    )

    test_df.to_csv(
        f"{dataset_name.lower()}_test.csv",
        index=False
    )

    print("\nTraining records:", len(train_df))
    print("Testing records:", len(test_df))

    print("\nTraining target distribution:")
    print(train_df[target].value_counts())

    print("\nTesting target distribution:")
    print(test_df[target].value_counts())

    print(f"\n{dataset_name} split completed successfully.")

    return train_df, test_df


# ============================================================
# 1. DIABETES DATASET
# ============================================================

print("\n" + "=" * 55)
print("DIABETES DATASET")
print("=" * 55)

diabetes_columns = [
    "Outcome",
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

diabetes = pd.read_csv(
    "diabetes.csv",
    header=None
)

if diabetes.shape[1] != 9:
    raise ValueError(
        f"Diabetes dataset must have 9 columns. "
        f"Found {diabetes.shape[1]} columns."
    )

diabetes.columns = diabetes_columns

# Convert target into numeric format
diabetes["Outcome"] = pd.to_numeric(
    diabetes["Outcome"],
    errors="coerce"
)

if diabetes["Outcome"].isna().any():
    raise ValueError("Invalid values found in Diabetes Outcome.")

if not set(diabetes["Outcome"].unique()).issubset({0, 1}):
    raise ValueError("Diabetes Outcome must contain only 0 and 1.")

diabetes_train, diabetes_test = split_dataset(
    diabetes,
    "Outcome",
    "Diabetes"
)


# ============================================================
# 2. HEART DISEASE DATASET
# ============================================================

print("\n" + "=" * 55)
print("HEART DISEASE DATASET")
print("=" * 55)

heart = pd.read_csv("heart_cleaned.csv")

# Convert target into numeric format
heart["cardio"] = pd.to_numeric(
    heart["cardio"],
    errors="coerce"
)

if heart["cardio"].isna().any():
    raise ValueError("Invalid or missing values in Heart target.")

if not set(heart["cardio"].unique()).issubset({0, 1}):
    raise ValueError("Heart target must contain only 0 and 1.")

heart_train, heart_test = split_dataset(
    heart,
    "cardio",
    "Heart"
)


# ============================================================
# 3. CHRONIC KIDNEY DISEASE DATASET
# ============================================================

print("\n" + "=" * 55)
print("CHRONIC KIDNEY DISEASE DATASET")
print("=" * 55)

ckd = pd.read_csv("ckd_cleaned.csv")

# Normalize CKD target values
ckd["classification"] = (
    ckd["classification"]
    .astype("string")
    .str.strip()
    .str.lower()
)

if ckd["classification"].isna().any():
    raise ValueError("Missing values found in CKD target.")

valid_ckd_classes = {"ckd", "notckd"}

if not set(ckd["classification"].unique()).issubset(
    valid_ckd_classes
):
    raise ValueError(
        "Unexpected CKD target values: "
        f"{ckd['classification'].unique().tolist()}"
    )

ckd_train, ckd_test = split_dataset(
    ckd,
    "classification",
    "CKD"
)


# ============================================================
# 4. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 55)
print("ALL DATASETS SPLIT COMPLETED")
print("=" * 55)

print("\nDiabetes: 614 Training | 154 Testing")
print("Heart:    56000 Training | 14000 Testing")
print("CKD:      320 Training | 80 Testing")

print("\nGenerated Files:")
print("1. diabetes_train.csv")
print("2. diabetes_test.csv")
print("3. heart_train.csv")
print("4. heart_test.csv")
print("5. ckd_train.csv")
print("6. ckd_test.csv")

print("\nAll CSV files saved successfully.")
