
import pandas as pd

# 1. Load Diabetes Dataset
diabetes_columns = [
    'Outcome', 'Pregnancies', 'Glucose',
    'BloodPressure', 'SkinThickness', 'Insulin',
    'BMI', 'DiabetesPedigreeFunction', 'Age'
]

diabetes = pd.read_csv(
    'diabetes.csv',
    header=None,
    names=diabetes_columns
)

# 2. Load CKD Dataset
ckd = pd.read_csv('chronic_kidney_disease.csv')

# 3. Load Heart Dataset
# Important: Heart CSV uses semicolon separator
heart = pd.read_csv('cardio_train.csv', sep=';')

# 4. Display dataset information
datasets = {
    'Diabetes': diabetes,
    'Kidney Disease': ckd,
    'Heart Disease': heart
}

for name, df in datasets.items():

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print("Shape:", df.shape)

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDataset Information:")
    df.info()

import pandas as pd

# ==================================
# 1. LOAD HEART DATASET
# ==================================

heart = pd.read_csv("cardio_train.csv", sep=";")

# Remove ID because it is only a record identifier
heart = heart.drop(columns=["id"])

# Convert age from days into years
heart["age_years"] = (heart["age"] / 365.25).round(1)
heart = heart.drop(columns=["age"])

print("HEART DATASET")
print("Shape:", heart.shape)
print("Missing values:", heart.isnull().sum().sum())
print(heart.head())


# ==================================
# 2. LOAD CKD DATASET
# ==================================

ckd = pd.read_csv("chronic_kidney_disease.csv")

# Remove ID
ckd = ckd.drop(columns=["id"])

# Remove extra spaces from text columns
for col in ckd.select_dtypes(include="object").columns:
    ckd[col] = ckd[col].str.strip()

# Standardize target labels
ckd["classification"] = (
    ckd["classification"].str.lower()
)

print("\nCKD DATASET")
print("Shape:", ckd.shape)
print("Target values:")
print(ckd["classification"].value_counts())
print("Missing values:")
print(ckd.isnull().sum())


# ==================================
# 3. SAVE CLEANED COPIES
# ==================================

heart.to_csv("heart_cleaned.csv", index=False)
ckd.to_csv("ckd_cleaned.csv", index=False)

print("\nCleaned copies saved successfully!")
