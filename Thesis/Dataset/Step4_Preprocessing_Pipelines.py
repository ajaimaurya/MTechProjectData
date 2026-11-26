
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# ==========================================
# 1. LOAD TRAINING AND TESTING DATA
# ==========================================

datasets = {}

for name in ["diabetes", "heart", "ckd"]:

    train = pd.read_csv(f"{name}_train.csv")
    test = pd.read_csv(f"{name}_test.csv")

    X_train = train.drop("target", axis=1)
    y_train = train["target"]

    X_test = test.drop("target", axis=1)
    y_test = test["target"]

    # CKD: convert numeric-looking columns into numbers
    if name == "ckd":

        numeric_columns = [
            "age", "bp", "sg", "al", "su", "bgr",
            "bu", "sc", "sod", "pot", "hemo",
            "pcv", "wc", "rc"
        ]

        for col in numeric_columns:
            X_train[col] = pd.to_numeric(
                X_train[col], errors="coerce"
            )
            X_test[col] = pd.to_numeric(
                X_test[col], errors="coerce"
            )

    # Heart: these columns represent categories
    if name == "heart":
        categorical_columns = [
            "gender", "cholesterol", "gluc",
            "smoke", "alco", "active"
        ]
    elif name == "ckd":
        categorical_columns = [
            col for col in X_train.columns
            if col not in numeric_columns
        ]
    else:
        categorical_columns = []

    # Identify numerical columns
    numerical_columns = [
        col for col in X_train.columns
        if col not in categorical_columns
    ]

    # Store data and feature information
    datasets[name] = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "numeric": numerical_columns,
        "categorical": categorical_columns
    }

# ==========================================
# 2. CREATE PREPROCESSING FUNCTION
# ==========================================

def create_preprocessor(numeric, categorical):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical)
    ])

    return preprocessor

# ==========================================
# 3. CHECK PREPROCESSING CONFIGURATION
# ==========================================

for name, data in datasets.items():

    preprocessor = create_preprocessor(
        data["numeric"],
        data["categorical"]
    )

    print("\n" + "=" * 45)
    print(name.upper())

    print("Numerical features:")
    print(data["numeric"])

    print("\nCategorical features:")
    print(data["categorical"])

    print("\nTraining records:", len(data["X_train"]))
    print("Testing records:", len(data["X_test"]))

    print("Preprocessing pipeline created successfully!")

print("\nAll preprocessing configurations are ready!")
