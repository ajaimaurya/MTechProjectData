
# ============================================================
# STEP 6: STACKING ENSEMBLE FOR MULTI-DISEASE PREDICTION
# Diabetes + Heart Disease + CKD
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.model_selection import StratifiedKFold

from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix
)

from xgboost import XGBClassifier


RANDOM_STATE = 42


# ============================================================
# 1. DATASET CONFIGURATION
# ============================================================

DATASETS = {

    "Diabetes": {
        "train": "diabetes_train.csv",
        "test": "diabetes_test.csv",
        "target": "Outcome"
    },

    "Heart": {
        "train": "heart_train.csv",
        "test": "heart_test.csv",
        "target": "cardio"
    },

    "CKD": {
        "train": "ckd_train.csv",
        "test": "ckd_test.csv",
        "target": "classification"
    }

}


# ============================================================
# 2. READ DATASET FILE
# ============================================================

def read_dataset_file(path, dataset_name):

    df = pd.read_csv(path)

    if dataset_name == "Diabetes":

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

        if "Outcome" not in df.columns:

            df = pd.read_csv(path, header=None)

            if df.shape[1] != 9:

                raise ValueError(
                    f"Diabetes file must contain 9 columns. "
                    f"Found {df.shape[1]} columns."
                )

            df.columns = diabetes_columns

    return df


# ============================================================
# 3. CLEAN MISSING VALUES
# ============================================================

def clean_dataframe(df):

    df = df.copy()

    missing_tokens = [
        "", "?", "nan", "NaN", "NA",
        "N/A", "None", "null"
    ]

    for col in df.columns:

        if (
            pd.api.types.is_object_dtype(df[col])
            or isinstance(df[col].dtype, pd.StringDtype)
        ):

            values = df[col].astype("object")

            values = values.map(
                lambda x: x.strip() if isinstance(x, str) else x
            )

            values = values.replace(
                missing_tokens, np.nan
            )

            df[col] = values

    return df


# ============================================================
# 4. TARGET CONVERSION AND VALIDATION
# ============================================================

def convert_target(y_train, y_test, dataset_name):

    if dataset_name == "CKD":

        mapping = {
            "ckd": 1,
            "notckd": 0,
            "1": 1,
            "0": 0
        }

        y_train = (
            y_train.astype("string")
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", "", regex=True)
            .map(mapping)
        )

        y_test = (
            y_test.astype("string")
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", "", regex=True)
            .map(mapping)
        )

    else:

        original_train = y_train.copy()
        original_test = y_test.copy()

        y_train = pd.to_numeric(
            y_train, errors="coerce"
        )

        y_test = pd.to_numeric(
            y_test, errors="coerce"
        )

        if y_train.isna().any() or y_test.isna().any():

            print("\nInvalid target values in:", dataset_name)

            print("\nTraining target:")
            print(original_train.value_counts(dropna=False))

            print("\nTesting target:")
            print(original_test.value_counts(dropna=False))

            raise ValueError(
                f"Invalid target values in {dataset_name}"
            )

    if y_train.isna().any() or y_test.isna().any():

        raise ValueError(
            f"Missing target values in {dataset_name}"
        )

    valid_values = {0, 1}

    if not set(y_train.unique()).issubset(valid_values):

        raise ValueError(
            f"Unexpected training target values: {set(y_train.unique())}"
        )

    if not set(y_test.unique()).issubset(valid_values):

        raise ValueError(
            f"Unexpected testing target values: {set(y_test.unique())}"
        )

    y_train = y_train.astype(int)
    y_test = y_test.astype(int)

    if y_train.nunique() < 2 or y_test.nunique() < 2:

        raise ValueError(
            f"Both classes must be present in {dataset_name}"
        )

    return y_train, y_test


# ============================================================
# 5. LOAD AND PREPARE DATASET
# ============================================================

def load_dataset(name, config):

    print("\n" + "=" * 60)
    print("STACKING DATASET:", name.upper())
    print("=" * 60)

    train_df = read_dataset_file(config["train"], name)
    test_df = read_dataset_file(config["test"], name)

    train_df = clean_dataframe(train_df)
    test_df = clean_dataframe(test_df)

    target = config["target"]

    if target not in train_df.columns:
        raise ValueError(f"Target {target} missing in training file.")

    if target not in test_df.columns:
        raise ValueError(f"Target {target} missing in testing file.")

    X_train = train_df.drop(columns=[target]).copy()
    X_test = test_df.drop(columns=[target]).copy()

    y_train = train_df[target].copy()
    y_test = test_df[target].copy()

    if set(X_train.columns) != set(X_test.columns):

        raise ValueError(
            f"Training and testing features do not match for {name}"
        )

    X_test = X_test.reindex(columns=X_train.columns)

    # --------------------------------------------------------
    # DIABETES PREPROCESSING
    # --------------------------------------------------------

    if name == "Diabetes":

        zero_columns = [
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI"
        ]

        for col in zero_columns:

            if col in X_train.columns:

                X_train[col] = pd.to_numeric(
                    X_train[col], errors="coerce"
                )

                X_test[col] = pd.to_numeric(
                    X_test[col], errors="coerce"
                )

                X_train[col] = X_train[col].replace(0, np.nan)
                X_test[col] = X_test[col].replace(0, np.nan)

    # --------------------------------------------------------
    # HEART CATEGORICAL FEATURE CONVERSION
    # --------------------------------------------------------

    if name == "Heart":

        categorical_columns = [
            "gender",
            "cholesterol",
            "gluc",
            "smoke",
            "alco",
            "active"
        ]

        for col in categorical_columns:

            if col not in X_train.columns:

                raise ValueError(
                    f"Heart feature {col} not found."
                )

            X_train[col] = X_train[col].astype("object")
            X_test[col] = X_test[col].astype("object")

    # --------------------------------------------------------
    # CKD NUMERIC CONVERSION
    # --------------------------------------------------------

    if name == "CKD":

        numeric_columns = [
            "age", "bp", "sg", "al", "su",
            "bgr", "bu", "sc", "sod", "pot",
            "hemo", "pcv", "wc", "rc"
        ]

        for col in numeric_columns:

            if col in X_train.columns:

                X_train[col] = pd.to_numeric(
                    X_train[col], errors="coerce"
                )

                X_test[col] = pd.to_numeric(
                    X_test[col], errors="coerce"
                )

    # --------------------------------------------------------
    # TARGET CONVERSION
    # --------------------------------------------------------

    y_train, y_test = convert_target(
        y_train, y_test, name
    )

    # --------------------------------------------------------
    # FINAL FEATURE CLEANING
    # --------------------------------------------------------

    X_train = clean_dataframe(X_train)
    X_test = clean_dataframe(X_test)

    # Explicit feature selection for Heart
    if name == "Heart":

        categorical_features = [
            "gender",
            "cholesterol",
            "gluc",
            "smoke",
            "alco",
            "active"
        ]

        numeric_features = [
            col for col in X_train.columns
            if col not in categorical_features
        ]

    else:

        numeric_features = [
            col for col in X_train.columns
            if pd.api.types.is_numeric_dtype(X_train[col])
        ]

        categorical_features = [
            col for col in X_train.columns
            if col not in numeric_features
        ]

    # Convert numeric columns
    for col in numeric_features:

        X_train[col] = pd.to_numeric(
            X_train[col], errors="coerce"
        ).astype("float64")

        X_test[col] = pd.to_numeric(
            X_test[col], errors="coerce"
        ).astype("float64")

    # Convert categorical columns
    for col in categorical_features:

        X_train[col] = X_train[col].astype("object")
        X_test[col] = X_test[col].astype("object")

    # --------------------------------------------------------
    # DATASET INFORMATION
    # --------------------------------------------------------

    print("\nDataset Information")
    print("-" * 40)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print("Numerical features:", len(numeric_features))
    print("Categorical features:", len(categorical_features))

    print("\nNumerical feature names:")
    print(numeric_features)

    print("\nCategorical feature names:")
    print(categorical_features)

    print("\nTraining target distribution:")
    print(y_train.value_counts())

    print("\nTesting target distribution:")
    print(y_test.value_counts())

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        numeric_features,
        categorical_features
    )


# ============================================================
# 6. CREATE PREPROCESSING PIPELINE
# ============================================================

def create_preprocessor(
    numeric_features,
    categorical_features
):

    transformers = []

    if numeric_features:

        numeric_pipeline = Pipeline(steps=[

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "scaler",
                StandardScaler()
            )

        ])

        transformers.append(
            ("num", numeric_pipeline, numeric_features)
        )

    if categorical_features:

        try:

            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True
            )

        except TypeError:

            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse=True
            )

        categorical_pipeline = Pipeline(steps=[

            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),

            (
                "onehot",
                encoder
            )

        ])

        transformers.append(
            ("cat", categorical_pipeline, categorical_features)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


# ============================================================
# 7. CREATE BASE MODELS
# ============================================================

def create_base_models(preprocessor):

    models = [

        (
            "LR",
            Pipeline(steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=3000,
                        random_state=RANDOM_STATE
                    )
                )
            ])
        ),

        (
            "RF",
            Pipeline(steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        random_state=RANDOM_STATE,
                        n_jobs=1
                    )
                )
            ])
        ),

        (
            "DT",
            Pipeline(steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "model",
                    DecisionTreeClassifier(
                        random_state=RANDOM_STATE
                    )
                )
            ])
        ),

        (
            "SVM",
            Pipeline(steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "model",
                    LinearSVC(
                        max_iter=10000,
                        random_state=RANDOM_STATE
                    )
                )
            ])
        ),

        (
            "XGB",
            Pipeline(steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=1
                    )
                )
            ])
        )

    ]

    return models


# ============================================================
# 8. MODEL EVALUATION
# ============================================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0
    )

    probabilities = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(
        y_test,
        probabilities
    )

    results = {

        "Accuracy": accuracy_score(y_test, predictions),

        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),

        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),

        "Specificity": specificity,

        "F1_Score": f1_score(
            y_test, predictions, zero_division=0
        ),

        "ROC_AUC": auc,

        "Balanced_Accuracy": balanced_accuracy_score(
            y_test, predictions
        ),

        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp

    }

    return results


# ============================================================
# 9. MAIN FUNCTION
# ============================================================

def main():

    all_results = []

    trained_models = {}

    for name, config in DATASETS.items():

        (
            X_train,
            X_test,
            y_train,
            y_test,
            numeric_features,
            categorical_features
        ) = load_dataset(name, config)

        preprocessor = create_preprocessor(
            numeric_features,
            categorical_features
        )

        base_models = create_base_models(preprocessor)

        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=RANDOM_STATE
        )

        stacking_model = StackingClassifier(

            estimators=base_models,

            final_estimator=LogisticRegression(
                max_iter=3000,
                random_state=RANDOM_STATE
            ),

            cv=cv,

            stack_method="auto",

            passthrough=False,

            n_jobs=1

        )

        print("\nTraining Stacking Ensemble...")
        print("Please wait...")

        stacking_model.fit(
            X_train,
            y_train
        )

        metrics = evaluate_model(
            stacking_model,
            X_test,
            y_test
        )

        metrics["Dataset"] = name
        metrics["Model"] = "Stacking Ensemble"

        all_results.append(metrics)

        trained_models[name] = {

            "model": stacking_model,

            "feature_names": list(X_train.columns),

            "target_column": config["target"]

        }

        print("\n" + "-" * 50)
        print(name, "STACKING RESULTS")
        print("-" * 50)

        for key, value in metrics.items():

            if isinstance(value, (float, np.floating)):

                print(f"{key}: {value:.4f}")

            else:

                print(f"{key}: {value}")

    # ========================================================
    # 10. SAVE RESULTS
    # ========================================================

    results_df = pd.DataFrame(all_results)

    results_df = results_df[[

        "Dataset",
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "F1_Score",
        "ROC_AUC",
        "Balanced_Accuracy",
        "TN",
        "FP",
        "FN",
        "TP"

    ]]

    results_df.to_csv(
        "Step6_Stacking_Results.csv",
        index=False
    )

    joblib.dump(
        trained_models,
        "multi_disease_stacking_models.pkl"
    )

    print("\n" + "=" * 60)
    print("FINAL STACKING RESULTS")
    print("=" * 60)

    print(results_df.to_string(index=False))

    print("\nFiles saved successfully:")
    print("1. Step6_Stacking_Results.csv")
    print("2. multi_disease_stacking_models.pkl")


# ============================================================
# 11. EXECUTE PROGRAM
# ============================================================

if __name__ == "__main__":
    main()
