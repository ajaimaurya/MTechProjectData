
# ============================================================
# STEP 7: INDIVIDUAL MODELS VS STACKING ENSEMBLE COMPARISON
# Diabetes + Heart Disease + CKD
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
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
# 2. READ DATASET
# ============================================================

def read_dataset(path, name):

    df = pd.read_csv(path)

    if name == "Diabetes" and "Outcome" not in df.columns:

        df = pd.read_csv(path, header=None)

        columns = [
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

        if df.shape[1] != 9:
            raise ValueError("Invalid Diabetes dataset columns.")

        df.columns = columns

    return df


# ============================================================
# 3. CLEAN DATA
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

            df[col] = df[col].map(
                lambda x: x.strip() if isinstance(x, str) else x
            )

            df[col] = df[col].replace(
                missing_tokens, np.nan
            )

    return df


# ============================================================
# 4. PREPARE DATASET
# ============================================================

def prepare_dataset(name, config):

    print("\n" + "=" * 60)
    print("PREPARING:", name.upper())
    print("=" * 60)

    train_df = read_dataset(config["train"], name)
    test_df = read_dataset(config["test"], name)

    train_df = clean_dataframe(train_df)
    test_df = clean_dataframe(test_df)

    target = config["target"]

    if target not in train_df.columns:
        raise ValueError(f"{target} not found in training data.")

    if target not in test_df.columns:
        raise ValueError(f"{target} not found in testing data.")

    X_train = train_df.drop(columns=[target]).copy()
    X_test = test_df.drop(columns=[target]).copy()

    y_train = train_df[target].copy()
    y_test = test_df[target].copy()

    if set(X_train.columns) != set(X_test.columns):
        raise ValueError("Training and testing columns do not match.")

    X_test = X_test.reindex(columns=X_train.columns)

    # --------------------------------------------------------
    # TARGET CONVERSION
    # --------------------------------------------------------

    if name == "CKD":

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

        y_train = pd.to_numeric(y_train, errors="coerce")
        y_test = pd.to_numeric(y_test, errors="coerce")

    if y_train.isna().any() or y_test.isna().any():
        raise ValueError(f"Invalid target values in {name}.")

    y_train = y_train.astype(int)
    y_test = y_test.astype(int)

    if set(y_train.unique()) != {0, 1}:
        raise ValueError(f"Training target must contain classes 0 and 1: {name}")

    if set(y_test.unique()) != {0, 1}:
        raise ValueError(f"Testing target must contain classes 0 and 1: {name}")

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

            X_train[col] = pd.to_numeric(
                X_train[col], errors="coerce"
            )

            X_test[col] = pd.to_numeric(
                X_test[col], errors="coerce"
            )

            X_train[col] = X_train[col].replace(0, np.nan)
            X_test[col] = X_test[col].replace(0, np.nan)

    # --------------------------------------------------------
    # HEART CATEGORICAL FEATURES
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
                raise ValueError(f"Heart feature missing: {col}")

            X_train[col] = X_train[col].astype("object")
            X_test[col] = X_test[col].astype("object")

    # --------------------------------------------------------
    # CKD NUMERIC FEATURES
    # --------------------------------------------------------

    if name == "CKD":

        numeric_columns = [
            "age", "bp", "sg", "al", "su",
            "bgr", "bu", "sc", "sod", "pot",
            "hemo", "pcv", "wc", "rc"
        ]

        for col in numeric_columns:

            X_train[col] = pd.to_numeric(
                X_train[col], errors="coerce"
            )

            X_test[col] = pd.to_numeric(
                X_test[col], errors="coerce"
            )

    # --------------------------------------------------------
    # FEATURE IDENTIFICATION
    # --------------------------------------------------------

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

    # Final type conversion

    for col in numeric_features:

        X_train[col] = pd.to_numeric(
            X_train[col], errors="coerce"
        ).astype("float64")

        X_test[col] = pd.to_numeric(
            X_test[col], errors="coerce"
        ).astype("float64")

    for col in categorical_features:

        X_train[col] = X_train[col].astype("object")
        X_test[col] = X_test[col].astype("object")

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Numerical features:", len(numeric_features))
    print("Categorical features:", len(categorical_features))

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        numeric_features,
        categorical_features
    )


# ============================================================
# 5. CREATE PREPROCESSING PIPELINE
# ============================================================

def create_preprocessor(numeric_features, categorical_features):

    transformers = []

    if numeric_features:

        numeric_pipeline = Pipeline(steps=[

            ("imputer", SimpleImputer(strategy="median")),

            ("scaler", StandardScaler())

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

            ("onehot", encoder)

        ])

        transformers.append(
            ("cat", categorical_pipeline, categorical_features)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


# ============================================================
# 6. CREATE INDIVIDUAL MODELS
# ============================================================

def create_models(preprocessor):

    models = {

        "Logistic Regression": Pipeline(steps=[

            ("preprocessor", preprocessor),

            (
                "model",
                LogisticRegression(
                    max_iter=3000,
                    random_state=RANDOM_STATE
                )
            )

        ]),

        "Random Forest": Pipeline(steps=[

            ("preprocessor", preprocessor),

            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    random_state=RANDOM_STATE,
                    n_jobs=1
                )
            )

        ]),

        "Decision Tree": Pipeline(steps=[

            ("preprocessor", preprocessor),

            (
                "model",
                DecisionTreeClassifier(
                    random_state=RANDOM_STATE
                )
            )

        ]),

        "SVM": Pipeline(steps=[

            ("preprocessor", preprocessor),

            (
                "model",
                LinearSVC(
                    max_iter=10000,
                    random_state=RANDOM_STATE
                )
            )

        ]),

        "XGBoost": Pipeline(steps=[

            ("preprocessor", preprocessor),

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

    }

    return models


# ============================================================
# 7. EVALUATE MODEL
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

    # ROC-AUC: works with probability or decision scores

    if hasattr(model, "predict_proba"):

        scores = model.predict_proba(X_test)[:, 1]

    else:

        scores = model.decision_function(X_test)

    auc = roc_auc_score(y_test, scores)

    return {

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


# ============================================================
# 8. LOAD STEP 6 STACKING RESULTS
# ============================================================

def load_stacking_results():

    try:

        df = pd.read_csv("Step6_Stacking_Results.csv")

    except FileNotFoundError:

        raise FileNotFoundError(
            "Step6_Stacking_Results.csv not found. "
            "Please run Step 6 first."
        )

    required_columns = [
        "Dataset",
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
    ]

    for col in required_columns:

        if col not in df.columns:
            raise ValueError(f"Column missing in Step 6 results: {col}")

    return df


# ============================================================
# 9. MAIN COMPARISON FUNCTION
# ============================================================

def main():

    all_results = []

    stacking_results = load_stacking_results()

    # --------------------------------------------------------
    # PROCESS ALL THREE DATASETS
    # --------------------------------------------------------

    for name, config in DATASETS.items():

        (
            X_train,
            X_test,
            y_train,
            y_test,
            numeric_features,
            categorical_features
        ) = prepare_dataset(name, config)

        preprocessor = create_preprocessor(
            numeric_features,
            categorical_features
        )

        models = create_models(preprocessor)

        # ----------------------------------------------------
        # TRAIN INDIVIDUAL MODELS
        # ----------------------------------------------------

        for model_name, model in models.items():

            print("\nTraining:", model_name)
            print("Dataset:", name)

            model.fit(X_train, y_train)

            metrics = evaluate_model(
                model,
                X_test,
                y_test
            )

            metrics["Dataset"] = name
            metrics["Model"] = model_name

            all_results.append(metrics)

            print(
                "Accuracy:",
                round(metrics["Accuracy"], 4)
            )

        # ----------------------------------------------------
        # ADD STEP 6 STACKING RESULTS
        # ----------------------------------------------------

        stacking_row = stacking_results[
            stacking_results["Dataset"] == name
        ]

        if len(stacking_row) != 1:

            raise ValueError(
                f"Expected exactly one Step 6 result for {name}."
            )

        stacking_metrics = stacking_row.iloc[0].to_dict()

        stacking_metrics["Dataset"] = name
        stacking_metrics["Model"] = "Stacking Ensemble"

        all_results.append(stacking_metrics)

    # ========================================================
    # 10. CREATE FINAL COMPARISON TABLE
    # ========================================================

    results_df = pd.DataFrame(all_results)

    columns = [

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

    ]

    results_df = results_df[columns]

    results_df.to_csv(
        "Step7_Model_Comparison.csv",
        index=False
    )

    print("\n" + "=" * 80)
    print("FINAL MODEL COMPARISON RESULTS")
    print("=" * 80)

    print(
        results_df.round(4).to_string(index=False)
    )

    # ========================================================
    # 11. ACCURACY COMPARISON CHART
    # ========================================================

    accuracy_table = results_df.pivot(
        index="Model",
        columns="Dataset",
        values="Accuracy"
    )

    accuracy_table.plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title("Accuracy Comparison: Individual vs Stacking Models")
    plt.xlabel("Machine Learning Models")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.legend(title="Dataset")
    plt.tight_layout()

    plt.savefig(
        "Step7_Accuracy_Comparison.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # 12. F1 SCORE COMPARISON CHART
    # ========================================================

    f1_table = results_df.pivot(
        index="Model",
        columns="Dataset",
        values="F1_Score"
    )

    f1_table.plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title("F1 Score Comparison: Individual vs Stacking Models")
    plt.xlabel("Machine Learning Models")
    plt.ylabel("F1 Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.legend(title="Dataset")
    plt.tight_layout()

    plt.savefig(
        "Step7_F1_Comparison.png",
        dpi=300
    )

    plt.close()

    # ========================================================
    # 13. BEST MODEL FOR EACH DATASET
    # ========================================================

    print("\n" + "=" * 80)
    print("BEST MODEL FOR EACH DATASET (BY ACCURACY)")
    print("=" * 80)

    for name in DATASETS:

        dataset_results = results_df[
            results_df["Dataset"] == name
        ]

        best_row = dataset_results.loc[
            dataset_results["Accuracy"].idxmax()
        ]

        print("\nDataset:", name)
        print("Best Model:", best_row["Model"])
        print("Accuracy:", round(best_row["Accuracy"], 4))
        print("F1 Score:", round(best_row["F1_Score"], 4))
        print("ROC-AUC:", round(best_row["ROC_AUC"], 4))

    # ========================================================
    # 14. SAVE COMPLETED OUTPUTS
    # ========================================================

    print("\n" + "=" * 80)
    print("STEP 7 COMPLETED SUCCESSFULLY")
    print("=" * 80)

    print("\nGenerated files:")

    print("1. Step7_Model_Comparison.csv")
    print("2. Step7_Accuracy_Comparison.png")
    print("3. Step7_F1_Comparison.png")


# ============================================================
# 15. EXECUTE PROGRAM
# ============================================================

if __name__ == "__main__":
    main()
