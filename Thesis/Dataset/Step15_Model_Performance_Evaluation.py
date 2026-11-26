
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

print("=" * 60)
print("STEP 15 - MODEL PERFORMANCE EVALUATION")
print("=" * 60)

models = joblib.load("multi_disease_stacking_models.pkl")

dataset_info = {
    "Diabetes": ("diabetes_test.csv", "Outcome"),
    "Heart": ("heart_test.csv", "cardio"),
    "CKD": ("ckd_test.csv", "classification")
}

output_folder = "Step15_Evaluation_Results"
os.makedirs(output_folder, exist_ok=True)

all_results = []

for disease, info in dataset_info.items():

    print("\n" + "=" * 60)
    print("DISEASE:", disease)
    print("=" * 60)

    model = models[disease]["model"]
    features = models[disease]["feature_names"]

    file_name, target = info
    test_data = pd.read_csv(file_name)

    X_test = test_data[features].copy()
    y_test = test_data[target].copy()

    if disease == "CKD":
        y_test = (
            y_test.astype(str).str.strip().str.lower()
            .map({"ckd": 1, "notckd": 0, "not ckd": 0})
        )

    y_test = pd.to_numeric(y_test, errors="coerce")
    valid = y_test.notna()

    X_test = X_test.loc[valid]
    y_test = y_test.loc[valid].astype(int)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    specificity = recall_score(
        y_test, y_pred, pos_label=0, zero_division=0
    )
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print("Accuracy          :", round(accuracy, 4))
    print("Precision         :", round(precision, 4))
    print("Recall            :", round(recall, 4))
    print("Specificity       :", round(specificity, 4))
    print("F1 Score          :", round(f1, 4))
    print("ROC-AUC           :", round(auc, 4))
    print("Balanced Accuracy :", round(balanced_acc, 4))

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    all_results.append({
        "Disease": disease,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F1_Score": f1,
        "ROC_AUC": auc,
        "Balanced_Accuracy": balanced_acc,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    disease_folder = os.path.join(output_folder, disease)
    os.makedirs(disease_folder, exist_ok=True)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Class 0", "Class 1"]
    )
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"{disease} - Confusion Matrix")
    plt.savefig(os.path.join(disease_folder, "Confusion_Matrix.png"),
                bbox_inches="tight")
    plt.close()

    RocCurveDisplay.from_predictions(y_test, y_prob)
    plt.title(f"{disease} - ROC Curve")
    plt.savefig(os.path.join(disease_folder, "ROC_Curve.png"),
                bbox_inches="tight")
    plt.close()

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    os.path.join(output_folder, "Final_Performance_Metrics.csv"),
    index=False
)

print("\n" + "=" * 60)
print("FINAL PERFORMANCE COMPARISON")
print("=" * 60)
print(results_df.round(4).to_string(index=False))

print("\nResults saved in:", output_folder)
print("STEP 15 COMPLETED")
