import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Load dataset
columns = [
    'Outcome',
    'Pregnancies',
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI',
    'DiabetesPedigreeFunction',
    'Age'
]

df = pd.read_csv('diabetes.csv', header=None, names=columns)

print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nOutcome Distribution:")
print(df['Outcome'].value_counts())
# Step 2: Data Preprocessing

zero_columns = [
    'Glucose',
    'BloodPressure',
    'SkinThickness',
    'Insulin',
    'BMI'
]

print("\nZero Values Before Preprocessing:")

# for col in zero_columns:
#     print(col, ":", (df[col] == 0).sum())

# Replace invalid zero values with missing values
df[zero_columns] = df[zero_columns].replace(0, float('nan'))

# Fill missing values using median
# for col in zero_columns:
#     df[col] = df[col].fillna(df[col].median())

print("\nMissing Values After Preprocessing:")
print(df.isnull().sum())

print("\nDataset After Preprocessing:")
print(df.head())
# Step 3: Separate Features and Target

X = df.drop('Outcome', axis=1)
y = df['Outcome']

print("\nFeatures (X) Shape:")
print(X.shape)

print("\nTarget (y) Shape:")
print(y.shape)

print("\nFeature Names:")
print(X.columns.tolist())
# Step 4: Train-Test Split

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining and Testing Data:")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())
# Step 5: Logistic Regression Model

# Step 5: Logistic Regression Model

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

lr_model = make_pipeline(
    SimpleImputer(strategy='median'),
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

lr_model.fit(X_train, y_train)

y_pred = lr_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nLogistic Regression Results")

print("Accuracy:", accuracy * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
# Step 6: Random Forest Model

from sklearn.ensemble import RandomForestClassifier

# Create model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
rf_model.fit(X_train, y_train)

# Make predictions
rf_pred = rf_model.predict(X_test)

# Evaluate model
rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRandom Forest Results")

print("Accuracy:", rf_accuracy * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))
# Step 7: Decision Tree Model

from sklearn.tree import DecisionTreeClassifier

# Create model
dt_model = DecisionTreeClassifier(
    random_state=42,
    max_depth=5
)

# Train model
dt_model.fit(X_train, y_train)

# Make predictions
dt_pred = dt_model.predict(X_test)

# Evaluate model
dt_accuracy = accuracy_score(y_test, dt_pred)

print("\nDecision Tree Results")

print("Accuracy:", dt_accuracy * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, dt_pred))

print("\nClassification Report:")
print(classification_report(y_test, dt_pred))
# Step 8: Support Vector Machine (SVM)

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Create SVM pipeline
svm_model = make_pipeline(
    SimpleImputer(strategy='median'),
    StandardScaler(),
    SVC(kernel='rbf', probability=True, random_state=42)
)

# Train model
svm_model.fit(X_train, y_train)

# Make predictions
svm_pred = svm_model.predict(X_test)

# Evaluate model
svm_accuracy = accuracy_score(y_test, svm_pred)

print("\nSVM Results")

print("Accuracy:", svm_accuracy * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, svm_pred))

print("\nClassification Report:")
print(classification_report(y_test, svm_pred))
# Step 9: XGBoost Model

from xgboost import XGBClassifier

# Create model
xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.05,
    eval_metric='logloss',
    random_state=42
)

# Train model
xgb_model.fit(X_train, y_train)

# Make predictions
xgb_pred = xgb_model.predict(X_test)

# Evaluate model
xgb_accuracy = accuracy_score(y_test, xgb_pred)

print("\nXGBoost Results")

print("Accuracy:", xgb_accuracy * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, xgb_pred))

print("\nClassification Report:")
print(classification_report(y_test, xgb_pred))
# Step 10: Stacking Ensemble Model

# Step 10: Stacking Ensemble Model

from sklearn.ensemble import StackingClassifier
from sklearn.model_selection import StratifiedKFold

# Define base models
base_models = [

    ('lr', make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    )),

    ('rf', make_pipeline(
        SimpleImputer(strategy='median'),
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    )),

    ('dt', make_pipeline(
        SimpleImputer(strategy='median'),
        DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        )
    )),

    ('svm', make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        SVC(
            kernel='rbf',
            probability=True,
            random_state=42
        )
    )),

    ('xgb', make_pipeline(
        SimpleImputer(strategy='median'),
        XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            eval_metric='logloss',
            random_state=42
        )
    ))
]

# Define cross-validation
cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Create stacking model
stack_model = StackingClassifier(
    estimators=base_models,
    final_estimator=LogisticRegression(max_iter=1000),
    cv=cv_strategy,
    stack_method='predict_proba',
    n_jobs=-1
)

# Train stacking model
stack_model.fit(X_train, y_train)

# Make predictions
stack_pred = stack_model.predict(X_test)

# Evaluate model
stack_accuracy = accuracy_score(y_test, stack_pred)

print("\nStacking Ensemble Results")

print("Accuracy:", stack_accuracy * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, stack_pred))

print("\nClassification Report:")
print(classification_report(y_test, stack_pred))

# Step 11: Detailed Model Evaluation and Comparison

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score
)

# Model names and trained models
models = {
    'Logistic Regression': lr_model,
    'Random Forest': rf_model,
    'Decision Tree': dt_model,
    'SVM': svm_model,
    'XGBoost': xgb_model,
    'Stacking Ensemble': stack_model
}

# Store evaluation results
results = []

for name, model in models.items():

    # Predictions
    y_pred = model.predict(X_test)

    # Predicted probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_test, y_pred, labels=[0, 1]
    ).ravel()

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    specificity = tn / (tn + fp)
    auc = roc_auc_score(y_test, y_prob)
    balanced_acc = balanced_accuracy_score(y_test, y_pred)

    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'Specificity': specificity,
        'F1-Score': f1,
        'ROC-AUC': auc,
        'Balanced Accuracy': balanced_acc
    })

# Create comparison table
comparison_df = pd.DataFrame(results)

# Display results in percentage format
print("\nDetailed Model Comparison Table")

print(
    comparison_df.round(4).to_string(index=False)
)

# Save results
comparison_df.to_csv(
    'diabetes_model_comparison.csv',
    index=False
)

print("\nComparison table saved successfully!")

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix


# Step 12: ROC Curve Comparison

plt.figure(figsize=(10, 7))

for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr, tpr,
        label=f'{name} (AUC = {roc_auc:.3f})'
    )

plt.plot([0, 1], [0, 1], linestyle='--', label='Random Classifier')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison - Diabetes Prediction')
plt.legend(loc='lower right')
plt.grid()
plt.show()


# Step 12.1: Confusion Matrix Visualization

for name, model in models.items():

    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['No Diabetes', 'Diabetes'],
        yticklabels=['No Diabetes', 'Diabetes']
    )

    plt.title(f'Confusion Matrix - {name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()

#step 13 import shape
import shap
import matplotlib.pyplot as plt

# Step 13: SHAP Explainable AI for XGBoost


# ==========================================================
# STEP 13: SHAP EXPLAINABLE AI FOR DIABETES PREDICTION
# ==========================================================

print("\n======================================")
print("STEP 13: SHAP EXPLAINABLE AI")
print("======================================")

# 13.1 Check XGBoost Model
print("\nUsing XGBoost model for SHAP explanation...")

# Select first 100 test records
X_test_sample = X_test.iloc[:100].copy()

# 13.2 Create SHAP Explainer
explainer = shap.TreeExplainer(xgb_model)

# 13.3 Calculate SHAP Values
print("\nCalculating SHAP values...")

shap_values = explainer(X_test_sample)

# Handle multi-output SHAP values, if returned
if len(shap_values.shape) == 3:
    shap_values = shap_values[:, :, 1]

print("SHAP values calculated successfully!")


# ----------------------------------------------------------
# 13.4 SHAP SUMMARY PLOT
# ----------------------------------------------------------

print("\nGenerating SHAP Summary Plot...")

shap.plots.beeswarm(
    shap_values,
    max_display=8,
    show=False
)

plt.title("SHAP Summary Plot - Diabetes Prediction")
plt.tight_layout()
plt.show()


# ----------------------------------------------------------
# 13.5 SHAP FEATURE IMPORTANCE BAR PLOT
# ----------------------------------------------------------

print("\nGenerating SHAP Feature Importance Plot...")

shap.plots.bar(
    shap_values,
    max_display=8,
    show=False
)

plt.title("SHAP Feature Importance - Diabetes Prediction")
plt.tight_layout()
plt.show()


# ----------------------------------------------------------
# 13.6 INDIVIDUAL PATIENT EXPLANATION
# ----------------------------------------------------------

print("\nGenerating Individual Patient Explanation...")

shap.plots.waterfall(
    shap_values[0],
    max_display=8,
    show=False
)

plt.title("Individual Patient SHAP Explanation")
plt.tight_layout()
plt.show()


# ----------------------------------------------------------
# 13.7 DISPLAY FEATURE IMPORTANCE VALUES
# ----------------------------------------------------------

print("\nSHAP Feature Importance Values:")

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Mean SHAP Importance': abs(shap_values.values).mean(axis=0)
})

feature_importance = feature_importance.sort_values(
    by='Mean SHAP Importance',
    ascending=False
)

print(feature_importance.to_string(index=False))


# ----------------------------------------------------------
# 13.8 SAVE FEATURE IMPORTANCE
# ----------------------------------------------------------

feature_importance.to_csv(
    'SHAP_Feature_Importance.csv',
    index=False
)

print("\nSHAP feature importance saved successfully!")

print("\nSTEP 13 COMPLETED SUCCESSFULLY!")


# Step 15.1: Save Trained XGBoost Model2

import joblib

model_data = {
    'model': xgb_model,
    'feature_names': list(X.columns)
}

joblib.dump(model_data, 'diabetes_model.pkl')

print("\nTrained Diabetes Model Saved Successfully!")


# ==========================================================
# STEP 14: INDIVIDUAL PATIENT DIABETES PREDICTION
# WITH SHAP EXPLANATION
# ==========================================================

print("\n======================================")
print("STEP 14: INDIVIDUAL PATIENT PREDICTION")
print("======================================")

# 14.1 Take Patient Input

print("\nEnter Patient Details:")

patient_data = {}

for feature in X.columns:
    value = float(input(f"Enter {feature}: "))
    patient_data[feature] = value

# Convert input into DataFrame
patient_df = pd.DataFrame([patient_data], columns=X.columns)

print("\nPatient Details:")
print(patient_df.to_string(index=False))


# 14.2 Predict Diabetes

prediction = xgb_model.predict(patient_df)[0]

# Get prediction probability
probability = xgb_model.predict_proba(patient_df)[0][1]

print("\n======================================")
print("DIABETES PREDICTION RESULT")
print("======================================")

if prediction == 1:
    print("Prediction: Diabetes Risk Detected")
else:
    print("Prediction: No Diabetes Risk Detected")

print(f"Predicted Diabetes Probability: {probability * 100:.2f}%")


# 14.3 Generate SHAP Explanation

print("\nGenerating SHAP Explanation...")

patient_shap_values = explainer(patient_df)

# Handle multi-output SHAP values if returned
if len(patient_shap_values.shape) == 3:
    patient_shap_values = patient_shap_values[:, :, 1]

print("SHAP Explanation Generated Successfully!")


# 14.4 Display Individual Patient Waterfall Plot

print("\nGenerating Individual Patient SHAP Waterfall Plot...")

shap.plots.waterfall(
    patient_shap_values[0],
    max_display=8
)


# 14.5 Display Feature Contributions

contributions = pd.DataFrame({
    'Feature': X.columns,
    'SHAP Value': patient_shap_values.values[0]
})

contributions['Absolute SHAP Value'] = (
    contributions['SHAP Value'].abs()
)

contributions = contributions.sort_values(
    by='Absolute SHAP Value',
    ascending=False
)

print("\nIndividual Patient Feature Contributions:")
print(contributions.to_string(index=False))

print("\nSTEP 14 COMPLETED SUCCESSFULLY!")

