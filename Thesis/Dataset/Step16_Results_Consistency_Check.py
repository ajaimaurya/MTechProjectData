
import pandas as pd

print("=" * 65)
print("STEP 16A - RESULTS CONSISTENCY CHECK")
print("=" * 65)

step7 = pd.read_csv("Step7_Model_Comparison.csv")
step15 = pd.read_csv(
    "Step15_Evaluation_Results/Final_Performance_Metrics.csv"
)

# Select stacking results from Step 7
stacking = step7[
    step7["Model"] == "Stacking Ensemble"
].copy()

# Compare with Step 15
comparison = stacking.merge(
    step15,
    left_on="Dataset",
    right_on="Disease",
    suffixes=("_Step7", "_Step15")
)

metrics = [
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

for _, row in comparison.iterrows():

    print("\nDisease:", row["Dataset"])
    print("-" * 65)

    for metric in metrics:

        value7 = row[metric + "_Step7"]
        value15 = row[metric + "_Step15"]

        difference = value15 - value7

        print(
            f"{metric:20s} "
            f"Step7={value7:.4f}  "
            f"Step15={value15:.4f}  "
            f"Difference={difference:.4f}"
        )

print("\n" + "=" * 65)
print("CONSISTENCY CHECK COMPLETED")
print("=" * 65)
