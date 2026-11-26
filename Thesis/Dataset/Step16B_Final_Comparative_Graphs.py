
import os
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 65)
print("STEP 16B - FINAL COMPARATIVE GRAPHS")
print("=" * 65)

df = pd.read_csv("Step7_Model_Comparison.csv")

output_folder = "Step16_Final_Comparative_Graphs"
os.makedirs(output_folder, exist_ok=True)

metrics = [
    ("Accuracy", "Accuracy Comparison"),
    ("Precision", "Precision Comparison"),
    ("Recall", "Recall Comparison"),
    ("F1_Score", "F1-Score Comparison"),
    ("ROC_AUC", "ROC-AUC Comparison")
]

diseases = ["Diabetes", "Heart", "CKD"]

for disease in diseases:

    disease_data = df[df["Dataset"] == disease].copy()

    print("\nGenerating graphs for:", disease)

    for metric, title in metrics:

        plt.figure(figsize=(10, 6))

        plt.bar(
            disease_data["Model"],
            disease_data[metric]
        )

        plt.title(f"{disease} - {title}")
        plt.xlabel("Machine Learning Models")
        plt.ylabel(metric.replace("_", " "))
        plt.ylim(0, 1.05)

        plt.xticks(rotation=25, ha="right")
        plt.grid(axis="y", linestyle="--", alpha=0.4)

        plt.tight_layout()

        file_name = f"{disease}_{metric}.png"

        plt.savefig(
            os.path.join(output_folder, file_name),
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print("Saved:", file_name)

print("\nAll comparative graphs generated successfully.")
print("Output Folder:", output_folder)

print("=" * 65)
print("STEP 16B COMPLETED")
print("=" * 65)
