
import os
import re
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 65)
print("SHAP AND LIME EXPLANATION COMPARISON")
print("=" * 65)

datasets = ["Diabetes", "Heart", "CKD"]

for disease in datasets:

    print("\n" + "=" * 65)
    print("DATASET:", disease)
    print("=" * 65)

    shap_file = os.path.join(
        "SHAP_Results", disease, "SHAP_Feature_Importance.csv"
    )

    lime_file = os.path.join(
        "LIME_Results", disease, "LIME_Explanations.csv"
    )

    if not os.path.exists(shap_file) or not os.path.exists(lime_file):
        print("Required CSV file not found.")
        continue

    shap_df = pd.read_csv(shap_file)
    lime_df = pd.read_csv(lime_file)

    # SHAP global importance
    shap_compare = shap_df[
        ["Feature", "Mean_Absolute_SHAP"]
    ].copy()

    shap_compare.columns = ["Feature", "SHAP_Importance"]

    # Get original feature names from SHAP
    known_features = shap_df["Feature"].astype(str).tolist()

    # Match longer feature names first
    known_features = sorted(
        known_features,
        key=len,
        reverse=True
    )

    # Extract exact feature name from LIME condition
    def extract_feature(condition):

        condition = str(condition).strip()

        for feature in known_features:

            pattern = (
                r"(?<![A-Za-z0-9_])"
                + re.escape(feature)
                + r"(?![A-Za-z0-9_])"
            )

            if re.search(pattern, condition, flags=re.IGNORECASE):
                return feature

        print("Unmatched LIME condition:", condition)
        return None

    lime_df["Original_Feature"] = lime_df["Feature"].apply(
        extract_feature
    )

    lime_df["LIME_Contribution"] = pd.to_numeric(
        lime_df["LIME_Contribution"],
        errors="coerce"
    )

    # Remove unmatched rows
    lime_df = lime_df.dropna(
        subset=["Original_Feature", "LIME_Contribution"]
    )

    # Mean absolute LIME contribution
    lime_compare = (
        lime_df.groupby("Original_Feature")["LIME_Contribution"]
        .apply(lambda x: x.abs().mean())
        .reset_index()
    )

    lime_compare.columns = ["Feature", "LIME_Importance"]

    # Merge SHAP and LIME
    comparison = pd.merge(
        shap_compare,
        lime_compare,
        on="Feature",
        how="outer"
    ).fillna(0)

    # Calculate rankings
    comparison["SHAP_Rank"] = comparison[
        "SHAP_Importance"
    ].rank(ascending=False, method="min")

    comparison["LIME_Rank"] = comparison[
        "LIME_Importance"
    ].rank(ascending=False, method="min")

    comparison = comparison.sort_values(
        "SHAP_Rank"
    )

    # Save comparison CSV
    output_dir = os.path.join(
        "XAI_Comparison_Results", disease
    )

    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(
        output_dir, "SHAP_LIME_Comparison.csv"
    )

    comparison.to_csv(output_file, index=False)

    # Normalize importance for graph
    plot_data = comparison.copy()

    for column in ["SHAP_Importance", "LIME_Importance"]:

        maximum = plot_data[column].max()

        if maximum > 0:
            plot_data[column + "_Normalized"] = (
                plot_data[column] / maximum
            )
        else:
            plot_data[column + "_Normalized"] = 0

    plot_data = plot_data.sort_values(
        "SHAP_Importance",
        ascending=False
    ).head(10)

    # Plot graph
    ax = plot_data.set_index("Feature")[
        [
            "SHAP_Importance_Normalized",
            "LIME_Importance_Normalized"
        ]
    ].plot(
        kind="bar",
        figsize=(12, 6)
    )

    ax.set_title(
        disease + " - Normalized SHAP vs LIME"
    )

    ax.set_ylabel("Normalized Importance (0 to 1)")
    ax.set_xlabel("Features")

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    graph_file = os.path.join(
        output_dir,
        "SHAP_LIME_Comparison.png"
    )

    plt.savefig(graph_file, dpi=300)
    plt.close()

    print("\nComparison saved:", output_file)
    print("Graph saved:", graph_file)

    print("\nTop 10 features:")
    print(
        comparison.head(10).to_string(index=False)
    )

    print("\nMatched LIME features:")
    print(
        lime_compare.to_string(index=False)
    )

print("\n" + "=" * 65)
print("SHAP-LIME COMPARISON COMPLETED")
print("=" * 65)
