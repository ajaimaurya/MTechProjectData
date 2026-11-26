
import pandas as pd

df = pd.read_csv("ckd_train.csv")

categorical_columns = [
    "rbc", "pc", "pcc", "ba",
    "htn", "dm", "cad", "appet", "pe", "ane"
]

print("=" * 60)
print("CKD CATEGORICAL VALUES")
print("=" * 60)

for col in categorical_columns:
    print("\nFeature:", col)
    print(df[col].value_counts(dropna=False).to_string())
