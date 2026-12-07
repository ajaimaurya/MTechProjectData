import pandas as pd

df = pd.read_csv("heart_train.csv")

print("Columns:")
print(df.columns.tolist())

print("\nFirst 10 age_years values:")
print(df["age_years"].head(10))

print("\nAge statistics:")
print(df["age_years"].describe())

print("\nData type:")
print(df["age_years"].dtype)
