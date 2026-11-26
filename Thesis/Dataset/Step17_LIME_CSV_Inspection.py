
import os
import pandas as pd

base_folder = "Step14_LIME_Results"

diseases = ["Diabetes", "Heart", "CKD"]

for disease in diseases:
    folder = os.path.join(base_folder, disease)

    print("\n" + "=" * 60)
    print("DISEASE:", disease)
    print("=" * 60)

    if not os.path.exists(folder):
        print("Folder not found:", folder)
        continue

    for file in os.listdir(folder):
        if file.endswith(".csv"):
            path = os.path.join(folder, file)

            print("\nCSV FILE:", file)

            try:
                df = pd.read_csv(path)
                print("Columns:", list(df.columns))
                print(df.head(10).to_string(index=False))
            except Exception as e:
                print("Error:", e)
