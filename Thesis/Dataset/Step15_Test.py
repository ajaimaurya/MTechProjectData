print("STEP 15 TEST STARTED")

import pandas as pd
import joblib

print("Pandas imported successfully")
print("Joblib imported successfully")

models = joblib.load("multi_disease_stacking_models.pkl")

print("\nAvailable Models:")
print(models.keys())

print("\nSTEP 15 TEST COMPLETED")