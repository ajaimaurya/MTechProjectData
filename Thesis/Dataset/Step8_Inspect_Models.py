
import joblib

models = joblib.load("multi_disease_stacking_models.pkl")

print("=" * 65)
print("DETAILED MODEL STRUCTURE")
print("=" * 65)

for dataset_name, dataset_models in models.items():

    print("\n" + "=" * 65)
    print("DATASET:", dataset_name)
    print("=" * 65)

    if isinstance(dataset_models, dict):

        for model_name, model_object in dataset_models.items():

            print("\nModel Name:", model_name)
            print("Object Type:", type(model_object))

            if hasattr(model_object, "named_steps"):

                print("Pipeline Steps:")

                for step_name, step_object in model_object.named_steps.items():
                    print("  ", step_name, ":", type(step_object))

            elif isinstance(model_object, dict):

                print("Nested Dictionary Keys:")

                for key in model_object.keys():
                    print("  ", key)

    else:

        print("Model Type:", type(dataset_models))

print("\nInspection completed.")
