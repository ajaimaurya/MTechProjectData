
import joblib

models = joblib.load("multi_disease_stacking_models.pkl")

for disease, data in models.items():

    model = data["model"]

    print("\n" + "=" * 60)
    print("DISEASE:", disease)
    print("=" * 60)

    print("\nBase Models:")

    for name, estimator in model.named_estimators_.items():
        print("\nModel Name:", name)
        print("Model Type:", type(estimator))

        if hasattr(estimator, "steps"):
            print("Pipeline Steps:")
            for step_name, step in estimator.steps:
                print("  ", step_name, ":", type(step))

    print("\nMeta Model:")
    print(type(model.final_estimator_))

    print("\nStacking Method:", model.stack_method)
