# L2-SP alpha result

import json
import os
import pandas as pd

# The L2-SP alphas to test and saving the results

alphas = [0, 0.01, 0.1, 1]
beta = 0.01

results = []

# Output folder for the experiments

output_folder = "experiments/results/atom_jepa"
os.makedirs(output_folder, exist_ok=True)

for alpha in alphas:

    regression_run = f"runs/regression/atom_jepa/l2sp_alpha_{alpha}"

    regression_metrics_path = os.path.join(regression_run, "validation_metrics.json")
    with open(regression_metrics_path) as f:
        regression_metrics = json.load(f)

    # we are only interested in teh macro_ST-RAE metric where for regression, lower is better

    macro_st_rae = regression_metrics["macro_ST-RAE"]

    classification_run = f"runs/classification/atom_jepa/l2sp_alpha_{alpha}"

    classification_metrics_path = os.path.join(classification_run, "validation_metrics.json")
    with open(classification_metrics_path) as f:
        classification_metrics = json.load(f)


    # we are only interested in the macro_MCC metric where for classification, higher is better

    macro_mcc = classification_metrics["macro_MCC"]

    # we save the results
    results.append({"alpha": alpha,
                    "beta": beta,
                   "macro_ST-RAE": macro_st_rae,
                   "macro_MCC": macro_mcc})

# turn it into a table and save it in a csv

results_data = pd.DataFrame(results)
csv_path = os.path.join(output_folder, "l2sp_results.csv")
results_data.to_csv(csv_path, index=False)

# We then find the best regression L2-SP alpha and the best classification L2-SP alpha

best_reg = results_data.loc[results_data["macro_ST-RAE"].idxmin()]
best_class = results_data.loc[results_data["macro_MCC"].idxmax()]

print("\nThe Best regression L2-SP alpha is:")
print(best_reg["alpha"])
print("macro_ST-RAE", best_reg["macro_ST-RAE"])

print("\nThe Best classification L2-SP alpha is:")
print(best_class["alpha"])
print("macro_MCC", best_class["macro_MCC"])