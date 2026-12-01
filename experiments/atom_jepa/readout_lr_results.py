# Readout learning rate result

import json
import os
import pandas as pd

# The learning rates to test and saving the results

learning_rates = [1e-4, 5e-4, 1e-3, 5e-3]

results = []

# Output folder for the experiments

output_folder = "experiments/results/atom_jepa"
os.makedirs(output_folder, exist_ok=True)

for learning_rate in learning_rates:

    # read reg val data

    if learning_rate == 1e-3:
        regression_run = "runs/regression/atom_jepa/encoder_lr_1e-05"
    else:
        regression_run = f"runs/regression/atom_jepa/readout_lr_{learning_rate}"

    regression_metrics_path = os.path.join(regression_run, "validation_metrics.json")
    with open(regression_metrics_path) as f:
        regression_metrics = json.load(f)

    # we are only interested in teh macro_ST-RAE metric where for regression, lower is better

    macro_st_rae = regression_metrics["macro_ST-RAE"]

    # We then do it for the classification taks

    if learning_rate == 1e-3:
        classification_run = "runs/classification/atom_jepa/encoder_lr_1e-05"
    else:
        classification_run = f"runs/classification/atom_jepa/readout_lr_{learning_rate}"

    classification_metrics_path = os.path.join(classification_run, "validation_metrics.json")
    with open(classification_metrics_path) as f:
        classification_metrics = json.load(f)


    # we are only interested in the macro_MCC metric where for classification, higher is better

    macro_mcc = classification_metrics["macro_MCC"]

    # we save the results
    results.append({"learning_rate": learning_rate,
                   "macro_ST-RAE": macro_st_rae,
                   "macro_MCC": macro_mcc})

# turn it into a table and save it in a csv

results_data = pd.DataFrame(results)
csv_path = os.path.join(output_folder, "readout_lr_results.csv")
results_data.to_csv(csv_path, index=False)

# We then find the best regression learning rate and the best classification learning rate

best_reg = results_data.loc[results_data["macro_ST-RAE"].idxmin()]
best_class = results_data.loc[results_data["macro_MCC"].idxmax()]

print("\nThe Best regression learning rate is:")
print(best_reg["learning_rate"])
print("macro_ST-RAE", best_reg["macro_ST-RAE"])

print("\nThe Best classification learning rate is:")
print(best_class["learning_rate"])
print("macro_MCC", best_class["macro_MCC"])