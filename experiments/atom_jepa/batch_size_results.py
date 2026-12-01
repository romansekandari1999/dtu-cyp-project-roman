# Batch size result

import json
import os
import pandas as pd

# The batch sizes to test and saving the results

batch_sizes = [8, 16, 32]

results = []

# Output folder for the experiments

output_folder = "experiments/results/atom_jepa"
os.makedirs(output_folder, exist_ok=True)

for batch_size in batch_sizes:

    # read reg val data

    if batch_size == 8:
        regression_run = "runs/regression/atom_jepa/encoder_lr_1e-05"
    else:
        regression_run = f"runs/regression/atom_jepa/batch_size_{batch_size}"

    regression_metrics_path = os.path.join(regression_run, "validation_metrics.json")
    with open(regression_metrics_path) as f:
        regression_metrics = json.load(f)

    # we are only interested in teh macro_ST-RAE metric where for regression, lower is better

    macro_st_rae = regression_metrics["macro_ST-RAE"]

    # We then do it for the classification taks

    if batch_size == 8:
        classification_run = "runs/classification/atom_jepa/encoder_lr_1e-05"
    else:
        classification_run = f"runs/classification/atom_jepa/batch_size_{batch_size}"

    classification_metrics_path = os.path.join(classification_run, "validation_metrics.json")
    with open(classification_metrics_path) as f:
        classification_metrics = json.load(f)


    # we are only interested in the macro_MCC metric where for classification, higher is better

    macro_mcc = classification_metrics["macro_MCC"]

    # we save the results
    results.append({"batch_size": batch_size,
                   "macro_ST-RAE": macro_st_rae,
                   "macro_MCC": macro_mcc})

# turn it into a table and save it in a csv

results_data = pd.DataFrame(results)
csv_path = os.path.join(output_folder, "batch_size_results.csv")
results_data.to_csv(csv_path, index=False)

# We then find the best regression batch size and the best classification batch size

best_reg = results_data.loc[results_data["macro_ST-RAE"].idxmin()]
best_class = results_data.loc[results_data["macro_MCC"].idxmax()]

print("\nThe Best regression batch size is:")
print(best_reg["batch_size"])
print("macro_ST-RAE", best_reg["macro_ST-RAE"])

print("\nThe Best classification batch size is:")
print(best_class["batch_size"])
print("macro_MCC", best_class["macro_MCC"])