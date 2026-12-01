# Weight decay result

import json
import os
import pandas as pd

# The weight decays to test and saving the results

weight_decays = [0, 1e-5, 1e-4, 1e-3]

results = []

# Output folder for the experiments

output_folder = "experiments/results/atom_jepa"
os.makedirs(output_folder, exist_ok=True)

for weight_decay in weight_decays:

    # read reg val data

    if weight_decay == 1e-4:
        regression_run = "runs/regression/atom_jepa/encoder_lr_1e-05"
    else:
        regression_run = f"runs/regression/atom_jepa/weight_decay_{weight_decay}"

    regression_metrics_path = os.path.join(regression_run, "validation_metrics.json")
    with open(regression_metrics_path) as f:
        regression_metrics = json.load(f)

    # we are only interested in teh macro_ST-RAE metric where for regression, lower is better

    macro_st_rae = regression_metrics["macro_ST-RAE"]

    # We then do it for the classification taks

    if weight_decay == 1e-4:
        classification_run = "runs/classification/atom_jepa/encoder_lr_1e-05"
    else:
        classification_run = f"runs/classification/atom_jepa/weight_decay_{weight_decay}"

    classification_metrics_path = os.path.join(classification_run, "validation_metrics.json")
    with open(classification_metrics_path) as f:
        classification_metrics = json.load(f)


    # we are only interested in the macro_MCC metric where for classification, higher is better

    macro_mcc = classification_metrics["macro_MCC"]

    # we save the results
    results.append({"weight_decay": weight_decay,
                   "macro_ST-RAE": macro_st_rae,
                   "macro_MCC": macro_mcc})

# turn it into a table and save it in a csv

results_data = pd.DataFrame(results)
csv_path = os.path.join(output_folder, "weight_decay_results.csv")
results_data.to_csv(csv_path, index=False)

# We then find the best regression weight decay and the best classification weight decay

best_reg = results_data.loc[results_data["macro_ST-RAE"].idxmin()]
best_class = results_data.loc[results_data["macro_MCC"].idxmax()]

print("\nThe Best regression weight decay is:")
print(best_reg["weight_decay"])
print("macro_ST-RAE", best_reg["macro_ST-RAE"])

print("\nThe Best classification weight decay is:")
print(best_class["weight_decay"])
print("macro_MCC", best_class["macro_MCC"])