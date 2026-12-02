# grid search result

import json
import os
import pandas as pd


tasks = ["regression", "classification"]

results = []

# Output folder for the experiments

output_folder = "experiments/results/atom_jepa"
os.makedirs(output_folder, exist_ok=True)

for task in tasks:

    if task == "regression":
        encoder_learning_rates = [1e-5, 1e-4]
        readout_learning_rates = [5e-4, 1e-3]
        weight_decay_values = [1e-5, 1e-3]
        batch_size = 8
        dropout = 0.1  
    else:
        encoder_learning_rates = [1e-6, 5e-6]
        readout_learning_rates = [1e-4, 5e-3]
        weight_decay_values = [1e-5, 1e-4]
        batch_size = 32
        dropout = 0.3
    
    for encoder_lr in encoder_learning_rates:
        for readout_lr in readout_learning_rates:
            for weight_decay in weight_decay_values:

                if task == "regression" and encoder_lr == 1e-5 and readout_lr == 1e-3:
                    run_dir = (f"runs/{task}/atom_jepa/weight_decay_{weight_decay}")
                else:
                    run_dir = (f"runs/{task}/atom_jepa/" f"grid_{encoder_lr}_{readout_lr}_{weight_decay}")

                metrics_path = os.path.join(run_dir, "validation_metrics.json")
                with open(metrics_path) as f:
                    metrics = json.load(f)

                if task == "regression":
                    macro_st_rae = metrics["macro_ST-RAE"]
                    macro_mcc = None
                else:
                    macro_st_rae = None
                    macro_mcc = metrics["macro_MCC"]

                # the combo:
                results.append({"task": task, 
                                "encoder_lr": encoder_lr, 
                                "readout_lr": readout_lr, 
                                "weight_decay": weight_decay, 
                                "batch_size": batch_size, 
                                "dropout": dropout, 
                                "macro_ST-RAE": macro_st_rae, 
                                "macro_MCC": macro_mcc})



# turn it into a table and save it in a csv

results_data = pd.DataFrame(results)
csv_path = os.path.join(output_folder, "aj_grid_search_results.csv")
results_data.to_csv(csv_path, index=False)

# We then find the best regression combo and the best classification combo

best_reg = results_data.loc[results_data["macro_ST-RAE"].idxmin()]
best_class = results_data.loc[results_data["macro_MCC"].idxmax()]

print("\nThe Best regression combo is:")
print(best_reg)

print("\nThe Best classification combo is:")
print(best_class)