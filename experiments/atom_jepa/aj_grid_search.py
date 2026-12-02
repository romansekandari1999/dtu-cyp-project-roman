# Grid search for atom jepa

import subprocess
import os

tasks = ["regression", "classification"]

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

                # i skip the tested combo i did already
                if task == "regression" and encoder_lr == 1e-5 and readout_lr == 1e-3:
                    continue

                print(f"\n We are testing {task}: "
                      f"encoder_lr={encoder_lr}, "
                      f"readout_lr={readout_lr}, "
                      f"weight_decay={weight_decay}, "
                      f"batch_size={batch_size}, "
                      f"dropout={dropout}\n")

                run_dir = (f"runs/{task}/atom_jepa/" f"grid_{encoder_lr}_{readout_lr}_{weight_decay}")

                env = os.environ.copy()
                env["MODEL"] = "atom_jepa"
                env["TASK"] = task
                env["OVERRIDES"] = (f"model.encoder_lr={encoder_lr} "
                                    f"model.readout_lr={readout_lr} "
                                    f"train.weight_decay={weight_decay} "
                                    f"train.batch_size={batch_size} "
                                    f"readout.dropout={dropout} "
                                    f"train.epochs=15 "
                                    f"hydra.run.dir={run_dir}")
                with open("finetune.sh") as script:
                    subprocess.run(["bsub", "-J", f"{task}_grid_{encoder_lr}_{readout_lr}_{weight_decay}", 
                                    "-env", "all"], stdin=script, env=env, check=True)