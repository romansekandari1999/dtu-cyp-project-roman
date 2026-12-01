# Dropout testing

import subprocess
import os

# The dropouts to test and saving the results

dropout_values = [0.0, 0.3, 0.5]

tasks = ["regression", "classification"]

# We test every dropout

for dropout in dropout_values:
    for task in tasks:

        print(f"\n Testing {task}: dropout: {dropout}\n")

        run_dir = f"runs/{task}/atom_jepa/dropout_{dropout}"

        #setting
        env = os.environ.copy()
        env["MODEL"] = "atom_jepa"
        env["TASK"] = task
        env["OVERRIDES"] = (f"readout.dropout={dropout} " f"train.epochs=15 " f"hydra.run.dir={run_dir}")

        #hpc job

        with open("finetune.sh") as script:
            subprocess.run(["bsub", "-J", f"{task}_dropout_{dropout}", "-env", "all"], stdin=script, env=env, check=True)