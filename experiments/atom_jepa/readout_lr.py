# Learning rate testing

import subprocess
import os

# The learning rates to test and saving the results

learning_rates = [1e-4, 5e-4, 5e-3]

tasks = ["regression", "classification"]

# We test every learning rate

for learning_rate in learning_rates:
    for task in tasks:

        print(f"\n Testing {task}: learning rate: {learning_rate}\n")

        run_dir = f"runs/{task}/atom_jepa/readout_lr_{learning_rate}"

        #setting
        env = os.environ.copy()
        env["MODEL"] = "atom_jepa"
        env["TASK"] = task
        env["OVERRIDES"] = (f"model.readout_lr={learning_rate} " f"train.epochs=15 " f"hydra.run.dir={run_dir}")

        #hpc job

        with open("finetune.sh") as script:
            subprocess.run(["bsub", "-J", f"{task}_readout_lr_{learning_rate}", "-env", "all"], stdin=script, env=env, check=True)