# weight decay testing

import subprocess
import os

# The weight decays to test and saving the results

weight_decays = [0, 1e-5, 1e-3]

tasks = ["regression", "classification"]

# We test every weight decay

for weight_decay in weight_decays:
    for task in tasks:

        print(f"\n Testing {task}: weight decay: {weight_decay}\n")

        run_dir = f"runs/{task}/atom_jepa/weight_decay_{weight_decay}"

        #setting
        env = os.environ.copy()
        env["MODEL"] = "atom_jepa"
        env["TASK"] = task
        env["OVERRIDES"] = (f"train.weight_decay={weight_decay} " f"train.epochs=15 " f"hydra.run.dir={run_dir}")

        #hpc job

        with open("finetune.sh") as script:
            subprocess.run(["bsub", "-J", f"{task}_weight_decay_{weight_decay}", "-env", "all"], stdin=script, env=env, check=True)