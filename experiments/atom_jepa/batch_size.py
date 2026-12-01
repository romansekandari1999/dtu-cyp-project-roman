# batch size testing

import subprocess
import os

# The batch sizes to test and saving the results

batch_sizes = [16, 32]

tasks = ["regression", "classification"]

# We test every batch size

for batch_size in batch_sizes:
    for task in tasks:

        print(f"\n Testing {task}: batch size: {batch_size}\n")

        run_dir = f"runs/{task}/atom_jepa/batch_size_{batch_size}"

        #setting
        env = os.environ.copy()
        env["MODEL"] = "atom_jepa"
        env["TASK"] = task
        env["OVERRIDES"] = (f"train.batch_size={batch_size} " f"train.epochs=15 " f"hydra.run.dir={run_dir}")

        #hpc job

        with open("finetune.sh") as script:
            subprocess.run(["bsub", "-J", f"{task}_batch_size_{batch_size}", "-env", "all"], stdin=script, env=env, check=True)